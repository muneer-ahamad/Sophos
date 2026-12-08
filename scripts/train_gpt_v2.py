
import sys
import json
import math
import time
import inspect
import argparse

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.gpt import SophosGPT
from src.data.dataset import LanguageModelDataset
from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer

from src.training.utils import (
    set_seed,
    get_learning_rate,
    update_learning_rate,
    configure_optimizer
)

from src.training.checkpoint import (
    file_sha256,
    capture_rng_state,
    restore_rng_state
)


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )
    temporary.replace(path)


def atomic_save(data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    cfg = read_json(
        ROOT / "configs/pretraining_v2.json"
    )

    if args.smoke_test:
        cfg.update({
            "experiment_name": "sophos-v2-smoke",
            "max_iters": 10,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "warmup_iters": 2,
            "eval_interval": 5,
            "eval_iters": 2,
            "checkpoint_interval": 5,
            "generation_interval": 10,
            "generation_tokens": 30
        })

    model_cfg = read_json(
        ROOT / cfg["model_config"]
    )

    data_dir = ROOT / "data/v2/tokenized"

    metadata = read_json(
        data_dir / "metadata.json"
    )

    checkpoint_dir = (
        ROOT / "checkpoints/gpt"
        / cfg["experiment_name"]
    )

    experiment_dir = (
        ROOT / "experiments/gpt"
        / cfg["experiment_name"]
    )

    checkpoint_dir.mkdir(
        parents=True, exist_ok=True
    )

    experiment_dir.mkdir(
        parents=True, exist_ok=True
    )

    latest_path = checkpoint_dir / "latest.pt"

    if latest_path.exists() and not args.resume:
        raise FileExistsError(
            "Checkpoint exists. Use --resume."
        )

    if args.resume and not latest_path.exists():
        raise FileNotFoundError(latest_path)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for GPT v2 training"
        )

    device = torch.device("cuda")

    set_seed(cfg["seed"])

    torch.set_float32_matmul_precision("high")

    tokenizer_path = (
        ROOT / metadata["tokenizer_path"]
    )

    tokenizer = BPETokenizer.load(tokenizer_path)

    if tokenizer.vocab_size != model_cfg["vocab_size"]:
        raise ValueError("Vocabulary mismatch")

    fingerprints = {
        "tokenizer": file_sha256(tokenizer_path)
    }

    if (
        fingerprints["tokenizer"]
        != metadata["tokenizer_sha256"]
    ):
        raise ValueError("Tokenizer hash mismatch")

    datasets = {}

    for split in ("train", "val"):

        path = data_dir / f"{split}.pt"

        digest = file_sha256(path)

        if digest != metadata["splits"][split]["tensor_sha256"]:
            raise ValueError(
                f"Dataset hash mismatch: {split}"
            )

        fingerprints[split] = digest

        datasets[split] = (
            LanguageModelDataset.from_file(
                path,
                block_size=model_cfg["block_size"]
            )
        )

    signature = inspect.signature(
        SophosGPT.__init__
    )

    model = SophosGPT(**{
        key: value
        for key, value in model_cfg.items()
        if key in signature.parameters
    }).to(device)

    optimizer = configure_optimizer(
        model,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        betas=(cfg["beta1"], cfg["beta2"])
    )

    use_amp = cfg["mixed_precision"]

    amp_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            use_amp
            and amp_dtype == torch.float16
        )
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(cfg["seed"])

    start_iter = 0
    best_val = float("inf")
    history = []

    if args.resume:

        checkpoint = torch.load(
            latest_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["fingerprints"] != fingerprints:
            raise ValueError("Fingerprint mismatch")

        if checkpoint["model_config"] != model_cfg:
            raise ValueError("Model config mismatch")

        if checkpoint["training_config"] != cfg:
            raise ValueError("Training config mismatch")

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        restore_rng_state(
            checkpoint["rng_state"],
            generator
        )

        start_iter = checkpoint["iteration"]
        best_val = checkpoint["best_val_loss"]
        history = checkpoint["history"]

        print(f"Resumed at iteration {start_iter}")

        del checkpoint

    def save_checkpoint(filename, iteration):

        state = {
            "iteration": iteration,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "model_config": model_cfg,
            "training_config": cfg,
            "fingerprints": fingerprints,
            "history": history,
            "best_val_loss": best_val,
            "rng_state": capture_rng_state(generator)
        }

        atomic_save(
            state,
            checkpoint_dir / filename
        )

    @torch.no_grad()
    def evaluate():

        model.eval()

        results = {}

        for split, dataset in datasets.items():

            eval_generator = (
                torch.Generator(device="cpu")
                .manual_seed(cfg["seed"] + 100)
            )

            total_loss = 0.0
            correct = 0
            total_tokens = 0

            for _ in range(cfg["eval_iters"]):

                x, y = dataset.get_batch(
                    batch_size=cfg["micro_batch_size"],
                    device=device,
                    generator=eval_generator
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=amp_dtype,
                    enabled=use_amp
                ):
                    logits, loss = model(x, y)

                total_loss += (
                    loss.item() * y.numel()
                )

                correct += (
                    logits.argmax(dim=-1) == y
                ).sum().item()

                total_tokens += y.numel()

            mean_loss = total_loss / total_tokens

            results[split] = {
                "loss": mean_loss,
                "perplexity": math.exp(mean_loss),
                "accuracy": correct / total_tokens
            }

        model.train()

        return results

    @torch.no_grad()
    def generate_sample(iteration):

        # Keep sampling independent of training RNG.
        rng_state = capture_rng_state(generator)

        try:

            torch.manual_seed(
                cfg["seed"] + 1000
            )

            prompt = torch.tensor(
                [tokenizer.encode(
                    cfg["generation_prompt"],
                    add_bos=True
                )],
                dtype=torch.long,
                device=device
            )

            output = model.generate(
                prompt,
                max_new_tokens=cfg["generation_tokens"],
                temperature=cfg["temperature"],
                top_k=cfg["top_k"],
                blocked_token_ids=[
                    tokenizer.pad_id,
                    tokenizer.unk_id,
                    tokenizer.bos_id
                ]
            )

            ids = output[0].tolist()

            if tokenizer.eos_id in ids:
                ids = ids[:ids.index(tokenizer.eos_id)]

            text = tokenizer.decode(ids)

            path = experiment_dir / (
                f"sample_{iteration:06d}.txt"
            )

            path.write_text(
                text, encoding="utf-8"
            )

            print(f"\nSample:\n{text}\n")

        finally:

            restore_rng_state(
                rng_state, generator
            )

    accumulation = cfg[
        "gradient_accumulation_steps"
    ]

    tokens_per_step = (
        cfg["micro_batch_size"]
        * accumulation
        * model_cfg["block_size"]
    )

    print("=" * 70)
    print("SOPHOS GPT V2 - PRETRAINING")
    print("=" * 70)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Mixed precision:", use_amp)

    print("Precision:", amp_dtype)

    print(
        "Parameters:",
        f"{model.count_parameters():,}"
    )

    print(
        "Tokens per update:",
        f"{tokens_per_step:,}"
    )

    print(
        "Training iterations:",
        cfg["max_iters"]
    )

    if start_iter >= cfg["max_iters"]:
        print("Training already completed.")
        return

    torch.cuda.reset_peak_memory_stats()

    if start_iter == 0:

        initial = evaluate()

        print("Initial evaluation:", initial)

        best_val = initial["val"]["loss"]

        history.append({
            "iteration": 0,
            **initial
        })

        save_checkpoint("best.pt", 0)
        save_checkpoint("latest.pt", 0)

    model.train()

    start_time = time.perf_counter()

    window_start = start_time

    window_steps = 0

    for iteration in range(
        start_iter, cfg["max_iters"]
    ):

        lr = get_learning_rate(
            iteration,
            cfg["learning_rate"],
            cfg["min_learning_rate"],
            cfg["warmup_iters"],
            cfg["max_iters"]
        )

        update_learning_rate(optimizer, lr)

        optimizer.zero_grad(set_to_none=True)

        accumulated_loss = 0.0

        for _ in range(accumulation):

            x, y = datasets["train"].get_batch(
                batch_size=cfg["micro_batch_size"],
                device=device,
                generator=generator
            )

            with torch.autocast(
                device_type="cuda",
                dtype=amp_dtype,
                enabled=use_amp
            ):

                _, loss = model(x, y)

                scaled_loss = loss / accumulation

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite training loss"
                )

            scaler.scale(
                scaled_loss
            ).backward()

            accumulated_loss += (
                scaled_loss.detach().item()
            )

        scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg["grad_clip"],
            error_if_nonfinite=not scaler.is_enabled()
        )

        scaler.step(optimizer)
        scaler.update()

        step = iteration + 1

        window_steps += 1

        if step % 50 == 0 or args.smoke_test:

            torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - window_start
            )

            throughput = (
                window_steps
                * tokens_per_step
                / elapsed
            )

            peak_memory = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(
                f"Step {step:5d} | "
                f"Loss {accumulated_loss:.4f} | "
                f"LR {lr:.6f} | "
                f"Grad {grad_norm.item():.3f} | "
                f"{throughput:,.0f} tok/s | "
                f"VRAM {peak_memory:.2f} GiB"
            )

            window_start = time.perf_counter()
            window_steps = 0

        if (
            step % cfg["eval_interval"] == 0
            or step == cfg["max_iters"]
        ):

            results = evaluate()

            history.append({
                "iteration": step,
                "learning_rate": lr,
                **results
            })

            val_loss = results["val"]["loss"]

            print(
                f"\nEVAL {step} | "
                f"Train {results['train']['loss']:.4f} | "
                f"Val {val_loss:.4f} | "
                f"Val PPL "
                f"{results['val']['perplexity']:.4f}"
            )

            if val_loss < best_val:

                best_val = val_loss

                save_checkpoint("best.pt", step)

                print("Saved new best model")

            write_json(
                experiment_dir / "history.json",
                history
            )

        if step % cfg["checkpoint_interval"] == 0:

            save_checkpoint("latest.pt", step)

        if step % cfg["generation_interval"] == 0:

            generate_sample(step)

    save_checkpoint(
        "latest.pt",
        cfg["max_iters"]
    )

    save_checkpoint(
        "final.pt",
        cfg["max_iters"]
    )

    elapsed = time.perf_counter() - start_time

    report = {
        "parameters": model.count_parameters(),
        "best_val_loss": best_val,
        "iterations": cfg["max_iters"],
        "tokens_per_update": tokens_per_step,
        "session_tokens": (
            (cfg["max_iters"] - start_iter)
            * tokens_per_step
        ),
        "session_seconds": elapsed,
        "peak_allocated_vram_gib": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        ),
        "gpu": torch.cuda.get_device_name(0),
        "precision": str(amp_dtype)
    }

    write_json(
        experiment_dir / "training_report.json",
        report
    )

    print("\nTRAINING COMPLETED")

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
