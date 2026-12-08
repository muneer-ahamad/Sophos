
import sys
import json
import math
import inspect
import hashlib
import argparse
import time

from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.gpt import SophosGPT

from src.instruction.dataset import (
    InstructionDataset,
    collate_instruction_batch
)

from src.training.utils import (
    set_seed,
    configure_optimizer,
    get_learning_rate,
    update_learning_rate
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def loss_sum(model, inputs, targets):

    logits, _ = model(inputs)

    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum"
    )


@torch.no_grad()
def evaluate(model, loader, device, use_amp):

    model.eval()

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    for inputs, targets in loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        with torch.autocast(
            device_type=device,
            dtype=torch.float16,
            enabled=use_amp
        ):

            logits, _ = model(inputs)

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum"
            )

        mask = targets != -100

        total_loss += loss.item()
        total_tokens += mask.sum().item()

        total_correct += (
            (logits.argmax(dim=-1) == targets) & mask
        ).sum().item()

    model.train()

    mean_loss = total_loss / total_tokens

    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "accuracy": total_correct / total_tokens,
        "supervised_tokens": total_tokens
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    cfg = json.loads(
        (ROOT / "configs/instruction_training.json")
        .read_text(encoding="utf-8")
    )

    if args.smoke_test:

        cfg.update({
            "experiment_name": "sophos-instruct-smoke",
            "epochs": 1,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 2
        })

    set_seed(cfg["seed"])

    device = (
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    if device == "cpu" and not args.smoke_test:
        raise RuntimeError("GPU required for full training")

    if device == "cpu":
        torch.set_num_threads(2)

    use_amp = (
        device == "cuda"
        and cfg["mixed_precision"]
    )

    BASE = ROOT / "artifacts/models/sophos-v2-base"
    DATA = ROOT / "data/instruction/tokenized"

    OUT = (
        ROOT / "checkpoints/instruction"
        / cfg["experiment_name"]
    )

    OUT.mkdir(parents=True, exist_ok=True)

    if (OUT / "latest.pt").exists():
        raise FileExistsError(
            f"Existing training checkpoint: {OUT}"
        )

    metadata = json.loads(
        (DATA / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert sha256(BASE / "model.pt") == (
        metadata["base_model_sha256"]
    )

    assert sha256(BASE / "tokenizer.json") == (
        metadata["tokenizer_sha256"]
    )

    for split in ["train", "val"]:

        assert sha256(DATA / f"{split}.pt") == (
            metadata["splits"][split]["sha256"]
        )

    checkpoint = torch.load(
        BASE / "model.pt",
        map_location="cpu",
        weights_only=True
    )

    model_cfg = checkpoint["model_config"]

    signature = inspect.signature(
        SophosGPT.__init__
    )

    model = SophosGPT(**{
        key: value
        for key, value in model_cfg.items()
        if key in signature.parameters
    })

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    del checkpoint

    train_records = torch.load(
        DATA / "train.pt",
        weights_only=True,
        map_location="cpu"
    )

    val_records = torch.load(
        DATA / "val.pt",
        weights_only=True,
        map_location="cpu"
    )

    if args.smoke_test:

        train_records = train_records[:16]
        val_records = val_records[:8]

    generator = torch.Generator().manual_seed(
        cfg["seed"]
    )

    train_loader = DataLoader(
        InstructionDataset(train_records),
        batch_size=cfg["micro_batch_size"],
        shuffle=True,
        generator=generator,
        collate_fn=collate_instruction_batch
    )

    val_loader = DataLoader(
        InstructionDataset(val_records),
        batch_size=cfg["micro_batch_size"],
        shuffle=False,
        collate_fn=collate_instruction_batch
    )

    optimizer = configure_optimizer(
        model,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        betas=(cfg["beta1"], cfg["beta2"])
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    accumulation = cfg[
        "gradient_accumulation_steps"
    ]

    updates_per_epoch = math.ceil(
        len(train_loader) / accumulation
    )

    total_updates = (
        updates_per_epoch * cfg["epochs"]
    )

    warmup = max(
        1,
        int(total_updates * cfg["warmup_ratio"])
    )

    history = []
    step = 0
    best_val_loss = float("inf")
    started = time.perf_counter()

    def save(name, epoch):

        path = OUT / name
        temporary = path.with_suffix(".tmp")

        torch.save({
            "model_config": model_cfg,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "training_config": cfg,
            "dataset_metadata": metadata,
            "epoch": epoch,
            "step": step,
            "best_val_loss": best_val_loss,
            "history": history
        }, temporary)

        temporary.replace(path)

    print("INSTRUCTION FINE-TUNING")
    print("=" * 60)
    print("Device:", device)
    print("Parameters:", model.count_parameters())
    print("Train examples:", len(train_records))
    print("Validation examples:", len(val_records))
    print("Total planned updates:", total_updates)
    print("FP16:", use_amp)

    baseline = evaluate(
        model, val_loader, device, use_amp
    )

    history.append({
        "epoch": 0,
        "validation": baseline
    })

    best_val_loss = baseline["loss"]

    save("best.pt", 0)
    save("latest.pt", 0)

    print("BASELINE:", baseline, flush=True)

    for epoch in range(1, cfg["epochs"] + 1):

        model.train()

        epoch_loss = 0.0
        epoch_tokens = 0

        iterator = iter(train_loader)

        for _ in range(updates_per_epoch):

            batches = []

            for _ in range(accumulation):

                try:
                    batches.append(next(iterator))
                except StopIteration:
                    break

            if not batches:
                break

            # Normalize over all supervised tokens
            # in this accumulated batch.
            supervised = sum(
                (targets != -100).sum().item()
                for _, targets in batches
            )

            if supervised == 0:
                raise RuntimeError("No supervised targets")

            lr = get_learning_rate(
                step,
                cfg["learning_rate"],
                cfg["min_learning_rate"],
                warmup,
                total_updates
            )

            update_learning_rate(optimizer, lr)

            optimizer.zero_grad(set_to_none=True)

            for inputs, targets in batches:

                inputs = inputs.to(device)
                targets = targets.to(device)

                with torch.autocast(
                    device_type=device,
                    dtype=torch.float16,
                    enabled=use_amp
                ):

                    summed = loss_sum(
                        model, inputs, targets
                    )

                    loss = summed / supervised

                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")

                scaler.scale(loss).backward()

                epoch_loss += summed.item()

                epoch_tokens += (
                    targets != -100
                ).sum().item()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg["grad_clip"],
                error_if_nonfinite=not use_amp
            )

            scaler.step(optimizer)
            scaler.update()

            step += 1

            if step % 25 == 0 or args.smoke_test:

                print(
                    f"Epoch {epoch} | "
                    f"Step {step}/{total_updates} | "
                    f"Loss {epoch_loss / epoch_tokens:.4f}",
                    flush=True
                )

        validation = evaluate(
            model,
            val_loader,
            device,
            use_amp
        )

        record = {
            "epoch": epoch,
            "step": step,
            "train_loss": epoch_loss / epoch_tokens,
            "validation": validation
        }

        history.append(record)

        if validation["loss"] < best_val_loss:

            best_val_loss = validation["loss"]
            save("best.pt", epoch)

            print("Saved new best model")

        save("latest.pt", epoch)

        print(json.dumps(record, indent=4))

    report = {
        "experiment": cfg["experiment_name"],
        "parameters": model.count_parameters(),
        "best_validation_loss": best_val_loss,
        "attempted_updates": step,
        "seconds": time.perf_counter() - started,
        "history": history
    }

    (OUT / "training_report.json").write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nFINE-TUNING COMPLETE")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
