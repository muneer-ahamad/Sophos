
import sys
import json
import inspect
import torch

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.gpt import SophosGPT
from src.tokenizer.bpe_tokenizer_v2 import BPETokenizer

EXPORT = ROOT / "artifacts/models/sophos-v2-base"

for filename in [
    "model.pt",
    "tokenizer.json",
    "config.json",
    "evaluation_report.json"
]:
    assert (EXPORT / filename).exists(), f"Missing: {filename}"
    print("[OK]", filename)

checkpoint = torch.load(
    EXPORT / "model.pt",
    map_location="cpu",
    weights_only=True
)

signature = inspect.signature(SophosGPT.__init__)

model = SophosGPT(**{
    key: value
    for key, value in checkpoint["model_config"].items()
    if key in signature.parameters
})

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

tokenizer = BPETokenizer.load(
    EXPORT / "tokenizer.json"
)

report = json.loads(
    (EXPORT / "evaluation_report.json")
    .read_text(encoding="utf-8")
)

print("\nFINAL MODEL")
print("=" * 60)
print("Parameters:", model.count_parameters())
print("Pretraining iterations:", checkpoint["pretraining_iterations"])
print("Pretraining tokens:", checkpoint["pretraining_tokens"])

print("\nEVALUATION REPORT")
print(json.dumps(report, indent=4))

print("\nFINAL MODEL VERIFIED SUCCESSFULLY")
