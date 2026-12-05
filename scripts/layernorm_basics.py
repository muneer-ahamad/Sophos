
import torch
import torch.nn as nn


torch.manual_seed(42)

B = 2
T = 4
C = 8

x = torch.randn(B, T, C) * 5 + 10

eps = 1e-5

print("=" * 60)
print("SOPHOS - LAYER NORMALIZATION")
print("=" * 60)

print("\nORIGINAL INPUT")
print(x[0])

print("\nMean before normalization:")
print(x.mean(dim=-1))

print("\nVariance before normalization:")
print(x.var(dim=-1, unbiased=False))


# Manual layer normalization

mean = x.mean(
    dim=-1,
    keepdim=True
)

variance = x.var(
    dim=-1,
    keepdim=True,
    unbiased=False
)

manual_output = (
    (x - mean) /
    torch.sqrt(variance + eps)
)


# PyTorch layer normalization

layer_norm = nn.LayerNorm(
    C,
    eps=eps
)

output = layer_norm(x)

print("\nNORMALIZED OUTPUT")
print(output[0])

print("\nMean after normalization:")
print(output.mean(dim=-1))

print("\nVariance after normalization:")
print(output.var(dim=-1, unbiased=False))

assert torch.allclose(
    manual_output,
    output,
    atol=1e-6
)

print("\n[OK] Manual and PyTorch implementations match")

print("\nTrainable scale:")
print(layer_norm.weight)

print("\nTrainable bias:")
print(layer_norm.bias)

print("\nLAYER NORMALIZATION COMPLETED")
