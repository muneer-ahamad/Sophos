
import torch
import torch.nn.functional as F


torch.manual_seed(42)

B = 2  # Batch size
T = 4  # Sequence length
C = 3  # Embedding dimensions

x = torch.randn(B, T, C)

print("=" * 60)
print("SOPHOS - ATTENTION FUNDAMENTALS")
print("=" * 60)

print("\nINPUT TENSOR")
print(x)

print(f"\nInput shape: {x.shape}")


# Method 1: Explicit averaging using loops

xbow = torch.zeros_like(x)

for b in range(B):

    for t in range(T):

        previous_tokens = x[b, :t + 1]

        xbow[b, t] = previous_tokens.mean(
            dim=0
        )

print("\nMETHOD 1 - LOOP-BASED AGGREGATION")
print(xbow)


# Method 2: Matrix multiplication

weights = torch.tril(
    torch.ones(T, T)
)

weights = weights / weights.sum(
    dim=1,
    keepdim=True
)

print("\nMETHOD 2 - ATTENTION WEIGHTS")
print(weights)

xbow2 = weights @ x

print("\nMATRIX MULTIPLICATION OUTPUT")
print(xbow2)

assert torch.allclose(
    xbow,
    xbow2,
    atol=1e-6
)

print("\n[OK] Methods 1 and 2 are equivalent")


# Method 3: Softmax with causal masking

mask = torch.tril(
    torch.ones(T, T)
)

weights = torch.zeros(T, T)

weights = weights.masked_fill(
    mask == 0,
    float("-inf")
)

print("\nMASKED LOGITS")
print(weights)

weights = F.softmax(
    weights,
    dim=-1
)

print("\nMETHOD 3 - SOFTMAX ATTENTION WEIGHTS")
print(weights)

xbow3 = weights @ x

assert torch.allclose(
    xbow,
    xbow3,
    atol=1e-6
)

print("\n[OK] All three methods are equivalent")

print("\nATTENTION FUNDAMENTALS COMPLETED")
