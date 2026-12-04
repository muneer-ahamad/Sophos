
import sys
import platform
import torch

print("=" * 45)
print("SOPHOS - Environment Check")
print("=" * 45)

print(f"Python Version: {sys.version}")
print(f"Operating System: {platform.system()}")
print(f"Processor: {platform.processor()}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CPU Threads: {torch.get_num_threads()}")

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Training Device: {device}")

# Verify tensor operations
a = torch.randn(3, 3, device=device)
b = torch.randn(3, 3, device=device)

result = a @ b

print("\nMatrix Multiplication Test:")
print(result)

# Verify automatic differentiation
x = torch.tensor(
    3.0, device=device, requires_grad=True
)

y = x ** 2
y.backward()

print(f"\nAutograd Test: {x.grad.item()}")
assert x.grad.item() == 6.0

print("\nEnvironment check successful!")
