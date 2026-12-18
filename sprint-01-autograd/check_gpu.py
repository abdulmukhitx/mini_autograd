import time
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available — check your PyTorch wheel or driver.")

props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / (1024 ** 3)
print(f"GPU: {props.name} ({vram_gb:.2f} GB VRAM)")

N = 4096
a_cpu = torch.randn(N, N)
b_cpu = torch.randn(N, N)

# CPU benchmark
t0 = time.perf_counter()
_ = a_cpu @ b_cpu
cpu_ms = (time.perf_counter() - t0) * 1000

# Move to GPU + warm-up (avoids counting initial CUDA kernel setup)
a_gpu = a_cpu.to("cuda")
b_gpu = b_cpu.to("cuda")
_ = a_gpu @ b_gpu
torch.cuda.synchronize()

# GPU benchmark
torch.cuda.synchronize()
t0 = time.perf_counter()
_ = a_gpu @ b_gpu
torch.cuda.synchronize()
gpu_ms = (time.perf_counter() - t0) * 1000

speedup = cpu_ms / gpu_ms
print(f"CPU (4096x4096): {cpu_ms:.2f} ms")
print(f"GPU (4096x4096): {gpu_ms:.2f} ms")
print(f"Speedup: {speedup:.1f}x")