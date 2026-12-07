"""Measure CUDA and mixed-precision availability with in-memory tensors."""

import json
from time import perf_counter

import torch
from torch import nn


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This profile requires a CUDA GPU with bfloat16 support")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    model = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 1, 3, padding=1)).cuda()
    image = torch.randn(16, 1, 64, 384, device="cuda")

    def step():
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(image)
        loss = prediction.float().square().mean()
        loss.backward()
        return loss

    print("CUDA profile started", flush=True)
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    iterations = 50
    for _ in range(iterations):
        loss = step()
    torch.cuda.synchronize()
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite loss in mixed-precision profile")
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "bf16": True,
        "batch_shape": list(image.shape),
        "iterations": iterations,
        "seconds": perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }), flush=True)


if __name__ == "__main__":
    main()
