#!/usr/bin/env python3
"""Hardware Device Resolution & NVIDIA CUDA / CPU Runtime Telemetry."""

from __future__ import annotations

import os
import platform
import torch


def resolve_device(requested: str = "auto", cpu_threads: int = 8) -> torch.device:
    """Resolve 'auto' | 'cuda' | 'cuda:N' | 'mps' | 'cpu' and configure backend flags."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        if req.startswith("cuda") and not torch.cuda.is_available():
            print("[WARN] CUDA requested but torch.cuda.is_available() is False; falling back to CPU.")
            dev = torch.device("cpu")
        else:
            dev = torch.device(req)

    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
    else:
        if cpu_threads > 0:
            torch.set_num_threads(cpu_threads)
    return dev


def get_amp_dtype(device: torch.device) -> tuple[bool, torch.dtype]:
    """Return (use_amp, amp_dtype) -> prefers BF16 on Ampere+/RTX30+, FP16 on older CUDA."""
    if device.type != "cuda":
        return False, torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def get_hardware_info() -> dict:
    """Collect live GPU / CPU telemetry for CLI & WebUI status display."""
    cuda_ok = torch.cuda.is_available()
    info: dict = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda if cuda_ok else None,
        "gpu_count": torch.cuda.device_count() if cuda_ok else 0,
        "cpu_count": os.cpu_count() or 1,
        "cpu_threads": torch.get_num_threads(),
    }
    if cuda_ok and torch.cuda.device_count() > 0:
        props = torch.cuda.get_device_properties(0)
        vram_tot = props.total_memory / (1024 ** 3)
        vram_res = torch.cuda.memory_reserved(0) / (1024 ** 3)
        use_amp, dt = get_amp_dtype(torch.device("cuda:0"))
        info.update({
            "default_device": "cuda:0",
            "device_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_total_gb": round(vram_tot, 2),
            "vram_reserved_gb": round(vram_res, 2),
            "amp_dtype": str(dt).replace("torch.", "") if use_amp else "fp32",
        })
    else:
        info.update({
            "default_device": "cpu",
            "device_name": f"{platform.processor() or 'x86_64/ARM CPU'} ({os.cpu_count() or 1} logical cores)",
            "vram_total_gb": 0.0,
            "vram_reserved_gb": 0.0,
            "amp_dtype": "fp32",
        })
    return info
