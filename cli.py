#!/usr/bin/env python3
"""Unified CLI for MohaRadio Fix (WebUI, AI Restoration, CUDA/CPU Training, Hardware Info)."""

from __future__ import annotations

import json
import sys


def _print_help() -> None:
    print(
        "Usage: python cli.py <command> [options]\n\n"
        "Commands:\n"
        "  webui     Launch interactive oscilloscope & remote GPU WebUI (default port 7860)\n"
        "  restore   Restore degraded VVVF EM / acoustic audio to line voltage & 3-phase gates\n"
        "  train     Train / fine-tune EMRestoreNet V3 on NVIDIA GPU (CUDA AMP) or CPU\n"
        "  analytic  Run classic blind 1P/analytic baseline restorer\n"
        "  hw        Print detected PyTorch / NVIDIA CUDA / CPU hardware info\n\n"
        "Examples:\n"
        "  python cli.py webui --host 0.0.0.0 --port 7860 --open-browser\n"
        "  python cli.py restore input.wav --device auto -o outputs/run1\n"
        "  python cli.py train --device cuda --steps 1500 --batch-size 32\n"
        "  python cli.py hw"
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        _print_help()
        return 0

    cmd, rest = args[0].lower(), args[1:]
    if cmd == "webui":
        from webui.server import main as webui_main
        return webui_main(rest)
    if cmd in ("restore", "infer"):
        from moharadio.infer import main as infer_main
        return infer_main(rest)
    if cmd == "train":
        from moharadio.train import main as train_main
        return train_main(rest)
    if cmd == "analytic":
        from moharadio.analytic_restore import main as analytic_main
        return analytic_main(rest)
    if cmd in ("hw", "info", "device"):
        from moharadio.device_utils import get_hardware_info
        print(json.dumps(get_hardware_info(), indent=2, ensure_ascii=False))
        return 0

    print(f"[ERROR] Unknown command: '{cmd}'\n", file=sys.stderr)
    _print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
