#!/usr/bin/env python3
"""NVIDIA CUDA (AMP + Multi-Worker DataLoader) & CPU Trainer for `EMRestoreNet` V4."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import threading
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from .audio_io import REPO_ROOT
from .device_utils import get_amp_dtype, resolve_device
from .model import EMRestoreNet
from .spectral_denoise import denoise_em_recording
from .synth_dataset import (
    ProjectAngleLutBank,
    degrade_em_recording,
    inject_episodic_burst_corruption,
    synthesize_recipe_segment,
)


def _synthesize_single_sample(
    rng: np.random.Generator,
    lut_bank: ProjectAngleLutBank,
    dur_exact: float,
    sr: int,
    severity: str,
    apply_predenoise_prob: float,
    burst_prob: float = 0.56,
    force_single_mode_for_burst: bool = False,
) -> tuple[np.ndarray, np.float32, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = int(round(dur_exact * sr))
    want_burst = (burst_prob > 0.0) and (rng.random() < burst_prob)
    clean = synthesize_recipe_segment(
        rng,
        lut_bank,
        dur_s=dur_exact,
        sr=sr,
        force_continuous_mode=(force_single_mode_for_burst or want_burst),
    )
    y_deg, ref_s = degrade_em_recording(rng, clean, sr=sr, severity=severity)
    act_gt = np.abs(clean["m_traj"]) > 0  # type: ignore[arg-type]

    true_corrupt = np.zeros(N, dtype=np.float32)
    if want_burst and int(np.sum(act_gt)) > int(0.70 * N):
        y_deg, true_corrupt = inject_episodic_burst_corruption(
            rng, y_deg, act_gt, sr=sr, n_spans=(1 if force_single_mode_for_burst else None)
        )

    # Only mark residual un-repaired corruption for neural skip-gating!
    # If Stage-1 denoise_em_recording already repaired a span, that span in y_deg is now clean waveform.
    residual_corrupt = true_corrupt.copy()
    if apply_predenoise_prob > 0.0 and rng.random() < apply_predenoise_prob:
        y_dn, dn_rep = denoise_em_recording(y_deg, sr, inpaint_bursts=True)
        y_deg = y_dn.astype(np.float32)
        if dn_rep.corruption_mask is not None:
            residual_corrupt = np.maximum(0.0, true_corrupt - dn_rep.corruption_mask).astype(np.float32)
        ref_s = (
            float(np.percentile(np.abs(y_deg[act_gt]), 98.5))
            if np.any(act_gt)
            else float(np.max(np.abs(y_deg)) * 4.0 + 1e-3)
        )
        ref_s = max(ref_s, 1e-5)

    q_ab: np.ndarray = clean["q_ab"]         # type: ignore[assignment]
    v_ab: np.ndarray = clean["v_ab_aa"]      # type: ignore[assignment]
    vf1_sin: np.ndarray = clean["v_f1_ab"]   # type: ignore[assignment]
    vf1_cos: np.ndarray = clean["v_f1_cos"]  # type: ignore[assignment]

    edges = np.zeros(N, dtype=np.float32)
    edges[1:] = (q_ab[1:] != q_ab[:-1]).astype(np.float32)
    near_edge = (np.convolve(edges, np.ones(7, dtype=np.float32), mode="same") > 0).astype(np.float32)
    # Inverse-duty active pulse boost so ultra-narrow 2%..8% duty breakaway pulses (e.g. t=0.4..3s)
    # are never drowned out by 95%+ zero background samples!
    act_bin = (np.abs(q_ab) > 0).astype(np.float32)
    act_duty = float(np.mean(act_bin))
    duty_boost = float(np.clip(0.24 / max(act_duty, 0.025), 0.85, 5.5)) if act_duty > 1e-4 else 1.0
    w = (
        1.0
        + duty_boost * act_bin
        + 2.5 * near_edge
        + 2.3 * true_corrupt * (1.0 + 0.8 * near_edge)
    )

    return (
        y_deg.astype(np.float32),
        np.float32(ref_s),
        np.zeros(N, dtype=np.float32),
        residual_corrupt,
        q_ab.astype(np.int64) + 1,
        v_ab.astype(np.float32),
        vf1_sin.astype(np.float32),
        vf1_cos.astype(np.float32),
        w.astype(np.float32),
    )


class RecipeIterableDataset(IterableDataset):
    """Infinite multi-worker stream of synthetic degraded & burst-corrupted VVVF recipes."""

    def __init__(
        self,
        dur_s: float = 0.80,
        sr: int = 48000,
        severity: str = "mixed",
        predenoise_prob: float = 0.42,
        burst_prob: float = 0.56,
        base_seed: int = 20261231,
    ) -> None:
        super().__init__()
        n_samp = ((int(round(dur_s * sr)) + 127) // 128) * 128
        self.dur_exact = n_samp / sr
        self.sr = sr
        self.severity = severity
        self.predenoise_prob = predenoise_prob
        self.burst_prob = burst_prob
        self.base_seed = base_seed

    def __iter__(self):
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        rng = np.random.default_rng(self.base_seed + wid * 100003)
        lut_bank = ProjectAngleLutBank()
        while True:
            yield _synthesize_single_sample(
                rng,
                lut_bank,
                self.dur_exact,
                self.sr,
                self.severity,
                self.predenoise_prob,
                burst_prob=self.burst_prob,
            )


def make_fixed_val_batch(
    seed: int,
    lut_bank: ProjectAngleLutBank,
    batch_size: int,
    dur_s: float,
    sr: int,
    severity: str,
    burst_prob: float = 0.0,
    predenoise_prob: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    rng = np.random.default_rng(seed)
    n_samp = ((int(round(dur_s * sr)) + 127) // 128) * 128
    dur_exact = n_samp / sr
    rows = [
        _synthesize_single_sample(
            rng,
            lut_bank,
            dur_exact,
            sr,
            severity,
            predenoise_prob,
            burst_prob=burst_prob,
            force_single_mode_for_burst=(burst_prob >= 0.99),
        )
        for _ in range(batch_size)
    ]
    cols = list(zip(*rows))
    return tuple(torch.from_numpy(np.stack(c, axis=0)) for c in cols)


def compute_loss_v4(
    logits_3: torch.Tensor,
    v_analog: torch.Tensor,
    v_f1_sin: torch.Tensor,
    v_f1_cos: torch.Tensor,
    corr_logits: torch.Tensor,
    y_cls: torch.Tensor,
    v_target: torch.Tensor,
    v_f1_sin_true: torch.Tensor,
    v_f1_cos_true: torch.Tensor,
    true_corrupt: torch.Tensor,
    weights: torch.Tensor,
    wins: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """FP32-safe Joint Focal-Edge CE + Masked Inpaint Loss + Quadrature Phase Lock + Multi-STFT."""
    lg32 = logits_3.float()
    va32 = v_analog.float()
    vfs32 = v_f1_sin.float()
    vfc32 = v_f1_cos.float()
    cl32 = corr_logits.float()

    ce_raw = F.cross_entropy(lg32, y_cls, reduction="none")
    pt = torch.exp(-ce_raw)
    focal_ce = ((1.0 - pt) ** 1.3) * ce_raw
    loss_ce = torch.sum(focal_ce * weights) / torch.sum(weights)

    probs = F.softmax(lg32, dim=1)
    dice_loss = torch.tensor(0.0, device=lg32.device)
    for cls_idx in (0, 2):
        p_c = probs[:, cls_idx, :]
        t_c = (y_cls == cls_idx).float()
        inter = torch.sum(p_c * t_c)
        denom = torch.sum(p_c) + torch.sum(t_c) + 1.0
        dice_loss = dice_loss + (1.0 - (2.0 * inter + 1.0) / denom)
    dice_loss = 0.5 * dice_loss

    loss_f1 = 0.55 * F.smooth_l1_loss(vfs32, v_f1_sin_true, beta=0.10) + 0.45 * F.smooth_l1_loss(vfc32, v_f1_cos_true, beta=0.10)

    wav_err = F.smooth_l1_loss(va32, v_target, beta=0.08, reduction="none")
    w_wav = 1.0 + 2.2 * true_corrupt
    loss_wav = torch.sum(wav_err * w_wav) / torch.sum(w_wav)
    loss_slope = F.l1_loss(va32[:, 1:] - va32[:, :-1], v_target[:, 1:] - v_target[:, :-1])

    # Supervise neural burst/dropout anomaly detector (pos_weight=3.0 since bursts cover ~10-20% of timeline)
    pos_w = torch.tensor(3.0, device=cl32.device)
    loss_corr = F.binary_cross_entropy_with_logits(cl32, true_corrupt, pos_weight=pos_w)

    dev_type = va32.device.type if va32.device.type in ("cuda", "cpu") else "cpu"
    loss_spec = torch.tensor(0.0, device=va32.device)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        for nfft, win in wins.items():
            hop = nfft // 4
            sp = torch.abs(torch.stft(va32, n_fft=nfft, hop_length=hop, win_length=nfft, window=win, return_complex=True))
            st = torch.abs(torch.stft(v_target, n_fft=nfft, hop_length=hop, win_length=nfft, window=win, return_complex=True))
            loss_spec = loss_spec + F.l1_loss(torch.log1p(sp), torch.log1p(st))
    loss_spec = loss_spec / len(wins)

    tot = (
        loss_ce
        + 0.45 * dice_loss
        + 0.70 * loss_f1
        + 0.85 * loss_wav
        + 1.10 * loss_slope
        + 0.28 * loss_spec
        + 0.32 * loss_corr
    )
    return tot, {
        "tot": float(tot.item()),
        "ce": float(loss_ce.item()),
        "dice": float(dice_loss.item()),
        "f1_ph": float(loss_f1.item()),
        "wav": float(loss_wav.item()),
        "corr": float(loss_corr.item()),
    }


@torch.no_grad()
def evaluate_val(
    model: EMRestoreNet,
    val_sets: dict[str, tuple[torch.Tensor, ...]],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    model.eval()
    use_amp, amp_dtype = get_amp_dtype(device)
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    out: dict[str, dict[str, float]] = {}

    for name, (vx, vr, vhint, vcorr, vy, vv, vf1_s, _vf1_c, _vw) in val_sets.items():
        vx_d, vr_d, vh_d = vx.to(device), vr.to(device), vhint.to(device)
        vcorr_d = vcorr.to(device)
        vy_d, vv_d, vf1_d = vy.to(device), vv.to(device), vf1_s.to(device)
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
            lg, va, vf1_h = model(vx_d, vr_d, corrupt_hint=vh_d)
        lg, va, vf1_h = lg.float(), va.float(), vf1_h.float()

        pred_cls = torch.argmax(lg, dim=1)
        acc = float((pred_cls == vy_d).float().mean().item() * 100.0)
        true_act = vy_d != 1
        pred_act = pred_cls != 1
        tp = float(((pred_cls == vy_d) & true_act).float().sum().item())
        fp = float((pred_act & (pred_cls != vy_d)).float().sum().item())
        fn = float((true_act & (pred_cls != vy_d)).float().sum().item())
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0) * 100.0
        rmse = float(torch.sqrt(torch.mean((va - vv_d) ** 2)).item())
        f1_act = torch.abs(vf1_d) > 0.25
        pol_corr = float(((vf1_h * vf1_d) > 0.0)[f1_act].float().mean().item() * 100.0) if torch.any(f1_act) else 100.0

        rec_m: dict[str, float] = {
            "acc": round(acc, 2),
            "pulse_f1": round(f1, 2),
            "rmse": round(rmse, 4),
            "pol_lock": round(pol_corr, 1),
        }
        # Evaluate pulse prediction F1 & RMSE strictly INSIDE the burst-corrupted gap!
        in_gap = vcorr_d > 0.35
        if torch.any(in_gap):
            g_tp = float(((pred_cls == vy_d) & true_act & in_gap).float().sum().item())
            g_fp = float((pred_act & (pred_cls != vy_d) & in_gap).float().sum().item())
            g_fn = float((true_act & (pred_cls != vy_d) & in_gap).float().sum().item())
            gap_f1 = (2.0 * g_tp) / max(2.0 * g_tp + g_fp + g_fn, 1.0) * 100.0
            gap_rmse = float(torch.sqrt(torch.mean(((va - vv_d)[in_gap]) ** 2)).item())
            rec_m["gap_f1"] = round(gap_f1, 2)
            rec_m["gap_rmse"] = round(gap_rmse, 4)

        out[name] = rec_m
    model.train()
    return out


def run_training(
    steps: int = 320,
    batch_size: int | None = None,
    dur_s: float = 0.80,
    base_ch: int = 28,
    lr: float = 1.6e-3,
    device: str = "auto",
    num_workers: int | None = None,
    threads: int = 8,
    from_scratch: bool = False,
    out_ckpt: pathlib.Path | str | None = None,
    val_every: int = 25,
    progress_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """Train EMRestoreNet V4 (with burst-noise waveform prediction) on NVIDIA CUDA or CPU."""
    dev = resolve_device(device, cpu_threads=threads)
    use_amp, amp_dtype = get_amp_dtype(dev)
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

    if batch_size is None:
        batch_size = 24 if dev.type == "cuda" else 12
    if num_workers is None:
        num_workers = min(8, max(2, (os.cpu_count() or 4) // 2)) if dev.type == "cuda" else 0

    default_ckpt = REPO_ROOT / "checkpoints" / "em_restore_net.pt"
    ckpt_p = pathlib.Path(out_ckpt) if out_ckpt else default_ckpt
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(202612)
    lut_bank = ProjectAngleLutBank()

    model = EMRestoreNet(base_ch=base_ch)
    n_params = sum(p.numel() for p in model.parameters())
    warm_loaded = 0
    warm_src = ckpt_p if ckpt_p.exists() else default_ckpt
    if (not from_scratch) and warm_src.exists():
        try:
            prev = torch.load(str(warm_src), map_location="cpu", weights_only=False)
            prev_sd = prev.get("model_state", {})
            cur_sd = model.state_dict()
            matched = {k: v for k, v in prev_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
            cur_sd.update(matched)
            model.load_state_dict(cur_sd)
            warm_loaded = len(matched)
        except Exception:
            warm_loaded = 0

    model.to(dev)

    val_sets = {
        "mild": make_fixed_val_batch(9991, lut_bank, batch_size=10, dur_s=dur_s, sr=48000, severity="mild", burst_prob=0.0),
        "extreme": make_fixed_val_batch(9992, lut_bank, batch_size=12, dur_s=dur_s, sr=48000, severity="extreme", burst_prob=0.0),
        "burst": make_fixed_val_batch(9993, lut_bank, batch_size=14, dur_s=dur_s, sr=48000, severity="mixed", burst_prob=1.0, predenoise_prob=0.5),
    }

    ds = RecipeIterableDataset(dur_s=dur_s, sr=48000, severity="mixed", predenoise_prob=0.42, burst_prob=0.56)
    loader_kwargs: dict = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": (dev.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(ds, **loader_kwargs)
    data_iter = iter(loader)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(steps, 2), pct_start=0.12, final_div_factor=25.0
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    stft_wins = {n: torch.hann_window(n, device=dev) for n in (256, 1024, 2048)}

    best_score = -1.0
    history: list[dict] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(1, steps + 1):
        if stop_event is not None and stop_event.is_set():
            break

        bx, br, bhint, bcorr, by, bv, bf1s, bf1c, bw = next(data_iter)
        non_blk = dev.type == "cuda"
        bx = bx.to(dev, non_blocking=non_blk)
        br = br.to(dev, non_blocking=non_blk)
        bhint = bhint.to(dev, non_blocking=non_blk)
        bcorr = bcorr.to(dev, non_blocking=non_blk)
        by = by.to(dev, non_blocking=non_blk)
        bv = bv.to(dev, non_blocking=non_blk)
        bf1s = bf1s.to(dev, non_blocking=non_blk)
        bf1c = bf1c.to(dev, non_blocking=non_blk)
        bw = bw.to(dev, non_blocking=non_blk)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
            lg, va, vf1_s_h, vf1_c_h, corr_lg = model(bx, br, corrupt_hint=bhint, return_aux=True)
            loss, metrics = compute_loss_v4(
                lg, va, vf1_s_h, vf1_c_h, corr_lg, by, bv, bf1s, bf1c, bcorr, bw, stft_wins
            )

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()

        el = time.perf_counter() - t0
        do_val = (step == 1) or (step % max(1, val_every) == 0) or (step == steps)
        rec: dict = {
            "step": step,
            "total_steps": steps,
            "elapsed_s": round(el, 1),
            "device": str(dev),
            **metrics,
        }
        if do_val:
            val_res = evaluate_val(model, val_sets, dev)
            gap_f1 = val_res["burst"].get("gap_f1", val_res["burst"]["pulse_f1"])
            comb_f1 = (
                0.25 * val_res["mild"]["pulse_f1"]
                + 0.40 * val_res["extreme"]["pulse_f1"]
                + 0.35 * gap_f1
            )
            rec["val"] = val_res
            rec["combined_f1"] = round(comb_f1, 2)
            history.append(rec)
            if comb_f1 >= best_score:
                best_score = comb_f1
                torch.save({
                    "version": 4,
                    "step": step,
                    "base_ch": base_ch,
                    "n_params": n_params,
                    "warm_loaded": warm_loaded,
                    "device_trained": str(dev),
                    "val_metrics": val_res,
                    "val_acc_pct": val_res["extreme"]["acc"],
                    "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                }, str(ckpt_p))

        if progress_cb is not None:
            progress_cb(rec)

    hist_path = ckpt_p.with_suffix(".history.json")
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "checkpoint": str(ckpt_p),
        "best_combined_f1": round(best_score, 2),
        "steps_completed": history[-1]["step"] if history else 0,
        "device": str(dev),
        "n_params": n_params,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train EMRestoreNet V4 (Waveform Predictor) on NVIDIA GPU or CPU.")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=None, help="Default: 24 on CUDA, 12 on CPU")
    ap.add_argument("--dur-s", type=float, default=0.80)
    ap.add_argument("--base-ch", type=int, default=28, help="28 (~1.23M params) or 44 (~3.0M params for large GPU)")
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cuda:0 | cpu")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader CPU workers (auto on CUDA)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--out-ckpt", type=pathlib.Path, default=REPO_ROOT / "checkpoints" / "em_restore_net.pt")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    def _on_step(rec: dict) -> None:
        if "val" in rec:
            v = rec["val"]
            gap_s = f" | BurstGap F1={v['burst'].get('gap_f1', 0.0):5.1f}% RMSE={v['burst'].get('gap_rmse', 0.0):.3f}" if "burst" in v else ""
            print(
                f"Step {rec['step']:4d}/{rec['total_steps']} ({rec['elapsed_s']:6.1f}s) [{rec['device']}] | "
                f"loss={rec['tot']:.4f} | Mild F1={v['mild']['pulse_f1']:5.1f}% | "
                f"Extreme F1={v['extreme']['pulse_f1']:5.1f}%{gap_s}",
                flush=True,
            )

    res = run_training(
        steps=args.steps,
        batch_size=args.batch_size,
        dur_s=args.dur_s,
        base_ch=args.base_ch,
        lr=args.lr,
        device=args.device,
        num_workers=args.workers,
        threads=args.threads,
        from_scratch=args.from_scratch,
        out_ckpt=args.out_ckpt,
        val_every=args.val_every,
        progress_cb=_on_step,
    )
    print(f"\n[Done] Best V4 checkpoint saved to: {res['checkpoint']} (combined F1 = {res['best_combined_f1']:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
