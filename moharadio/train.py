#!/usr/bin/env python3
"""NVIDIA CUDA (AMP + Multi-Worker DataLoader) & CPU Trainer for `EMRestoreNet` V4.3.

Features:
  - 4-Stage Progressive Noise & Interference Curriculum (S0 Mild -> S1 Moderate -> S2 Harsh -> S3 Full Mix)
    synchronized across persistent multi-worker DataLoaders via shared CPU memory;
  - 3-Stage Waveform Processing Views for both synthetic and real recordings:
      * Stage 0 (`raw`)      : Original / degraded EM pickup waveform
      * Stage 1 (`stage1`)   : De-clicked + stationary SIV/mains comb-notched + dynamic rumble filtered
      * Stage 2 (`processed`): Full Stage-1 denoised + burst-inpainted + slanted-ridge Wiener + 3-phase demixed
  - Multi-Recording Real Anchor Mixing with source-balanced sampling and progressive noise re-augmentation;
  - Dual Real Held-Out Validation (`real_raw` + `real_proc`) alongside synthetic `mild`, `extreme`, `burst`,
    and `cutoff_lowm` benchmarks.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import threading
import time
from typing import Callable

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from .audio_io import REPO_ROOT
from .device_utils import get_amp_dtype, resolve_device
from .model import EMRestoreNet
from .spectral_denoise import (
    declick_arcing_impulses,
    denoise_em_recording,
    track_slanted_f1_and_denoise_stft,
)
from .synth_dataset import (
    ProjectAngleLutBank,
    degrade_em_recording,
    inject_episodic_burst_corruption,
    progressive_augment_real_waveform,
    synthesize_recipe_segment,
)


def _recompute_ref_scale(y: np.ndarray, act_mask: np.ndarray) -> float:
    if np.any(act_mask):
        abs_a = np.abs(y[act_mask])
        ref_s = float(max(np.percentile(abs_a, 98.5), 0.72 * np.percentile(abs_a, 99.6)))
    else:
        ref_s = float(np.max(np.abs(y)) * 4.0 + 1e-3)
    return max(ref_s, 1e-5)


def _apply_processing_stage(
    y_in: np.ndarray,
    sr: int,
    view_kind: str,
    true_corrupt: np.ndarray,
    act_mask: np.ndarray,
) -> tuple[np.ndarray, float | None, np.ndarray]:
    """Apply Stage-1 intermediate or Stage-2 full Stage-1 denoising to a waveform."""
    if view_kind == "stage1":
        y_dc, _ = declick_arcing_impulses(y_in, sr)
        y_st1, _, _, _, _, _ = track_slanted_f1_and_denoise_stft(
            y_dc, sr, remove_stationary=True, remove_rumble=True, ridge_wiener=False
        )
        y_f32 = y_st1.astype(np.float32)
        return y_f32, _recompute_ref_scale(y_f32, act_mask), true_corrupt.copy()
    if view_kind == "processed":
        y_dn, dn_rep = denoise_em_recording(y_in, sr, inpaint_bursts=True)
        y_f32 = y_dn.astype(np.float32)
        if dn_rep.corruption_mask is not None:
            res_corr = np.maximum(0.0, true_corrupt - dn_rep.corruption_mask).astype(np.float32)
        else:
            res_corr = true_corrupt.copy()
        return y_f32, _recompute_ref_scale(y_f32, act_mask), res_corr
    return y_in.astype(np.float32), None, true_corrupt.copy()


def _curriculum_stage_label(progress: float, enabled: bool) -> str:
    if not enabled:
        return "MIX"
    if progress < 0.15:
        return "S0"
    if progress < 0.40:
        return "S1"
    if progress < 0.75:
        return "S2"
    return "S3"


def _resolve_curriculum(
    progress: float,
    rng: np.random.Generator,
    enabled: bool = True,
) -> tuple[int, str, float, tuple[float, float, float], tuple[float, float, float], int]:
    """Map normalized training progress [0, 1] -> progressive noise & 3-stage processing schedule."""
    if (not enabled) or progress >= 0.75:
        sev = str(rng.choice(["stage0_mild", "stage1_mod", "stage2_harsh", "extreme"], p=[0.20, 0.25, 0.35, 0.20]))
        real_lvl = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.25, 0.35, 0.20]))
        return 3, sev, 0.52, (0.35, 0.25, 0.40), (0.35, 0.25, 0.40), real_lvl
    if progress < 0.15:
        return 0, "stage0_mild", 0.15, (0.45, 0.20, 0.35), (0.40, 0.20, 0.40), 0
    if progress < 0.40:
        sev = "stage1_mod" if rng.random() < 0.80 else "stage0_mild"
        return 1, sev, 0.35, (0.34, 0.33, 0.33), (0.34, 0.33, 0.33), 1
    sev = str(rng.choice(["stage0_mild", "stage1_mod", "stage2_harsh", "extreme"], p=[0.10, 0.20, 0.55, 0.15]))
    return 2, sev, 0.50, (0.35, 0.25, 0.40), (0.35, 0.25, 0.40), 2


def _compute_sample_weights(
    q_ab: np.ndarray,
    true_corrupt: np.ndarray,
    is_cutoff_silent: np.ndarray | None = None,
) -> np.ndarray:
    """Compute sample loss weights balancing narrow breakaway pulses, switching edges, bursts & cutoffs."""
    N = len(q_ab)
    edges = np.zeros(N, dtype=np.float32)
    edges[1:] = (q_ab[1:] != q_ab[:-1]).astype(np.float32)
    near_edge = (np.convolve(edges, np.ones(7, dtype=np.float32), mode="same") > 0).astype(np.float32)
    act_bin = (np.abs(q_ab) > 0).astype(np.float32)
    act_duty = float(np.mean(act_bin))
    duty_boost = float(np.clip(0.24 / max(act_duty, 0.025), 0.85, 5.5)) if act_duty > 1e-4 else 1.0
    w = (
        1.0
        + duty_boost * act_bin
        + 2.5 * near_edge
        + 2.3 * true_corrupt * (1.0 + 0.8 * near_edge)
    )
    if is_cutoff_silent is not None and np.any(is_cutoff_silent):
        # Penalize false pulse hallucinations inside real traction power cutoffs (e.g. 1:15 / 1:35)!
        w = w + 2.2 * is_cutoff_silent.astype(np.float32)
    return w.astype(np.float32)


def _synthesize_single_sample(
    rng: np.random.Generator,
    lut_bank: ProjectAngleLutBank,
    dur_exact: float,
    sr: int,
    severity: str,
    apply_predenoise_prob: float,
    burst_prob: float = 0.56,
    force_single_mode_for_burst: bool = False,
    force_regime_group: str | None = None,
    real_noise_bank: np.ndarray | None = None,
    view_probs: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.float32, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    N = int(round(dur_exact * sr))
    want_burst = (burst_prob > 0.0) and (force_regime_group != "traction_cutoff") and (rng.random() < burst_prob)
    clean = synthesize_recipe_segment(
        rng,
        lut_bank,
        dur_s=dur_exact,
        sr=sr,
        force_continuous_mode=(force_single_mode_for_burst or want_burst),
        force_regime_group=force_regime_group,
    )
    y_deg, ref_s = degrade_em_recording(rng, clean, sr=sr, severity=severity, real_noise_bank=real_noise_bank)
    act_gt = np.abs(clean["m_traj"]) > 0  # type: ignore[arg-type]
    gate_en: np.ndarray = clean["gate_en"]  # type: ignore[assignment]

    true_corrupt = np.zeros(N, dtype=np.float32)
    if want_burst and int(np.sum(act_gt)) > int(0.70 * N):
        y_deg, true_corrupt = inject_episodic_burst_corruption(
            rng, y_deg, act_gt, sr=sr, n_spans=(1 if force_single_mode_for_burst else None)
        )

    if view_probs is not None:
        view_kind = str(rng.choice(["raw", "stage1", "processed"], p=view_probs))
    elif apply_predenoise_prob > 0.0 and rng.random() < apply_predenoise_prob:
        view_kind = "processed"
    else:
        view_kind = "raw"

    y_deg, ref_new, residual_corrupt = _apply_processing_stage(y_deg, sr, view_kind, true_corrupt, act_gt)
    if ref_new is not None:
        ref_s = ref_new

    q_ab: np.ndarray = clean["q_ab"]         # type: ignore[assignment]
    v_ab: np.ndarray = clean["v_ab_aa"]      # type: ignore[assignment]
    vf1_sin: np.ndarray = clean["v_f1_ab"]   # type: ignore[assignment]
    vf1_cos: np.ndarray = clean["v_f1_cos"]  # type: ignore[assignment]
    is_cutoff_silent = (~gate_en) if (np.any(gate_en) and np.any(~gate_en)) else None
    w = _compute_sample_weights(q_ab, true_corrupt, is_cutoff_silent=is_cutoff_silent)

    return (
        y_deg.astype(np.float32),
        np.float32(ref_s),
        np.zeros(N, dtype=np.float32),
        residual_corrupt,
        q_ab.astype(np.int64) + 1,
        v_ab.astype(np.float32),
        vf1_sin.astype(np.float32),
        vf1_cos.astype(np.float32),
        w,
    )


def _build_source_sampling_table(real_npz: dict[str, np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Build temperature-balanced (count^0.45) index buckets across all real recordings."""
    if "source" not in real_npz:
        n_tot = len(real_npz["q_ab"])
        return [np.arange(n_tot, dtype=np.int64)], np.array([1.0], dtype=np.float64)
    src_arr = real_npz["source"]
    uniq = sorted(set(src_arr.tolist()))
    buckets = [np.flatnonzero(src_arr == s).astype(np.int64) for s in uniq]
    weights = np.array([len(b) ** 0.45 for b in buckets], dtype=np.float64)
    weights /= np.sum(weights)
    return buckets, weights


def _sample_from_real_pack(
    rng: np.random.Generator,
    real_npz: dict[str, np.ndarray],
    src_buckets: list[np.ndarray],
    src_probs: np.ndarray,
    sr: int,
    real_view_probs: tuple[float, float, float] = (0.35, 0.25, 0.40),
    real_aug_lvl: int = 1,
    real_noise_bank: np.ndarray | None = None,
) -> tuple[np.ndarray, np.float32, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw one source-balanced multi-stage sample from verified real EM pairs with progressive noise."""
    b_idx = int(rng.choice(len(src_buckets), p=src_probs))
    bucket = src_buckets[b_idx]
    idx = int(bucket[int(rng.integers(0, len(bucket)))])

    q_ab = real_npz["q_ab"][idx].astype(np.int8).copy()
    v_ab = real_npz["v_ab"][idx].astype(np.float32).copy()
    vf1_s = real_npz["v_f1_sin"][idx].astype(np.float32).copy()
    vf1_c = real_npz["v_f1_cos"][idx].astype(np.float32).copy()
    cat = str(real_npz["category"][idx]) if "category" in real_npz else ""
    N = len(q_ab)

    pol = float(rng.choice([-1.0, 1.0]))
    q_ab = (q_ab * int(pol)).astype(np.int8)
    v_ab = v_ab * pol
    vf1_s = vf1_s * pol
    vf1_c = vf1_c * pol

    is_multistage = "x_raw" in real_npz
    if is_multistage:
        view_kind = str(rng.choice(["raw", "stage1", "processed"], p=real_view_probs))
        u_wav = real_npz[f"x_{view_kind}"][idx].astype(np.float32)
        r_orig = float(real_npz[f"ref_{view_kind}"][idx])
        u_gain = rng.random()
        if u_gain < 0.65:
            g_rec = max(r_orig * float(rng.uniform(0.65, 1.45)), 1e-5)
        elif u_gain < 0.90:
            g_rec = float(rng.uniform(0.08, 0.78))
        else:
            # Low-level raw EM pickup gain simulation (e.g. -48 dBFS recorder) across all recordings
            g_rec = float(rng.uniform(0.004, 0.05))
        x = u_wav * (pol * g_rec)
        ref_s = g_rec
    else:
        view_kind = "raw"
        gain = float(rng.uniform(0.65, 1.45))
        x = real_npz["x"][idx].astype(np.float32) * (pol * gain)
        ref_s = max(float(real_npz["ref_scale"][idx]) * gain, 1e-5)

    allow_burst = cat not in ("traction_cutoff", "silence")
    x_aug, ref_aug, true_corrupt, was_degraded = progressive_augment_real_waveform(
        rng,
        x,
        ref_s,
        q_ab,
        stage_lvl=real_aug_lvl,
        sr=sr,
        real_noise_bank=real_noise_bank,
        allow_burst=allow_burst,
    )

    act_mask = ndimage.uniform_filter1d((np.abs(q_ab) > 0).astype(np.float32), size=480, mode="nearest") > 0.02
    residual_corrupt = true_corrupt.copy()

    # For progressively degraded raw real waveforms, optionally re-process through Stage 1 or Stage 2
    # so the network also learns the post-noise-injection processed waveform distribution!
    if view_kind == "raw" and was_degraded and real_aug_lvl >= 1 and rng.random() < 0.35:
        reproc_stage = "stage1" if rng.random() < 0.45 else "processed"
        x_aug, ref_new, residual_corrupt = _apply_processing_stage(x_aug, sr, reproc_stage, true_corrupt, act_mask)
        if ref_new is not None:
            ref_aug = ref_new
    elif (not is_multistage) and rng.random() < 0.35:
        x_aug, ref_new, residual_corrupt = _apply_processing_stage(x_aug, sr, "processed", true_corrupt, act_mask)
        if ref_new is not None:
            ref_aug = ref_new

    is_cutoff_silent = (~act_mask) if cat == "traction_cutoff" else None
    w = _compute_sample_weights(q_ab, true_corrupt, is_cutoff_silent=is_cutoff_silent)
    return (
        x_aug.astype(np.float32),
        np.float32(ref_aug),
        np.zeros(N, dtype=np.float32),
        residual_corrupt,
        q_ab.astype(np.int64) + 1,
        v_ab.astype(np.float32),
        vf1_s.astype(np.float32),
        vf1_c.astype(np.float32),
        w,
    )


class RecipeIterableDataset(IterableDataset):
    """Infinite multi-worker stream of 4-stage curriculum synthetic recipes + multi-recording real anchors."""

    def __init__(
        self,
        dur_s: float = 0.80,
        sr: int = 48000,
        base_seed: int = 20261231,
        noise_bank_path: pathlib.Path | str | None = None,
        real_data_path: pathlib.Path | str | None = None,
        real_mix_prob: float = 0.25,
        curriculum: bool = True,
        progress_tensor: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        n_samp = ((int(round(dur_s * sr)) + 127) // 128) * 128
        self.dur_exact = n_samp / sr
        self.sr = sr
        self.base_seed = base_seed
        self.noise_bank_path = str(noise_bank_path) if noise_bank_path else None
        self.real_data_path = str(real_data_path) if real_data_path else None
        self.real_mix_prob = float(real_mix_prob)
        self.curriculum = bool(curriculum)
        self.progress_tensor = progress_tensor

    def __iter__(self):
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        rng = np.random.default_rng(self.base_seed + wid * 100003)
        lut_bank = ProjectAngleLutBank()

        noise_bank = None
        if self.noise_bank_path and pathlib.Path(self.noise_bank_path).exists():
            noise_bank = np.load(self.noise_bank_path).astype(np.float32)

        real_npz = None
        src_buckets: list[np.ndarray] = []
        src_probs = np.array([1.0], dtype=np.float64)
        if self.real_data_path and pathlib.Path(self.real_data_path).exists():
            with np.load(self.real_data_path, allow_pickle=False) as d:
                real_npz = {k: d[k] for k in d.files}
            src_buckets, src_probs = _build_source_sampling_table(real_npz)

        while True:
            prog = float(self.progress_tensor[0].item()) if self.progress_tensor is not None else 1.0
            _sid, sev, b_prob, s_views, r_views, r_lvl = _resolve_curriculum(prog, rng, enabled=self.curriculum)

            if real_npz is not None and self.real_mix_prob > 0.0 and rng.random() < self.real_mix_prob:
                yield _sample_from_real_pack(
                    rng,
                    real_npz,
                    src_buckets,
                    src_probs,
                    self.sr,
                    real_view_probs=r_views,
                    real_aug_lvl=r_lvl,
                    real_noise_bank=noise_bank,
                )
            else:
                yield _synthesize_single_sample(
                    rng,
                    lut_bank,
                    self.dur_exact,
                    self.sr,
                    severity=sev,
                    apply_predenoise_prob=0.0,
                    burst_prob=b_prob,
                    real_noise_bank=noise_bank,
                    view_probs=s_views,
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
    force_regime_group: str | None = None,
    real_noise_bank: np.ndarray | None = None,
) -> tuple[torch.Tensor, ...]:
    rng = np.random.default_rng(seed)
    n_samp = ((int(round(dur_s * sr)) + 127) // 128) * 128
    dur_exact = n_samp / sr
    rows = []
    for k in range(batch_size):
        grp = force_regime_group
        if force_regime_group == "cutoff_and_low_m":
            grp = "traction_cutoff" if (k % 2 == 0) else "low_m_sync"
        rows.append(
            _synthesize_single_sample(
                rng,
                lut_bank,
                dur_exact,
                sr,
                severity,
                predenoise_prob,
                burst_prob=burst_prob,
                force_single_mode_for_burst=(burst_prob >= 0.99),
                force_regime_group=grp,
                real_noise_bank=real_noise_bank,
            )
        )
    cols = list(zip(*rows))
    return tuple(torch.from_numpy(np.stack(c, axis=0)) for c in cols)


def load_real_val_batch(
    real_val_path: pathlib.Path,
    stage: str = "processed",
    max_samples: int = 48,
) -> tuple[torch.Tensor, ...] | None:
    """Load source-stratified held-out real EM validation windows for a chosen waveform stage."""
    if not real_val_path.exists():
        return None
    with np.load(str(real_val_path), allow_pickle=False) as d:
        if f"x_{stage}" in d.files:
            ref = d[f"ref_{stage}"].astype(np.float32)
            x = d[f"x_{stage}"].astype(np.float32) * ref[:, None]
        elif "x" in d.files:
            if stage != "raw":
                return None
            x = d["x"].astype(np.float32)
            ref = d["ref_scale"].astype(np.float32)
        else:
            return None
        q_ab = d["q_ab"].astype(np.int8)
        v_ab = d["v_ab"].astype(np.float32)
        vf1_s = d["v_f1_sin"].astype(np.float32)
        vf1_c = d["v_f1_cos"].astype(np.float32)
        src_arr = d["source"] if "source" in d.files else None

    M, N = x.shape
    if M > max_samples:
        if src_arr is not None:
            uniq = sorted(set(src_arr.tolist()))
            per_src = max(1, max_samples // len(uniq))
            picked: list[np.ndarray] = []
            for s in uniq:
                ids = np.flatnonzero(src_arr == s)
                k = min(len(ids), per_src)
                sel = ids[np.linspace(0, len(ids) - 1, k, dtype=np.int64)]
                picked.append(sel)
            idx = np.concatenate(picked)
        else:
            idx = np.linspace(0, M - 1, max_samples, dtype=np.int64)
        x, ref, q_ab, v_ab, vf1_s, vf1_c = x[idx], ref[idx], q_ab[idx], v_ab[idx], vf1_s[idx], vf1_c[idx]
        M = len(idx)

    zeros = np.zeros((M, N), dtype=np.float32)
    ones = np.ones((M, N), dtype=np.float32)
    return (
        torch.from_numpy(x),
        torch.from_numpy(ref),
        torch.from_numpy(zeros),
        torch.from_numpy(zeros),
        torch.from_numpy(q_ab.astype(np.int64) + 1),
        torch.from_numpy(v_ab),
        torch.from_numpy(vf1_s),
        torch.from_numpy(vf1_c),
        torch.from_numpy(ones),
    )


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
        in_gap = vcorr_d > 0.35
        if torch.any(in_gap):
            g_tp = float(((pred_cls == vy_d) & true_act & in_gap).float().sum().item())
            g_fp = float((pred_act & (pred_cls != vy_d) & in_gap).float().sum().item())
            g_fn = float((true_act & (pred_cls != vy_d) & in_gap).float().sum().item())
            gap_f1 = (2.0 * g_tp) / max(2.0 * g_tp + g_fp + g_fn, 1.0) * 100.0
            gap_rmse = float(torch.sqrt(torch.mean(((va - vv_d)[in_gap]) ** 2)).item())
            rec_m["gap_f1"] = round(gap_f1, 2)
            rec_m["gap_rmse"] = round(gap_rmse, 4)

        silent_gt = (torch.abs(vf1_d) < 0.02) & (~true_act)
        if torch.any(silent_gt):
            cut_fp = float(pred_act[silent_gt].float().mean().item() * 100.0)
            rec_m["cutoff_fp_pct"] = round(cut_fp, 2)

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
    noise_bank: pathlib.Path | str | None = None,
    real_data: pathlib.Path | str | None = None,
    real_val: pathlib.Path | str | None = None,
    real_mix_prob: float = 0.25,
    curriculum: bool = True,
    progress_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """Train EMRestoreNet V4.3 with 4-stage curriculum & multi-recording 3-stage waveforms."""
    dev = resolve_device(device, cpu_threads=threads)
    use_amp, amp_dtype = get_amp_dtype(dev)
    dev_type = dev.type if dev.type in ("cuda", "cpu") else "cpu"

    if batch_size is None:
        batch_size = 32 if dev.type == "cuda" else 12
    if num_workers is None:
        num_workers = min(8, max(2, (os.cpu_count() or 4) // 2)) if dev.type == "cuda" else 0

    default_ckpt = REPO_ROOT / "checkpoints" / "em_restore_net.pt"
    ckpt_p = pathlib.Path(out_ckpt) if out_ckpt else default_ckpt
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)

    data_dir = REPO_ROOT / "data"
    nb_p = pathlib.Path(noise_bank) if noise_bank else (data_dir / "real_ambient_noise_48k.npy")
    rd_p = pathlib.Path(real_data) if real_data else (data_dir / "real_train_pairs_48k.npz")
    rv_p = pathlib.Path(real_val) if real_val else (data_dir / "real_val_pairs_48k.npz")
    nb_active = nb_p if nb_p.exists() else None
    rd_active = rd_p if rd_p.exists() else None
    rv_active = rv_p if rv_p.exists() else None
    nb_arr = np.load(str(nb_active)).astype(np.float32) if nb_active is not None else None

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

    val_sets: dict[str, tuple[torch.Tensor, ...]] = {
        "mild": make_fixed_val_batch(9991, lut_bank, batch_size=10, dur_s=dur_s, sr=48000, severity="mild", burst_prob=0.0, real_noise_bank=nb_arr),
        "extreme": make_fixed_val_batch(9992, lut_bank, batch_size=12, dur_s=dur_s, sr=48000, severity="extreme", burst_prob=0.0, real_noise_bank=nb_arr),
        "burst": make_fixed_val_batch(9993, lut_bank, batch_size=14, dur_s=dur_s, sr=48000, severity="mixed", burst_prob=1.0, predenoise_prob=0.5, real_noise_bank=nb_arr),
        "cutoff_lowm": make_fixed_val_batch(9994, lut_bank, batch_size=12, dur_s=dur_s, sr=48000, severity="mixed", burst_prob=0.0, predenoise_prob=0.5, force_regime_group="cutoff_and_low_m", real_noise_bank=nb_arr),
    }
    if rv_active is not None:
        rv_raw = load_real_val_batch(rv_active, stage="raw", max_samples=48)
        rv_proc = load_real_val_batch(rv_active, stage="processed", max_samples=48)
        if rv_raw is not None:
            val_sets["real_raw"] = rv_raw
        if rv_proc is not None:
            val_sets["real_proc"] = rv_proc

    # Shared-memory progress scalar readable across persistent multi-worker DataLoaders (Windows & Linux)
    progress_tensor = torch.zeros(1, dtype=torch.float32).share_memory_()

    ds = RecipeIterableDataset(
        dur_s=dur_s,
        sr=48000,
        noise_bank_path=nb_active,
        real_data_path=rd_active,
        real_mix_prob=real_mix_prob if rd_active is not None else 0.0,
        curriculum=curriculum,
        progress_tensor=progress_tensor,
    )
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

        prog = float(step - 1) / float(max(steps - 1, 1))
        progress_tensor[0] = prog
        stage_lbl = _curriculum_stage_label(prog, curriculum)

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
            "stage": stage_lbl,
            "elapsed_s": round(el, 1),
            "device": str(dev),
            **metrics,
        }
        if do_val:
            val_res = evaluate_val(model, val_sets, dev)
            gap_f1 = val_res["burst"].get("gap_f1", val_res["burst"]["pulse_f1"])
            clm_f1 = val_res["cutoff_lowm"]["pulse_f1"]
            clm_fp = val_res["cutoff_lowm"].get("cutoff_fp_pct", 0.0)
            rr_f1 = val_res["real_raw"]["pulse_f1"] if "real_raw" in val_res else clm_f1
            rp_f1 = val_res["real_proc"]["pulse_f1"] if "real_proc" in val_res else rr_f1
            rr_fp = val_res["real_raw"].get("cutoff_fp_pct", 0.0) if "real_raw" in val_res else 0.0
            rp_fp = val_res["real_proc"].get("cutoff_fp_pct", 0.0) if "real_proc" in val_res else 0.0
            comb_f1 = (
                0.15 * val_res["mild"]["pulse_f1"]
                + 0.23 * val_res["extreme"]["pulse_f1"]
                + 0.18 * gap_f1
                + 0.16 * clm_f1
                + 0.12 * rr_f1
                + 0.16 * rp_f1
                - 0.30 * clm_fp
                - 0.20 * (rr_fp + rp_fp)
            )
            rec["val"] = val_res
            rec["combined_f1"] = round(comb_f1, 2)
            history.append(rec)
            if comb_f1 >= best_score:
                best_score = comb_f1
                torch.save({
                    "version": 4,
                    "step": step,
                    "stage": stage_lbl,
                    "curriculum": curriculum,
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
        "curriculum": curriculum,
        "noise_bank_used": str(nb_active) if nb_active else None,
        "real_data_used": str(rd_active) if rd_active else None,
        "real_val_used": str(rv_active) if rv_active else None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train EMRestoreNet V4.3 (Multi-Stage Curriculum) on NVIDIA GPU or CPU.")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=None, help="Default: 32 on CUDA, 12 on CPU")
    ap.add_argument("--dur-s", type=float, default=0.80)
    ap.add_argument("--base-ch", type=int, default=28, help="28 (~1.23M params) or 44 (~3.0M params for large GPU)")
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--device", type=str, default="auto", help="auto | cuda | cuda:0 | cpu")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader CPU workers (auto on CUDA)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--no-curriculum", action="store_true", help="Disable 4-stage progressive noise curriculum")
    ap.add_argument("--out-ckpt", type=pathlib.Path, default=REPO_ROOT / "checkpoints" / "em_restore_net.pt")
    ap.add_argument("--noise-bank", type=pathlib.Path, default=None, help="Optional 48kHz .npy real ambient noise bank")
    ap.add_argument("--real-data", type=pathlib.Path, default=None, help="Optional verified real .npz train pairs")
    ap.add_argument("--real-val", type=pathlib.Path, default=None, help="Optional disjoint real .npz val pairs")
    ap.add_argument("--real-prob", type=float, default=0.25, help="Mix ratio for real_data pairs (default 0.25)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    def _on_step(rec: dict) -> None:
        if "val" in rec:
            v = rec["val"]
            gap_s = f" | GapF1={v['burst'].get('gap_f1', 0.0):5.1f}%" if "burst" in v else ""
            clm_s = (
                f" | LowM/Cut={v['cutoff_lowm']['pulse_f1']:5.1f}%({v['cutoff_lowm'].get('cutoff_fp_pct', 0.0):3.1f}%)"
                if "cutoff_lowm" in v else ""
            )
            rr_s = (
                f" | RealRaw={v['real_raw']['pulse_f1']:5.1f}%({v['real_raw'].get('cutoff_fp_pct', 0.0):3.1f}%)"
                if "real_raw" in v else ""
            )
            rp_s = (
                f" | RealProc={v['real_proc']['pulse_f1']:5.1f}%({v['real_proc'].get('cutoff_fp_pct', 0.0):3.1f}%)"
                if "real_proc" in v else ""
            )
            print(
                f"Step {rec['step']:4d}/{rec['total_steps']} [{rec['stage']:3s}] ({rec['elapsed_s']:6.1f}s) [{rec['device']}] | "
                f"loss={rec['tot']:.4f} | Mild={v['mild']['pulse_f1']:5.1f}% | "
                f"Ext={v['extreme']['pulse_f1']:5.1f}%{gap_s}{clm_s}{rr_s}{rp_s}",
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
        noise_bank=args.noise_bank,
        real_data=args.real_data,
        real_val=args.real_val,
        real_mix_prob=args.real_prob,
        curriculum=(not args.no_curriculum),
        progress_cb=_on_step,
    )
    print(f"\n[Done] Best V4.3 checkpoint saved to: {res['checkpoint']} (combined F1 = {res['best_combined_f1']:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
