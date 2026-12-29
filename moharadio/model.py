#!/usr/bin/env python3
"""EMRestoreNet V4: Slanted-Ridge Waveform Predictor & Masked Burst-Noise Inpainting Network.

Key V4 Capabilities (backward-compatible with V3 checkpoints via warm-start):
  1. 2D Slanted-Ridge Extractor + Dilated Temporal Ridge Completer (`ridge_inpaint`) that bridges
     broken harmonic & carrier-sideband trajectories across episodic burst noise or dropouts.
  2. Frame-level Corruption / Anomaly Detector (`corrupt_detector`) at 1.5 kHz resolution (0.67 ms),
     combining internal time-frequency ridge discrepancy with optional Stage-1 pre-inpaint hints.
  3. Corruption-Gated U-Net Skip Suppression + Analytic Chebyshev Quadrature Phase Oscillator
     (`head_f1_cos` + `phase_synth0` / `phase_synth1`): when local input frames are polluted by
     burst noise, corrupted high-res skip connections (s0..s3) are suppressed and replaced by
     clean bidirectional BiGRU + Multi-Head Attention modulation embeddings locked to the
     continuous before/after fundamental phase trajectory (sin/cos odd harmonics 1, 3, 5, 7).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FastResTCN(nn.Module):
    """cuDNN / oneDNN friendly dilated 1D residual conv stack."""

    def __init__(self, channels: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm1d(channels),
                nn.SiLU(inplace=True),
            )
            for d in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + blk(x)
        return x


class UpsampleSkipBlock(nn.Module):
    """Checkerboard-free linear upsampling + skip fusion + dilated residual TCN."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.tcn = FastResTCN(out_ch, dilations)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return self.tcn(self.fuse(torch.cat([up, skip], dim=1)))


class SlantedRidgeExtractor2D(nn.Module):
    """2D Time-Frequency module that isolates continuous slanted lines & completes broken trajectories."""

    def __init__(self, n_freq_bins: int = 192, out_ch: int = 48) -> None:
        super().__init__()
        self.n_freq = n_freq_bins
        self.conv2d = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=(3, 5), stride=(2, 1), padding=(1, 2), bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 16, kernel_size=(3, 5), stride=(2, 1), padding=(2, 4), dilation=(2, 2), bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.ridge_gate = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=(3, 5), padding=(1, 2), groups=16, bias=False),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((12, None))
        self.proj = nn.Sequential(
            nn.Conv1d(16 * 12, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(inplace=True),
        )
        # V4 temporal ridge trajectory completer across +-120ms STFT context
        self.ridge_inpaint_tcn = FastResTCN(out_ch, (1, 3, 9))
        self.ridge_inpaint_out = nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.ridge_inpaint_out.weight)
        nn.init.zeros_(self.ridge_inpaint_out.bias)

    def forward(self, mag_nb: torch.Tensor) -> torch.Tensor:
        m = mag_nb[:, :self.n_freq, :].unsqueeze(1)
        bg_freq = F.avg_pool2d(m, kernel_size=(25, 1), stride=1, padding=(12, 0))
        prom = F.relu(m - bg_freq)
        bg_time = torch.mean(m, dim=-1, keepdim=True)
        dyn = F.relu(m - 0.88 * bg_time)

        feat2d = self.conv2d(torch.cat([m, prom * 1.8, dyn * 1.5], dim=1))
        gated = feat2d * (0.15 + 0.85 * self.ridge_gate(feat2d))
        pooled = self.freq_pool(gated)
        B, C, Fp, T = pooled.shape
        r = self.proj(pooled.reshape(B, C * Fp, T))
        return r + self.ridge_inpaint_out(self.ridge_inpaint_tcn(r))


class EMRestoreNet(nn.Module):
    """V4 Slanted-Ridge Dual-Domain + Burst-Masked Skip-Gated Waveform Predictor."""

    def __init__(self, base_ch: int = 28) -> None:
        super().__init__()
        c0 = (base_ch // 4) * 4
        c1 = (int(base_ch * 1.6) // 4) * 4
        c2 = (int(base_ch * 2.5) // 4) * 4
        c3 = (int(base_ch * 3.75) // 4) * 4
        c4 = (int(base_ch * 4.6) // 8) * 8

        self.enc0 = nn.Sequential(
            nn.Conv1d(8, c0, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(c0),
            nn.SiLU(inplace=True),
            FastResTCN(c0, (1, 2)),
        )
        self.enc1 = nn.Sequential(
            nn.Conv1d(c0, c1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(c1),
            nn.SiLU(inplace=True),
            FastResTCN(c1, (1, 3)),
        )
        self.enc2 = nn.Sequential(
            nn.Conv1d(c1, c2, kernel_size=6, stride=4, padding=1, bias=False),
            nn.BatchNorm1d(c2),
            nn.SiLU(inplace=True),
            FastResTCN(c2, (1, 3, 9)),
        )
        self.enc3 = nn.Sequential(
            nn.Conv1d(c2, c3, kernel_size=6, stride=4, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.SiLU(inplace=True),
            FastResTCN(c3, (1, 2, 4, 8, 16)),
        )

        self.spec_wb_proj = nn.Sequential(
            nn.Conv1d(257, 24, kernel_size=1, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(inplace=True),
        )
        self.ridge_2d = SlantedRidgeExtractor2D(n_freq_bins=192, out_ch=48)
        self.fuse_1k5 = nn.Sequential(
            nn.Conv1d(c3 + 24 + 48, c3, kernel_size=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.SiLU(inplace=True),
        )

        # V4 Episodic Corruption / Dropout Mask Detector (1.5 kHz frame rate)
        self.corrupt_detector = nn.Sequential(
            nn.Conv1d(c3 + 24 + 48 + 1, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            FastResTCN(32, (1, 3, 9)),
            nn.Conv1d(32, 1, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.corrupt_detector[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.corrupt_detector[-1].bias, -3.2)

        self.down4 = nn.Sequential(
            nn.Conv1d(c3, c4, kernel_size=6, stride=4, padding=1, bias=False),
            nn.BatchNorm1d(c4),
            nn.SiLU(inplace=True),
        )
        self.bigru = nn.GRU(
            input_size=c4,
            hidden_size=c4 // 4 * 3,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.05,
        )
        gru_dim = (c4 // 4 * 3) * 2
        self.gru_proj = nn.Linear(gru_dim, c4)
        self.attn_norm = nn.LayerNorm(c4)
        self.mha = nn.MultiheadAttention(embed_dim=c4, num_heads=4, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(c4),
            nn.Linear(c4, c4 * 2),
            nn.GELU(),
            nn.Linear(c4 * 2, c4),
        )

        # Bottleneck-to-skip context hallucination projections when local skips are masked
        self.ctx_fill3 = nn.Conv1d(c4, c3, kernel_size=1, bias=True)
        self.ctx_fill2 = nn.Conv1d(c3, c2, kernel_size=1, bias=True)
        nn.init.zeros_(self.ctx_fill3.weight)
        nn.init.zeros_(self.ctx_fill3.bias)
        nn.init.zeros_(self.ctx_fill2.weight)
        nn.init.zeros_(self.ctx_fill2.bias)

        self.up3 = UpsampleSkipBlock(c4, c3, c3, dilations=(1, 2, 4, 8))
        self.head_f1_low = nn.Conv1d(c3, 1, kernel_size=3, padding=1)  # sin(theta_ab)
        self.head_f1_cos = nn.Conv1d(c3, 1, kernel_size=3, padding=1)  # cos(theta_ab)

        self.up2 = UpsampleSkipBlock(c3, c2, c2, dilations=(1, 3, 9))
        self.up1 = UpsampleSkipBlock(c2, c1, c1, dilations=(1, 3))

        # Analytic Chebyshev odd-harmonic oscillator (1, 3, 5, 7) skip synthesizer at 24kHz & 48kHz
        self.phase_synth1 = nn.Sequential(
            nn.Conv1d(8 + c2, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(c1),
            nn.SiLU(inplace=True),
        )
        self.phase_synth0 = nn.Sequential(
            nn.Conv1d(8 + c1, c0, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(c0),
            nn.SiLU(inplace=True),
        )

        self.up0 = UpsampleSkipBlock(c1, c0, c0, dilations=(1, 2))

        self.final_refine = nn.Sequential(
            nn.Conv1d(c0 + 1, c0, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(c0),
            nn.SiLU(inplace=True),
        )
        self.head_logits = nn.Conv1d(c0, 3, kernel_size=3, padding=1)
        self.head_res = nn.Conv1d(c0, 1, kernel_size=3, padding=1)

        self.register_buffer("win_512", torch.hann_window(512), persistent=False)
        self.register_buffer("win_2048", torch.hann_window(2048), persistent=False)

    @staticmethod
    def _build_odd_harmonic_oscillator(s1: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
        """Compute exact odd Chebyshev harmonic basis [sin/cos(1, 3, 5, 7 * theta)] from (sin, cos)."""
        r = torch.sqrt(s1 * s1 + c1 * c1 + 1e-4)
        denom = torch.clamp(r, min=0.25)
        sn = s1 / denom
        cn = c1 / denom
        act_env = torch.clamp(r / 0.35, 0.0, 1.0)

        c2 = cn * cn - sn * sn
        s3 = 3.0 * sn - 4.0 * (sn * sn * sn)
        c3 = 4.0 * (cn * cn * cn) - 3.0 * cn
        s5 = 2.0 * s3 * c2 - sn
        c5 = 2.0 * c3 * c2 - cn
        s7 = 2.0 * s5 * c2 - s3
        c7 = 2.0 * c5 * c2 - c3
        return torch.cat([sn, cn, s3, c3, s5, c5, s7, c7], dim=1) * act_env

    def _blind_wiener_whiten(self, x_loc: torch.Tensor, sr: float = 48000.0) -> torch.Tensor:
        """Zero-phase blind spectral tilt & resonance equalizer (FP32-guarded for cuFFT AMP safety)."""
        orig_dtype = x_loc.dtype
        dev_type = x_loc.device.type if x_loc.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x32 = x_loc.float()
            B, L = x32.shape
            X = torch.fft.rfft(x32, dim=-1)
            F_bins = X.shape[-1]
            freqs = torch.linspace(0.0, sr * 0.5, F_bins, device=x32.device, dtype=torch.float32)

            P = X.real ** 2 + X.imag ** 2
            k_sm = max(5, int(round(420.0 * L / sr))) | 1
            env_obs = torch.sqrt(
                F.avg_pool1d(P.unsqueeze(1), kernel_size=k_sm, stride=1, padding=k_sm // 2).squeeze(1) + 1e-7
            )

            i_lo = max(1, int(400.0 * L / sr))
            i_hi = min(F_bins - 1, max(i_lo + 2, int(1500.0 * L / sr)))
            mid_lvl = torch.mean(env_obs[:, i_lo:i_hi], dim=-1, keepdim=True) + 1e-5

            ideal_env = mid_lvl / torch.sqrt(1.0 + (freqs[None, :] / 850.0) ** 2)
            gain = torch.clamp(ideal_env / (env_obs + 0.14 * mid_lvl + 2e-3), 0.25, 5.0)
            bp = ((freqs / torch.sqrt(freqs ** 2 + 150.0 ** 2)) ** 2) * torch.exp(-0.5 * (freqs / 13500.0) ** 6)
            bp[0] = 0.0
            x_w = torch.fft.irfft(X * (gain * bp[None, :]), n=L, dim=-1)
            x_w = torch.clamp(x_w, -6.0, 6.0)
        return x_w.to(orig_dtype)

    def _extract_input_features(self, x: torch.Tensor, ref_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = x.shape
        x_g = x / torch.clamp(ref_scale.view(B, 1), min=1e-6)

        sq_pool = F.avg_pool1d(x_g.unsqueeze(1) ** 2, kernel_size=960, stride=32, padding=480)
        rms_loc = torch.sqrt(
            F.interpolate(sq_pool, size=L, mode="linear", align_corners=False).squeeze(1) + 1e-8
        )
        x_loc = 4.5 * torch.tanh((x_g / torch.clamp(rms_loc, min=0.08)) / 4.5)
        log_env = torch.clamp(torch.log10(rms_loc + 1e-3), -3.0, 1.5)

        mean_5ms = F.interpolate(
            F.avg_pool1d(x_loc.unsqueeze(1), kernel_size=256, stride=16, padding=128),
            size=L, mode="linear", align_corners=False,
        ).squeeze(1)
        x_hp = x_loc - mean_5ms

        dx1 = torch.zeros_like(x_loc)
        dx3 = torch.zeros_like(x_loc)
        dx8 = torch.zeros_like(x_loc)
        dx1[:, 1:] = 4.5 * torch.tanh((x_loc[:, 1:] - x_loc[:, :-1]) * (2.5 / 4.5))
        dx3[:, 3:] = 4.5 * torch.tanh((x_loc[:, 3:] - x_loc[:, :-3]) * (1.8 / 4.5))
        dx8[:, 8:] = 4.5 * torch.tanh((x_loc[:, 8:] - x_loc[:, :-8]) * (1.2 / 4.5))

        x_whiten = self._blind_wiener_whiten(x_loc)
        dx3_w = torch.zeros_like(x_whiten)
        dx3_w[:, 3:] = 4.5 * torch.tanh((x_whiten[:, 3:] - x_whiten[:, :-3]) * (1.6 / 4.5))

        feats = torch.stack([x_loc, x_hp, dx1, dx3, dx8, log_env, x_whiten, dx3_w], dim=1)
        return feats, x_whiten

    def forward(
        self,
        x: torch.Tensor,
        ref_scale: torch.Tensor,
        corrupt_hint: torch.Tensor | None = None,
        return_aux: bool = False,
        enable_inpaint: bool = True,
    ):
        B, L_orig = x.shape
        rem = L_orig % 128
        if rem != 0:
            x = F.pad(x, (0, 128 - rem), mode="reflect")
            if corrupt_hint is not None:
                corrupt_hint = F.pad(corrupt_hint, (0, 128 - rem), mode="constant", value=0.0)
        L = x.shape[-1]

        feats, x_spec_src = self._extract_input_features(x, ref_scale)

        s0 = self.enc0(feats)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        T3 = s3.shape[-1]

        # Guard cuFFT STFT calls in FP32 so NVIDIA CUDA FP16/BF16 AMP never fails on non-power-of-2 frames
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x_st = x_spec_src.float()
            stft_wb = torch.stft(
                x_st, n_fft=512, hop_length=32, win_length=512,
                window=self.win_512.float(), center=True, return_complex=True,
            )
            mag_wb_32 = torch.log1p(torch.abs(stft_wb))[..., :T3]
            if mag_wb_32.shape[-1] < T3:
                mag_wb_32 = F.pad(mag_wb_32, (0, T3 - mag_wb_32.shape[-1]))

            stft_nb = torch.stft(
                x_st, n_fft=2048, hop_length=128, win_length=2048,
                window=self.win_2048.float(), center=True, return_complex=True,
            )
            mag_nb_32 = torch.log1p(torch.abs(stft_nb[:, :192, :]))

        f_wb = self.spec_wb_proj(mag_wb_32.to(s3.dtype))
        f_ridge = F.interpolate(self.ridge_2d(mag_nb_32.to(s3.dtype)), size=T3, mode="linear", align_corners=False)

        raw_cat3 = torch.cat([s3, f_wb, f_ridge], dim=1)
        s3_f = self.fuse_1k5(raw_cat3)

        # V4 Corruption / Dropout Detection & Context Skip Gating
        if corrupt_hint is not None:
            hint_t3 = F.adaptive_max_pool1d(corrupt_hint.unsqueeze(1).to(s3.dtype), T3)
        else:
            hint_t3 = torch.zeros((B, 1, T3), dtype=s3.dtype, device=s3.device)

        corr_logits_t3 = self.corrupt_detector(torch.cat([raw_cat3, hint_t3], dim=1))
        m_prob_t3 = torch.sigmoid(corr_logits_t3.float()).to(s3.dtype)
        if corrupt_hint is not None:
            m_eff_t3 = torch.maximum(m_prob_t3, 0.78 * hint_t3)
        else:
            m_eff_t3 = m_prob_t3

        # High confidence dead-zone < 0.55 ensures clean high-freq (2.7kHz) & narrow-duty frames suffer ZERO skip attenuation!
        if enable_inpaint:
            g_t3 = torch.clamp((m_eff_t3 - 0.55) / 0.45, 0.0, 1.0)
        else:
            g_t3 = torch.zeros_like(m_eff_t3)

        # Attenuate corrupted frames entering down4 so BiGRU + Multi-Head Attention interpolate from clean anchors
        s4 = self.down4(s3_f * (1.0 - 0.82 * g_t3))
        seq = s4.transpose(1, 2)
        g_out, _ = self.bigru(seq)
        seq = seq + self.gru_proj(g_out)
        seq_n = self.attn_norm(seq)
        attn_out, _ = self.mha(seq_n, seq_n, seq_n, need_weights=False)
        seq = seq + attn_out
        seq = seq + self.ffn(seq)
        b4 = seq.transpose(1, 2)

        b4_up3 = F.interpolate(self.ctx_fill3(b4), size=T3, mode="linear", align_corners=False)
        s3_skip = s3_f * (1.0 - 0.86 * g_t3) + b4_up3 * g_t3
        d3 = self.up3(b4, s3_skip)

        f1_sin_low = torch.tanh(self.head_f1_low(d3))
        f1_cos_low = torch.tanh(self.head_f1_cos(d3))
        v_f1_hat = F.interpolate(f1_sin_low, size=L, mode="linear", align_corners=False)[:, 0, :]
        v_f1_cos = F.interpolate(f1_cos_low, size=L, mode="linear", align_corners=False)[:, 0, :]

        g_t2 = F.interpolate(g_t3, size=s2.shape[-1], mode="linear", align_corners=False)
        d3_up2 = F.interpolate(self.ctx_fill2(d3), size=s2.shape[-1], mode="linear", align_corners=False)
        s2_skip = s2 * (1.0 - 0.88 * g_t2) + d3_up2 * g_t2
        d2 = self.up2(d3, s2_skip)

        # High-resolution phase-locked odd harmonic replacement where local s1 / s0 skips are burst-corrupted
        g_t1 = F.interpolate(g_t3, size=s1.shape[-1], mode="linear", align_corners=False)
        s_t1 = F.interpolate(f1_sin_low, size=s1.shape[-1], mode="linear", align_corners=False)
        c_t1 = F.interpolate(f1_cos_low, size=s1.shape[-1], mode="linear", align_corners=False)
        osc1 = self._build_odd_harmonic_oscillator(s_t1, c_t1)
        d2_up1 = F.interpolate(d2, size=s1.shape[-1], mode="linear", align_corners=False)
        fill1 = self.phase_synth1(torch.cat([osc1, d2_up1], dim=1))
        s1_skip = s1 * (1.0 - 0.90 * g_t1) + fill1 * g_t1
        d1 = self.up1(d2, s1_skip)

        g_t0 = F.interpolate(g_t3, size=L, mode="linear", align_corners=False)
        osc0 = self._build_odd_harmonic_oscillator(v_f1_hat.unsqueeze(1), v_f1_cos.unsqueeze(1))
        d1_up0 = F.interpolate(d1, size=L, mode="linear", align_corners=False)
        fill0 = self.phase_synth0(torch.cat([osc0, d1_up0], dim=1))
        s0_skip = s0 * (1.0 - 0.92 * g_t0) + fill0 * g_t0
        d0 = self.up0(d1, s0_skip)

        d0 = self.final_refine(torch.cat([d0, v_f1_hat.unsqueeze(1)], dim=1))

        logits_3 = self.head_logits(d0)
        probs = F.softmax(logits_3.float(), dim=1).to(d0.dtype)
        q_exp = probs[:, 2, :] - probs[:, 0, :]
        v_analog = q_exp + 0.36 * torch.tanh(self.head_res(d0)[:, 0, :])

        corr_logits_full = F.interpolate(corr_logits_t3, size=L, mode="linear", align_corners=False)[:, 0, :]

        if rem != 0:
            logits_3 = logits_3[..., :L_orig]
            v_analog = v_analog[..., :L_orig]
            v_f1_hat = v_f1_hat[..., :L_orig]
            v_f1_cos = v_f1_cos[..., :L_orig]
            corr_logits_full = corr_logits_full[..., :L_orig]

        if return_aux:
            return logits_3, v_analog, v_f1_hat, v_f1_cos, corr_logits_full
        return logits_3, v_analog, v_f1_hat
