#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch>=2.2",
#   "onnx>=1.16",
#   "onnxscript>=0.1",
#   "numpy>=1.24",
# ]
# [[tool.uv.index]]
# url = "https://download.pytorch.org/whl/cpu"
# explicit = false
# ///
"""
VoiceCover — Standalone RVC v2 (.pth / .zip + .index -> .onnx + .vcindex) Converter

Exports any standard RVC v2 (f0=1, 32k/40k/48k, 768-dim ContentVec) PyTorch checkpoint
into a VoiceCover-ready `.onnx` synthesizer + `.meta.json` (+ optional `.vcindex`
pure-Rust IVF-Flat k-NN index) without cloning any external RVC repository.

Usage:
    uv run scripts/convert_rvc_to_onnx.py model.pth
    uv run scripts/convert_rvc_to_onnx.py model.pth --index added_IVF.index
    uv run scripts/convert_rvc_to_onnx.py bundle.zip --out-dir ~/.local/share/voicecover/models/custom --name my_girl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

LRELU_SLOPE = 0.1
VCINDEX_MAGIC = b"VCIDX001"


# ---------------------------------------------------------------------------
# Pure-PyTorch ONNX-exportable RVC v2 SynthesizerTrnMs768NSFsid Architecture
# ---------------------------------------------------------------------------


def sequence_mask(length: torch.Tensor, max_length: Optional[int] = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def fused_add_tanh_sigmoid_multiply(
    input_a: torch.Tensor, input_b: torch.Tensor, n_channels: int
) -> torch.Tensor:
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels, :])
    s_act = torch.sigmoid(in_act[:, n_channels:, :])
    return t_act * s_act


class LayerNorm1d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        n_heads: int,
        p_dropout: float = 0.0,
        window_size: int = 10,
        heads_share: bool = True,
    ):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.window_size = window_size
        self.heads_share = heads_share
        self.k_channels = channels // n_heads

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            n_heads_rel = 1 if heads_share else n_heads
            rel_stddev = self.k_channels**-0.5
            self.emb_rel_k = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev
            )
            self.emb_rel_v = nn.Parameter(
                torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev
            )

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)
        x = self.attention(q, k, v, mask=attn_mask)
        return self.conv_o(x)

    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, d, t_s = key.size()
        t_t = query.size(2)
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2, -1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = torch.matmul(
                query / math.sqrt(self.k_channels), key_rel.unsqueeze(0).transpose(-2, -1)
            )
            scores_local = self._relative_position_to_absolute_position(rel_logits)
            scores = scores + scores_local
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.drop(p_attn)
        output = torch.matmul(p_attn, value)
        if self.window_size is not None:
            rel_weights = self._absolute_position_to_relative_position(p_attn)
            value_rel = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + torch.matmul(rel_weights, value_rel.unsqueeze(0))
        output = output.transpose(2, 3).contiguous().view(b, d, t_t)
        return output

    def _get_relative_embeddings(
        self, relative_embeddings: torch.Tensor, length: torch.Tensor | int
    ) -> torch.Tensor:
        # Dynamic-length ONNX-safe relative position slice/pad
        ws = self.window_size
        pad_length = torch.clamp(length - (ws + 1), min=0) if isinstance(length, torch.Tensor) else max(length - (ws + 1), 0)
        slice_start = torch.clamp((ws + 1) - length, min=0) if isinstance(length, torch.Tensor) else max((ws + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        # Always pad symmetrically enough for dynamic length, then slice cleanly
        if isinstance(pad_length, torch.Tensor):
            # In ONNX tracing with dynamic T, use fixed functional pad via F.pad with scalar tensor
            padded = F.pad(relative_embeddings, [0, 0, int(pad_length.item()), int(pad_length.item()), 0, 0])
            return padded[:, int(slice_start.item()) : int(slice_end.item())]
        if pad_length > 0:
            padded = F.pad(relative_embeddings, [0, 0, pad_length, pad_length, 0, 0])
        else:
            padded = relative_embeddings
        return padded[:, slice_start:slice_end]

    @staticmethod
    def _relative_position_to_absolute_position(x: torch.Tensor) -> torch.Tensor:
        batch, heads, length, _ = x.size()
        x = F.pad(x, [0, 1, 0, 0, 0, 0, 0, 0])
        x_flat = x.view(batch, heads, length * 2 * length)
        x_flat = F.pad(x_flat, [0, length - 1, 0, 0, 0, 0])
        x_final = x_flat.view(batch, heads, length + 1, 2 * length - 1)[:, :, :length, length - 1 :]
        return x_final

    @staticmethod
    def _absolute_position_to_relative_position(x: torch.Tensor) -> torch.Tensor:
        batch, heads, length, _ = x.size()
        x = F.pad(x, [0, length - 1, 0, 0, 0, 0, 0, 0])
        x_flat = x.view(batch, heads, length * length + length * (length - 1))
        x_flat = F.pad(x_flat, [length, 0, 0, 0, 0, 0])
        x_final = x_flat.view(batch, heads, length, 2 * length)[:, :, :, 1:]
        return x_final


class OnnxSafeMultiHeadAttention(MultiHeadAttention):
    """Relative-position attention using gather indices so ONNX graphs work for ANY dynamic T."""

    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, d, t_s = key.size()
        t_t = query.size(2)
        query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scale = 1.0 / math.sqrt(self.k_channels)
        q_scaled = query * scale
        scores = torch.matmul(q_scaled, key.transpose(-2, -1))

        if self.window_size is not None:
            # Build clamped relative distance matrix [t_t, t_s] in [0, 2*ws] — 100% dynamic-T ONNX safe!
            ws = self.window_size
            pos_q = torch.arange(t_t, device=query.device, dtype=torch.long).unsqueeze(1)
            pos_k = torch.arange(t_s, device=query.device, dtype=torch.long).unsqueeze(0)
            rel_idx = torch.clamp(pos_k - pos_q + ws, 0, 2 * ws)  # [t_t, t_s]

            # rel_logits_all: [b, heads, t_t, 2*ws+1]
            rel_logits_all = torch.matmul(q_scaled, self.emb_rel_k.unsqueeze(0).transpose(-2, -1))
            idx_expand = rel_idx.unsqueeze(0).unsqueeze(0).expand(b, self.n_heads, t_t, t_s)
            scores_local = torch.gather(rel_logits_all, dim=-1, index=idx_expand)
            scores = scores + scores_local

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)

        p_attn = F.softmax(scores, dim=-1)
        output = torch.matmul(p_attn, value)

        if self.window_size is not None:
            # Accumulate attention weights into relative bins [0..2*ws] via one-hot matmul (100% dynamic-T ONNX safe!)
            ws = self.window_size
            pos_q = torch.arange(t_t, device=query.device, dtype=torch.long).unsqueeze(1)
            pos_k = torch.arange(t_s, device=query.device, dtype=torch.long).unsqueeze(0)
            rel_idx = torch.clamp(pos_k - pos_q + ws, 0, 2 * ws)  # [t_t, t_s]
            bins = torch.arange(2 * ws + 1, device=query.device, dtype=torch.long)
            # one_hot: [t_t, t_s, 2*ws+1]
            one_hot = (rel_idx.unsqueeze(-1) == bins).to(p_attn.dtype)
            # rel_weights: [b, heads, t_t, 2*ws+1]
            rel_weights = torch.einsum("bhij,ijk->bhik", p_attn, one_hot)
            output = output + torch.matmul(rel_weights, self.emb_rel_v.unsqueeze(0))

        return output.transpose(2, 3).contiguous().view(b, d, t_t)


class FFN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        filter_channels: int,
        kernel_size: int,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
        self.drop = nn.Dropout(p_dropout)

    def _same_pad(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size == 1:
            return x
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size // 2
        return F.pad(x, [pad_l, pad_r, 0, 0, 0, 0])

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv_1(self._same_pad(x * x_mask))
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(self._same_pad(x * x_mask))
        return x * x_mask


class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 1,
        p_dropout: float = 0.0,
        window_size: int = 10,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_layers.append(
                OnnxSafeMultiHeadAttention(
                    hidden_channels, hidden_channels, n_heads, p_dropout, window_size=window_size
                )
            )
            self.norm_layers_1.append(LayerNorm1d(hidden_channels))
            self.ffn_layers.append(
                FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout)
            )
            self.norm_layers_2.append(LayerNorm1d(hidden_channels))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for attn, norm1, ffn, norm2 in zip(
            self.attn_layers, self.norm_layers_1, self.ffn_layers, self.norm_layers_2
        ):
            y = attn(x, x, attn_mask)
            y = self.drop(y)
            x = norm1(x + y)
            y = ffn(x, x_mask)
            y = self.drop(y)
            x = norm2(x + y)
        return x * x_mask


class TextEncoder(nn.Module):
    def __init__(
        self,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        vec_channels: int = 768,
        f0: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(vec_channels, hidden_channels)
        self.lrelu = nn.LeakyReLU(0.1, True)
        self.emb_pitch = nn.Embedding(256, hidden_channels) if f0 else None
        self.encoder = Encoder(
            hidden_channels, filter_channels, n_heads, n_layers, kernel_size, float(p_dropout)
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self, phone: torch.Tensor, pitch: Optional[torch.Tensor], lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.emb_pitch is not None and pitch is not None:
            x = self.emb_phone(phone) + self.emb_pitch(pitch)
        else:
            x = self.emb_phone(phone)
        x = x * math.sqrt(self.hidden_channels)
        x = self.lrelu(x)
        x = x.transpose(1, -1)  # [b, h, t]
        t_len = x.size(2)
        ar = torch.arange(t_len, dtype=lengths.dtype, device=lengths.device)
        x_mask = (ar.unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


class WN(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)

        if gin_channels != 0:
            self.cond_layer = weight_norm(
                nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight"
            )

        for i in range(n_layers):
            dilation = dilation_rate**i
            padding = int((kernel_size * dilation - dilation) / 2)
            self.in_layers.append(
                weight_norm(
                    nn.Conv1d(
                        hidden_channels,
                        2 * hidden_channels,
                        kernel_size,
                        dilation=dilation,
                        padding=padding,
                    ),
                    name="weight",
                )
            )
            res_skip_ch = hidden_channels if i == n_layers - 1 else 2 * hidden_channels
            self.res_skip_layers.append(
                weight_norm(nn.Conv1d(hidden_channels, res_skip_ch, 1), name="weight")
            )

    def forward(
        self, x: torch.Tensor, x_mask: torch.Tensor, g: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        output = torch.zeros_like(x)
        if g is not None:
            g = self.cond_layer(g)

        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g is not None:
                cond_offset = i * 2 * self.hidden_channels
                g_l = g[:, cond_offset : cond_offset + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = fused_add_tanh_sigmoid_multiply(x_in, g_l, self.hidden_channels)
            acts = self.drop(acts)
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res_acts = res_skip_acts[:, : self.hidden_channels, :]
                x = (x + res_acts) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels :, :]
            else:
                output = output + res_skip_acts
        return output * x_mask

    def remove_weight_norm(self) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for l in self.in_layers:
            remove_weight_norm(l)
        for l in self.res_skip_layers:
            remove_weight_norm(l)


class ResidualCouplingLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        p_dropout: float = 0.0,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(
            hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels
        )
        self.post = nn.Conv1d(hidden_channels, self.half_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], 1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        m = self.post(h) * x_mask
        if reverse:
            x1 = (x1 - m) * x_mask
        else:
            x1 = (m + x1) * x_mask
        return torch.cat([x0, x1], 1)

    def remove_weight_norm(self) -> None:
        self.enc.remove_weight_norm()


class Flip(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        return torch.flip(x, [1])


class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(
                    channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels
                )
            )
            self.flows.append(Flip())

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        g: Optional[torch.Tensor] = None,
        reverse: bool = False,
    ) -> torch.Tensor:
        flows = list(reversed(self.flows)) if reverse else list(self.flows)
        for flow in flows:
            x = flow(x, x_mask, g=g, reverse=reverse)
        return x

    def remove_weight_norm(self) -> None:
        for i in range(0, len(self.flows), 2):
            self.flows[i].remove_weight_norm()


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d)
                    )
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1)
                    )
                )
                for _ in dilation
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3)):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d)
                    )
                )
                for d in dilation
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for l in self.convs:
            remove_weight_norm(l)


class SineGenOnnx(nn.Module):
    """ONNX-safe harmonic sine source generator matching RVC v2 NSF-HiFiGAN."""

    def __init__(
        self,
        samp_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = float(samp_rate)
        self.voiced_threshold = voiced_threshold

    def forward(self, f0: torch.Tensor, upp: int) -> torch.Tensor:
        # f0: [B, T, 1] -> compute exact sample-rate phase using a 400x smaller frame-rate
        # cumsum + fused intra-frame ramp (zero align_corners detuning, zero 20k-element GPU scan!).
        harmonics = torch.arange(1, self.dim + 1, device=f0.device, dtype=f0.dtype).view(1, 1, -1)
        fn = f0 * harmonics  # [B, T, dim]
        step = (fn / self.sampling_rate) % 1.0  # cycles per sample [B, T, dim]

        # Cumulative phase at the START of each frame t (exact sum of prior frames)
        frame_inc = step * float(upp)
        cum_end = torch.cumsum(frame_inc, dim=1)
        base_phase = cum_end - frame_inc  # [B, T, dim]

        # Exact per-sample phase inside each frame: base_phase[t] + step[t] * (k + 1)
        ramp = torch.arange(1, upp + 1, device=f0.device, dtype=f0.dtype).view(1, 1, upp, 1)
        phase = base_phase.unsqueeze(2) + step.unsqueeze(2) * ramp  # [B, T, upp, dim]
        phase = phase.reshape(f0.shape[0], -1, self.dim)  # [B, T*upp, dim]
        sine_waves = torch.sin(phase * (2.0 * math.pi)) * self.sine_amp

        uv = (f0 > self.voiced_threshold).to(f0.dtype)  # [B, T, 1]
        uv_up = uv.unsqueeze(2).expand(-1, -1, upp, -1).reshape(f0.shape[0], -1, 1)

        # Match official RVC NSF-HiFiGAN excitation: gentle breath noise on unvoiced consonants
        # (s/sh/f/t/k/p) and subtle harmonic jitter on voiced frames so speech stays crisp & natural.
        noise_amp = uv_up * self.noise_std + (1.0 - uv_up) * (self.sine_amp / 3.0)
        noise = noise_amp * torch.randn_like(sine_waves)
        return sine_waves * uv_up + noise


class SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshod: float = 0.0,
    ):
        super().__init__()
        self.l_sin_gen = SineGenOnnx(
            sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshod
        )
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, f0: torch.Tensor, upp: int) -> torch.Tensor:
        sine_wavs = self.l_sin_gen(f0, upp)
        return self.l_tanh(self.l_linear(sine_wavs))


class GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int,
        sr: int,
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upp = math.prod(upsample_rates)
        self.m_source = SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0)

        self.noise_convs = nn.ModuleList()
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock_cls = ResBlock1 if resblock == "1" else ResBlock2

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        c_cur,
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )
            if i + 1 < len(upsample_rates):
                stride_f0 = math.prod(upsample_rates[i + 1 :])
                self.noise_convs.append(
                    nn.Conv1d(
                        1,
                        c_cur,
                        kernel_size=stride_f0 * 2,
                        stride=stride_f0,
                        padding=(stride_f0 + 1) // 2,
                    )
                )
            else:
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))

            for k_r, d_r in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(resblock_cls(c_cur, k_r, tuple(d_r)))

        ch = upsample_initial_channel // (2 ** len(upsample_rates))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1) if gin_channels != 0 else None

    def forward(
        self, x: torch.Tensor, f0: torch.Tensor, g: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        har_source = self.m_source(f0.unsqueeze(-1), self.upp).transpose(1, 2)  # [B, 1, T*upp]
        x = self.conv_pre(x)
        if g is not None and self.cond is not None:
            x = x + self.cond(g)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            # Guard 1-sample rounding mismatch on odd stride_f0 configs
            if x_source.size(2) != x.size(2):
                x_source = x_source[:, :, : x.size(2)]
            x = x + x_source
            xs: Optional[torch.Tensor] = None
            for j in range(self.num_kernels):
                r = self.resblocks[i * self.num_kernels + j](x)
                xs = r if xs is None else xs + r
            assert xs is not None
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()


class SynthesizerTrnMs768NSFsidOnnx(nn.Module):
    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int,
        vec_channels: int = 768,
    ):
        super().__init__()
        self.enc_p = TextEncoder(
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            vec_channels=vec_channels,
            f0=True,
        )
        self.dec = GeneratorNSF(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=sr,
        )
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels
        )
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def remove_weight_norm(self) -> None:
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        ds: torch.Tensor,
        rnd: torch.Tensor,
    ) -> torch.Tensor:
        g = self.emb_g(ds).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        o = self.dec(z * x_mask, pitchf, g=g)
        return o


# ---------------------------------------------------------------------------
# Pure-Python FAISS IVF-Flat `.index` Parser -> Compact `.vcindex` Builder
# (Zero `faiss-cpu` native dependency needed!)
# ---------------------------------------------------------------------------


def extract_vectors_from_faiss_index(index_path: Path, max_vecs: int = 32_768) -> Optional[np.ndarray]:
    """
    Reads float32 768-dim vectors directly from an RVC FAISS `IndexIVFFlat` or `IndexFlat`
    binary file without requiring `faiss-cpu`. Falls back gracefully if format differs.
    """
    try:
        import faiss  # type: ignore

        idx = faiss.read_index(str(index_path))
        ntotal = int(idx.ntotal)
        if ntotal == 0:
            return None
        vecs = idx.reconstruct_n(0, ntotal)
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.shape[0] > max_vecs:
            step = vecs.shape[0] / max_vecs
            indices = (np.arange(max_vecs) * step).astype(np.int64)
            vecs = vecs[indices]
        return vecs
    except ImportError:
        pass
    except Exception as e:
        print(f"Warning: faiss read_index failed ({e}), trying pure-Python parser...")

    # Pure-Python binary parser for standard RVC FAISS `IxIw` (IndexIVFFlat with ArrayInvertedLists)
    raw = index_path.read_bytes()
    dim = 768
    # Search for ArrayInvertedLists header `ilar` (0x72616c69) followed by nlist + code_size (3072 = 768*4)
    marker = b"ilar"
    pos = raw.find(marker)
    if pos == -1:
        # Try IndexFlat (`IxF2` / `IxFI`): 4cc + d(i32) + ntotal(i64) + dummy(8+8) + is_trained(1) + metric(4) + vec_len(i64)
        for flat_magic in (b"IxF2", b"IxFI"):
            fpos = raw.find(flat_magic)
            if fpos != -1 and fpos + 45 <= len(raw):
                d = struct.unpack_from("<i", raw, fpos + 4)[0]
                ntotal = struct.unpack_from("<q", raw, fpos + 8)[0]
                if d == dim and 0 < ntotal < 2_000_000:
                    vec_off = fpos + 4 + 4 + 8 + 8 + 8 + 1 + 4 + 8
                    need = ntotal * dim * 4
                    if vec_off + need <= len(raw):
                        vecs = np.frombuffer(raw, dtype="<f4", count=ntotal * dim, offset=vec_off)
                        vecs = vecs.reshape(ntotal, dim).copy()
                        if vecs.shape[0] > max_vecs:
                            step = vecs.shape[0] / max_vecs
                            vecs = vecs[(np.arange(max_vecs) * step).astype(np.int64)]
                        return vecs
        return None

    cursor = pos + 4
    nlist, code_size = struct.unpack_from("<QQ", raw, cursor)
    cursor += 16
    if code_size != dim * 4 or nlist == 0 or nlist > 1_000_000:
        return None

    # FAISS list_type: `full` (each list has its own size) or `eqsz`
    list_type = raw[cursor : cursor + 4]
    cursor += 4
    if list_type == b"full":
        vec_len = struct.unpack_from("<Q", raw, cursor)[0]
        cursor += 8
        sizes = np.frombuffer(raw, dtype="<u8", count=vec_len, offset=cursor)
        cursor += int(vec_len) * 8
    elif list_type == b"eqsz":
        sz = struct.unpack_from("<Q", raw, cursor)[0]
        cursor += 8
        sizes = np.full(nlist, sz, dtype=np.uint64)
    else:
        return None

    total_vecs = int(sizes.sum())
    if total_vecs <= 0:
        return None

    # Uniformly subsample while streaming so huge 150MB+ VCTK indices stay fast and compact
    keep_prob = min(1.0, max_vecs / float(total_vecs))
    rng = np.random.default_rng(42)
    chunks = []
    for sz in sizes:
        n_items = int(sz)
        codes_bytes = n_items * code_size
        ids_bytes = n_items * 8
        if cursor + codes_bytes + ids_bytes > len(raw):
            break
        if n_items > 0:
            arr = np.frombuffer(raw, dtype="<f4", count=n_items * dim, offset=cursor).reshape(
                n_items, dim
            )
            if keep_prob < 0.999:
                mask = rng.random(n_items) < keep_prob
                if mask.any():
                    chunks.append(arr[mask].copy())
            else:
                chunks.append(arr.copy())
        cursor += codes_bytes + ids_bytes

    if not chunks:
        return None
    vecs = np.concatenate(chunks, axis=0)
    if vecs.shape[0] > max_vecs:
        vecs = vecs[:max_vecs]
    return vecs


def build_vcindex(vecs: np.ndarray, dst_path: Path, n_clusters: int = 64) -> None:
    """
    Clusters `vecs` [N, 768] into `n_clusters` coarse IVF-Flat centroids via lightweight
    Lloyd k-means (pure NumPy) and writes compact FP16 `VCIDX001` binary for pure-Rust k-NN.
    """
    n, dim = vecs.shape
    k = min(n_clusters, max(1, n // 32))
    rng = np.random.default_rng(1337)
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = vecs[init_idx].astype(np.float32).copy()

    # 8 fast iterations of batched k-means
    labels = np.zeros(n, dtype=np.int32)
    c_norm = np.sum(centroids * centroids, axis=1)
    for _ in range(8):
        # Assign in chunks of 4096 to keep peak RAM tiny
        for s in range(0, n, 4096):
            blk = vecs[s : s + 4096]
            dists = c_norm[None, :] - 2.0 * (blk @ centroids.T)
            labels[s : s + 4096] = np.argmin(dists, axis=1)
        for ci in range(k):
            members = vecs[labels == ci]
            if len(members) > 0:
                centroids[ci] = members.mean(axis=0)
        c_norm = np.sum(centroids * centroids, axis=1)

    with open(dst_path, "wb") as f:
        f.write(VCINDEX_MAGIC)
        f.write(struct.pack("<III", dim, k, n))
        f.write(centroids.astype("<f4").tobytes())
        for ci in range(k):
            members = vecs[labels == ci].astype("<f2")
            f.write(struct.pack("<I", members.shape[0]))
            f.write(members.tobytes())

    size_mb = dst_path.stat().st_size / (1024 * 1024)
    print(f"    Wrote compact pure-Rust index: {dst_path.name} ({n} vecs, {k} clusters, {size_mb:.1f} MB)")


# ---------------------------------------------------------------------------
# Conversion Entrypoint
# ---------------------------------------------------------------------------


def default_custom_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VoiceCover"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "voicecover"
    out = base / "models" / "custom"
    out.mkdir(parents=True, exist_ok=True)
    return out


def parse_sr(sr_val) -> int:
    if isinstance(sr_val, int):
        return sr_val
    s = str(sr_val).strip().lower()
    if s.startswith("48"):
        return 48_000
    if s.startswith("40"):
        return 40_000
    if s.startswith("32"):
        return 32_000
    try:
        return int(s)
    except ValueError:
        return 40_000


def convert_pth_to_onnx(
    pth_path: Path,
    out_onnx: Path,
    index_path: Optional[Path] = None,
) -> None:
    warnings.filterwarnings("ignore")
    print(f"==> Loading RVC checkpoint: {pth_path.name}")
    cpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    if "config" not in cpt or "weight" not in cpt:
        raise ValueError("Not a valid RVC .pth checkpoint (missing 'config'/'weight').")

    version = str(cpt.get("version", "v2"))
    f0 = int(cpt.get("f0", 1))
    sr = parse_sr(cpt.get("sr", cpt["config"][-1]))
    weight = cpt["weight"]

    vec_channels = 768
    if "enc_p.emb_phone.weight" in weight:
        vec_channels = int(weight["enc_p.emb_phone.weight"].shape[1])

    if f0 != 1:
        raise ValueError(f"Unsupported RVC model without F0 guidance (f0={f0}). VoiceCover requires f0=1.")
    if vec_channels != 768:
        raise ValueError(
            f"Unsupported RVC v1 256-dim checkpoint (vec_channels={vec_channels}). VoiceCover requires RVC v2 (768-dim)."
        )

    cfg = list(cpt["config"])
    if "emb_g.weight" in weight and len(cfg) >= 18:
        cfg[-3] = int(weight["emb_g.weight"].shape[0])
    cfg[-1] = sr

    print(f"    Detected RVC {version} | f0={f0} | sample_rate={sr} Hz | speakers={cfg[-3]}")

    net_g = SynthesizerTrnMs768NSFsidOnnx(*cfg, vec_channels=vec_channels)
    missing, unexpected = net_g.load_state_dict(weight, strict=False)
    # Ignore encoder posterior keys (`enc_q.*`) if checkpoint kept training-only layers
    real_missing = [k for k in missing if not k.startswith("enc_q.")]
    real_unexpected = [k for k in unexpected if not k.startswith("enc_q.")]
    if real_missing:
        print(f"    Warning: missing keys ({len(real_missing)}): {real_missing[:5]}")
    if real_unexpected:
        print(f"    Note: ignored extra keys ({len(real_unexpected)}): {real_unexpected[:5]}")

    net_g.eval()
    net_g.remove_weight_norm()

    # Export with dynamic time axis using opset 17 (legacy TorchScript exporter for broad ORT compatibility)
    t_dummy = 100
    dummy_phone = torch.randn(1, t_dummy, vec_channels, dtype=torch.float32)
    dummy_len = torch.tensor([t_dummy], dtype=torch.int64)
    dummy_pitch = torch.randint(1, 200, (1, t_dummy), dtype=torch.int64)
    dummy_pitchf = torch.full((1, t_dummy), 220.0, dtype=torch.float32)
    dummy_ds = torch.tensor([0], dtype=torch.int64)
    dummy_rnd = torch.randn(1, 192, t_dummy, dtype=torch.float32) * 0.66666

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = out_onnx.with_suffix(".onnx.tmp")

    print(f"==> Exporting ONNX graph -> {out_onnx.name}")
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"],
        output_names=["audio"],
        dynamic_axes={
            "phone": {1: "phone_length"},
            "pitch": {1: "pitch_length"},
            "pitchf": {1: "pitchf_length"},
            "rnd": {2: "rnd_length"},
            "audio": {2: "audio_length"},
        },
    )
    # PyTorch >=2.6 defaults to dynamo exporter which can break dynamic custom shapes; force legacy TorchScript if available
    try:
        torch.onnx.export(
            net_g,
            (dummy_phone, dummy_len, dummy_pitch, dummy_pitchf, dummy_ds, dummy_rnd),
            str(tmp_onnx),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            net_g,
            (dummy_phone, dummy_len, dummy_pitch, dummy_pitchf, dummy_ds, dummy_rnd),
            str(tmp_onnx),
            **export_kwargs,
        )

    import onnx

    model_proto = onnx.load(str(tmp_onnx))
    onnx.checker.check_model(model_proto)
    os.replace(tmp_onnx, out_onnx)
    onnx_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"    Verified ONNX export ({onnx_mb:.1f} MB)")

    # Optional `.index` -> `.vcindex`
    has_index = False
    if index_path is not None and index_path.exists():
        print(f"==> Converting FAISS index: {index_path.name}")
        vecs = extract_vectors_from_faiss_index(index_path)
        if vecs is not None and len(vecs) > 0:
            vcindex_path = out_onnx.with_suffix(".vcindex")
            build_vcindex(vecs, vcindex_path)
            has_index = True
        else:
            print("    Warning: Could not parse vectors from .index file (skipping index)")

    meta_path = out_onnx.with_suffix(".meta.json")
    meta = {
        "sample_rate": sr,
        "version": version,
        "f0": f0,
        "vec_channels": vec_channels,
        "has_index": has_index,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"==> Done! Saved {out_onnx} + {meta_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an RVC v2 .pth or .zip model (+ optional .index) into VoiceCover ONNX format."
    )
    parser.add_argument("input", help="Path to .pth checkpoint or .zip archive containing .pth/.index")
    parser.add_argument("output", nargs="?", help="Optional explicit output .onnx path")
    parser.add_argument("--index", help="Optional path to matching FAISS .index file")
    parser.add_argument("--out-dir", help="Output directory (defaults to VoiceCover custom models folder)")
    parser.add_argument("--name", help="Output filename stem (without .onnx)")
    args = parser.parse_args()

    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        print(f"Error: file not found: {src}", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="vc_rvc_conv_") as tmp_dir:
        pth_file: Optional[Path] = None
        idx_file: Optional[Path] = Path(args.index).expanduser().resolve() if args.index else None

        if src.suffix.lower() == ".zip":
            print(f"==> Extracting archive: {src.name}")
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmp_dir)
            extracted = list(Path(tmp_dir).rglob("*"))
            pths = [p for p in extracted if p.is_file() and p.suffix.lower() == ".pth" and not p.name.startswith("D_")]
            idxs = [p for p in extracted if p.is_file() and p.suffix.lower() == ".index"]
            if not pths:
                print("Error: No .pth file found inside .zip archive.", file=sys.stderr)
                sys.exit(1)
            # Prefer non-discriminator, largest or generator .pth
            pths.sort(key=lambda p: p.stat().st_size)
            pth_file = pths[0]
            if idx_file is None and idxs:
                idx_file = idxs[0]
        elif src.suffix.lower() == ".pth":
            pth_file = src
            # Auto-discover sibling .index in same folder if --index not specified
            if idx_file is None:
                siblings = list(src.parent.glob("*.index"))
                if len(siblings) == 1:
                    idx_file = siblings[0]
        else:
            print(f"Error: Expected a .pth or .zip file, got: {src.name}", file=sys.stderr)
            sys.exit(1)

        stem = args.name or src.stem
        if args.output:
            out_onnx = Path(args.output).expanduser().resolve()
        else:
            out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else default_custom_dir()
            out_onnx = out_dir / f"{stem}.onnx"

        convert_pth_to_onnx(pth_file, out_onnx, idx_file)


if __name__ == "__main__":
    main()
