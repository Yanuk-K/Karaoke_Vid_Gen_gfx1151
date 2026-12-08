"""Inference-only fast path for UVR's BSRoformer and MelBandRoformer.

The reference ``BSRoformer.forward`` spends close to half of its time outside
the matmuls that actually matter: rotary embeddings are rebuilt (in fp32, with
autocast disabled) for every attention call, einops packs and unpacks the
tensor twice per block, and autocast inserts casts around every op.

This module runs the same weights with:

* everything between the STFT and the mask in half precision (the STFT, the
  complex mask multiply and the iSTFT stay in fp32),
* rotary cos/sin tables built once per sequence length,
* plain ``transpose``/``reshape`` instead of einops,
* ``scaled_dot_product_attention`` with whichever kernel PyTorch picks.

On a Radeon 8060S (gfx1151) an 8 s stereo chunk takes roughly a quarter of the
time of the fp32 reference forward. Output matches the reference to well below
audibility; see ``scripts/bench_pipeline.py --check-separation``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FastRoformer:
    """Wraps a loaded UVR ``BSRoformer`` or ``MelBandRoformer`` for fast inference."""

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.float16) -> None:
        if len(model.layers) == 0 or any(len(block) != 2 for block in model.layers):
            raise ValueError("FastRoformer supports time/freq transformer blocks only")

        self.dtype = dtype
        self.device = next(model.parameters()).device
        self.model = model.eval()
        self.model.to(dtype)
        self.audio_channels = model.audio_channels
        self.num_stems = len(model.mask_estimators)
        self.stft_kwargs = dict(model.stft_kwargs)
        self.window = model.stft_window_fn(device=self.device).float()
        self.band_dims = tuple(model.band_split.dim_inputs)
        self._rot_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

        # Mel-band models read overlapping bands through an index table and
        # average the overlapping mask bins on the way out.
        self.freq_indices = getattr(model, "freq_indices", None)
        self.mel = self.freq_indices is not None
        if self.mel:
            self.mask_denom = (
                model.num_bands_per_freq.float().repeat_interleave(self.audio_channels).clamp(min=1e-8)[:, None]
            )
        self.final_norm = getattr(model, "final_norm", None)

        # (time_transformer, freq_transformer) per block
        self.blocks = [(time_tf, freq_tf) for time_tf, freq_tf in model.layers]

    # -- building blocks -------------------------------------------------

    def _rotary(self, attn: nn.Module, seq_len: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        rot = attn.rotary_embed
        if rot is None:
            return None
        key = (id(rot), seq_len)
        cached = self._rot_cache.get(key)
        if cached is None:
            pos = torch.arange(seq_len, device=self.device, dtype=torch.float32)
            freqs = torch.outer(pos, rot.freqs.float())  # (n, d/2)
            freqs = freqs.repeat_interleave(2, dim=-1)   # (n, d)
            # rotate_half maps pairs (x1, x2) -> (-x2, x1); fold the sign into sin
            # so the rotation is t * cos + swap_pairs(t) * signed_sin.
            sign = torch.tensor([-1.0, 1.0], device=self.device).repeat(freqs.shape[-1] // 2)
            cached = (freqs.cos().to(self.dtype), (freqs.sin() * sign).to(self.dtype))
            self._rot_cache[key] = cached
        return cached

    @staticmethod
    def _rotate(t: torch.Tensor, cos: torch.Tensor, signed_sin: torch.Tensor) -> torch.Tensor:
        swapped = t.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
        return torch.addcmul(t * cos, swapped, signed_sin)

    @staticmethod
    def _rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # Same as F.normalize(x, dim=-1) * scale * gamma, but the squared sum is
        # accumulated in fp32 so large activations cannot overflow half floats.
        l2 = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        return x * (norm.scale / l2.clamp_min(1e-4)).to(x.dtype) * norm.gamma

    def _attention(self, attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h = attn.heads
        xn = self._rms_norm(attn.norm, x)
        qkv = attn.to_qkv(xn).view(b, n, 3, h, -1).permute(2, 0, 3, 1, 4)  # (3, b, h, n, d)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rot = self._rotary(attn, n)
        if rot is not None:
            q = self._rotate(q, *rot)
            k = self._rotate(k, *rot)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = attn.to_gates(xn).sigmoid().transpose(1, 2).unsqueeze(-1)  # (b, h, n, 1)
        out = (out * gates).transpose(1, 2).reshape(b, n, -1)
        return attn.to_out[0](out)

    def _feed_forward(self, ff: nn.Module, x: torch.Tensor) -> torch.Tensor:
        net = ff.net
        return net[4](F.gelu(net[1](self._rms_norm(net[0], x))))

    def _transformer(self, tf: nn.Module, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in tf.layers:
            x = x + self._attention(attn, x)
            x = x + self._feed_forward(ff, x)
        if not isinstance(tf.norm, nn.Identity):
            x = self._rms_norm(tf.norm, x)
        return x

    # -- forward ---------------------------------------------------------

    @torch.inference_mode()
    def __call__(self, raw_audio: torch.Tensor) -> torch.Tensor:
        """raw_audio: (batch, channels, samples) fp32 -> (batch, [stems,] channels, samples)."""
        b, s, n_samples = raw_audio.shape
        stft = torch.stft(
            raw_audio.reshape(b * s, n_samples).float(),
            **self.stft_kwargs,
            window=self.window,
            return_complex=True,
        )  # (b*s, f, t)
        n_freq, n_frames = stft.shape[-2:]
        # (b, s, f, t) -> (b, f*s, t): stereo interleaved inside each frequency bin
        stft = stft.view(b, s, n_freq, n_frames).transpose(1, 2).reshape(b, n_freq * s, n_frames)

        x = torch.view_as_real(stft)                       # (b, fs, t, 2)
        if self.mel:
            x = x[:, self.freq_indices]
        x = x.permute(0, 2, 1, 3).reshape(b, n_frames, -1)  # (b, t, fs*2)

        # The band-split norm sees raw STFT values, which span far more than
        # half-float range (digital silence, very quiet passages). Normalise
        # in fp32 and only then drop to half precision.
        feats = []
        for band, net in zip(x.split(self.band_dims, dim=-1), self.model.band_split.to_features):
            normed = F.normalize(band, dim=-1) * net[0].scale
            feats.append(net[1](normed.to(self.dtype) * net[0].gamma))
        x = torch.stack(feats, dim=-2)  # (b, t, bands, d)
        n_bands, dim = x.shape[-2:]

        for time_layers, freq_layers in self.blocks:
            x = x.transpose(1, 2).reshape(b * n_bands, n_frames, dim)
            x = self._transformer(time_layers, x)
            x = x.view(b, n_bands, n_frames, dim).transpose(1, 2).reshape(b * n_frames, n_bands, dim)
            x = self._transformer(freq_layers, x)
            x = x.view(b, n_frames, n_bands, dim)

        if self.final_norm is not None:
            x = self._rms_norm(self.final_norm, x)

        band_feats = x.unbind(dim=-2)
        masks = []
        for estimator in self.model.mask_estimators:
            masks.append(torch.cat([mlp(feat) for feat, mlp in zip(band_feats, estimator.to_freqs)], dim=-1))
        mask = torch.stack(masks, dim=1).float()            # (b, n, t, bins*2)
        mask = mask.view(b, self.num_stems, n_frames, -1, 2).transpose(2, 3)
        mask = torch.view_as_complex(mask.contiguous())      # (b, n, bins, t)
        if self.mel:
            index = self.freq_indices.view(1, 1, -1, 1).expand(b, self.num_stems, -1, n_frames)
            summed = torch.zeros(
                (b, self.num_stems, n_freq * s, n_frames), dtype=mask.dtype, device=mask.device
            ).scatter_add_(2, index, mask)
            mask = summed / self.mask_denom

        est = stft.unsqueeze(1) * mask
        est = est.view(b, self.num_stems, n_freq, s, n_frames).transpose(2, 3)
        est = est.reshape(b * self.num_stems * s, n_freq, n_frames)
        audio = torch.istft(est, **self.stft_kwargs, window=self.window, return_complex=False)
        audio = audio.view(b, self.num_stems, s, -1)
        if self.num_stems == 1:
            audio = audio[:, 0]
        return audio
