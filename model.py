"""Model architecture: the DDPM++ / NCSN++ UNet from Song et al. (2021).

Follows the ``cifar10_ddpmpp_continuous`` configuration of the official code:
BigGAN-style residual blocks (down/upsampling lives inside the block), skip
rescaling by 1/sqrt(2), single-head attention at 16x16 and in the middle,
GroupNorm with ``min(C // 4, 32)`` groups, swish, and a time embedding that is
either sinusoidal (VP / sub-VP, fed ``999 * t``) or Gaussian-Fourier (VE, fed
``log sigma``).

Known differences from the official network: the up path applies attention after every residual block at
16x16 (the official code applies it once per resolution), which adds four blocks (62.86M parameters), and
the attention projections use Xavier scale 1 (official: 0.1).

The training loop only assumes a callable ``(x, cond) -> output`` with the same
shape as ``x``; the output is interpreted as the *noise prediction* (so the
score is ``-output / std``), which is the sigma-rescaled score network of the
paper under a sign flip.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels):
    return max(min(channels // 4, 32), 1)


def _norm(channels):
    return nn.GroupNorm(_groups(channels), channels, eps=1e-6)


def _init(module, zero=False):
    """Xavier-uniform == the official ``variance_scaling(1, 'fan_avg', 'uniform')``."""
    if zero:
        nn.init.zeros_(module.weight)
    else:
        nn.init.xavier_uniform_(module.weight)
    nn.init.zeros_(module.bias)
    return module


def conv3x3(in_ch, out_ch, zero=False):
    return _init(nn.Conv2d(in_ch, out_ch, 3, padding=1), zero)


def conv1x1(in_ch, out_ch, zero=False):
    return _init(nn.Conv2d(in_ch, out_ch, 1), zero)


def linear(in_f, out_f):
    return _init(nn.Linear(in_f, out_f))


def sinusoidal_embedding(t, dim):
    """Transformer-style positional embedding of a (continuous) time scalar."""
    half = dim // 2
    freq = math.log(10000) / (half - 1)
    freq = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -freq)
    emb = t.float()[:, None] * freq[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class GaussianFourierProjection(nn.Module):
    """Random Fourier features (fixed, not trained) used by NCSN++ for VE."""

    def __init__(self, embed_dim, scale=16.0):
        super().__init__()
        self.register_buffer("W", torch.randn(embed_dim) * scale)

    def forward(self, x):
        proj = x.float()[:, None] * self.W[None, :] * 2 * math.pi
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class ResnetBlockBigGANpp(nn.Module):
    """BigGAN residual block with optional in-block down/up-sampling."""

    def __init__(self, in_ch, out_ch, emb_dim, dropout, up=False, down=False,
                 skip_rescale=True):
        super().__init__()
        self.up, self.down, self.skip_rescale = up, down, skip_rescale
        self.norm0 = _norm(in_ch)
        self.conv0 = conv3x3(in_ch, out_ch)
        self.emb_proj = linear(emb_dim, out_ch)
        self.norm1 = _norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv1 = conv3x3(out_ch, out_ch, zero=True)
        self.skip = conv1x1(in_ch, out_ch) if (in_ch != out_ch or up or down) else None

    def _resample(self, x):
        if self.up:
            return F.interpolate(x, scale_factor=2, mode="nearest")
        if self.down:
            return F.avg_pool2d(x, 2)
        return x

    def forward(self, x, emb):
        h = self._resample(F.silu(self.norm0(x)))
        if self.skip is not None:
            x = self._resample(x)
        h = self.conv0(h)
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv1(self.dropout(F.silu(self.norm1(h))))
        if self.skip is not None:
            x = self.skip(x)
        out = x + h
        return out / math.sqrt(2) if self.skip_rescale else out


class AttnBlock(nn.Module):
    """Single-head self-attention over spatial positions (``attention_type='ddpm'``)."""

    def __init__(self, ch, skip_rescale=True):
        super().__init__()
        self.skip_rescale = skip_rescale
        self.norm = _norm(ch)
        self.q, self.k, self.v = conv1x1(ch, ch), conv1x1(ch, ch), conv1x1(ch, ch)
        self.proj = conv1x1(ch, ch, zero=True)

    def forward(self, x):
        b, c, height, width = x.shape
        h = self.norm(x)
        q, k, v = (m(h).reshape(b, c, height * width) for m in (self.q, self.k, self.v))
        attn = torch.softmax(torch.einsum("bcn,bcm->bnm", q, k) * (c ** -0.5), dim=-1)
        h = torch.einsum("bnm,bcm->bcn", attn, v).reshape(b, c, height, width)
        out = x + self.proj(h)
        return out / math.sqrt(2) if self.skip_rescale else out


class UNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=128, ch_mult=(1, 2, 2, 2),
                 num_res_blocks=4, attn_resolutions=(16,), dropout=0.1,
                 image_size=32, embedding_type="positional", fourier_scale=16.0,
                 skip_rescale=True):
        super().__init__()
        nf = base_channels
        self.embedding_type = embedding_type
        self.nf = nf
        if embedding_type == "fourier":
            self.fourier = GaussianFourierProjection(nf, fourier_scale)
            emb_in = 2 * nf
        elif embedding_type == "positional":
            emb_in = nf
        else:
            raise ValueError(f"unknown embedding_type {embedding_type!r}")
        emb_dim = nf * 4
        self.time_dense0 = linear(emb_in, emb_dim)
        self.time_dense1 = linear(emb_dim, emb_dim)

        def res(i, o, **kw):
            return ResnetBlockBigGANpp(i, o, emb_dim, dropout, skip_rescale=skip_rescale, **kw)

        self.conv_in = conv3x3(in_channels, nf)

        self.down_blocks = nn.ModuleList()  # entries: ("res"|"attn"|"down", module)
        skip_chs = [nf]
        ch, size = nf, image_size
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                self.down_blocks.append(res(ch, nf * mult))
                ch = nf * mult
                if size in attn_resolutions:
                    self.down_blocks.append(AttnBlock(ch, skip_rescale))
                skip_chs.append(ch)
            if level != len(ch_mult) - 1:
                self.down_blocks.append(res(ch, ch, down=True))
                skip_chs.append(ch)
                size //= 2

        self.mid = nn.ModuleList([res(ch, ch), AttnBlock(ch, skip_rescale), res(ch, ch)])

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res_blocks + 1):
                self.up_blocks.append(res(ch + skip_chs.pop(), nf * mult))
                ch = nf * mult
                if size in attn_resolutions:
                    self.up_blocks.append(AttnBlock(ch, skip_rescale))
            if level != 0:
                self.up_blocks.append(res(ch, ch, up=True))
                size *= 2
        assert not skip_chs

        self.out_norm = _norm(ch)
        self.conv_out = conv3x3(ch, in_channels, zero=True)

    def embed(self, cond):
        if self.embedding_type == "fourier":
            emb = self.fourier(cond)
        else:
            emb = sinusoidal_embedding(cond, self.nf)
        emb = self.time_dense0(emb)
        return self.time_dense1(F.silu(emb))

    def forward(self, x, cond):
        emb = self.embed(cond)
        hs = [self.conv_in(x)]
        for block in self.down_blocks:
            if isinstance(block, AttnBlock):
                hs[-1] = block(hs[-1])  # attention refines the block output in place
            else:
                hs.append(block(hs[-1], emb))
        h = hs[-1]
        for layer in self.mid:
            h = layer(h, emb) if isinstance(layer, ResnetBlockBigGANpp) else layer(h)
        for block in self.up_blocks:
            if isinstance(block, AttnBlock):
                h = block(h)
            elif block.up:
                h = block(h, emb)
            else:
                h = block(torch.cat([h, hs.pop()], dim=1), emb)
        assert not hs
        return self.conv_out(F.silu(self.out_norm(h)))
