"""Pixel formats of PAA textures and their decoding to RGBA.

Every decoder takes the stored bytes of one mipmap and returns an ``(height, width, 4)`` ``uint8``
array in R, G, B, A order.
"""
from __future__ import annotations

import enum

import numpy as np

__all__ = ["Format", "PaaError", "encoded_size", "decode_pixels"]


class PaaError(ValueError):
    pass


class Format(enum.IntEnum):
    """The type word a PAA file starts with."""
    DXT1 = 0xFF01
    DXT2 = 0xFF02
    DXT3 = 0xFF03
    DXT4 = 0xFF04
    DXT5 = 0xFF05
    ARGB4444 = 0x4444
    ARGB1555 = 0x1555
    ARGB8888 = 0x8888
    AI88 = 0x8080

    @property
    def is_dxt(self) -> bool:
        return (self.value & 0xFF00) == 0xFF00

    @property
    def has_alpha(self) -> bool:
        """Whether the format can store more than fully opaque pixels."""
        return self is not Format.DXT1

    @property
    def bits_per_pixel(self) -> int:
        if self is Format.DXT1:
            return 4
        if self.is_dxt:
            return 8
        return 32 if self is Format.ARGB8888 else 16


def encoded_size(fmt: Format, width: int, height: int) -> int:
    """Bytes of one stored mipmap before any stream compression."""
    if fmt.is_dxt:
        blocks = max(1, (width + 3) // 4) * max(1, (height + 3) // 4)
        return blocks * (8 if fmt is Format.DXT1 else 16)
    return width * height * (4 if fmt is Format.ARGB8888 else 2)


# --------------------------------------------------------------------------
# DXT
# --------------------------------------------------------------------------

def _expand565(c: np.ndarray) -> np.ndarray:
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.int32)


def _colour_blocks(blocks: np.ndarray, dxt1: bool) -> np.ndarray:
    """``(N, 8)`` colour blocks -> ``(N, 16, 4)`` RGBA texels."""
    b = blocks.astype(np.uint32)
    c0 = b[:, 0] | (b[:, 1] << 8)
    c1 = b[:, 2] | (b[:, 3] << 8)
    bits = b[:, 4] | (b[:, 5] << 8) | (b[:, 6] << 16) | (b[:, 7] << 24)
    p0, p1 = _expand565(c0), _expand565(c1)
    n = blocks.shape[0]
    pal = np.empty((n, 4, 4), dtype=np.int32)
    pal[:, 0, :3] = p0
    pal[:, 1, :3] = p1
    pal[:, :, 3] = 255
    four = (c0 > c1) if dxt1 else np.ones(n, dtype=bool)
    pal[:, 2, :3] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    pal[:, 3, 3] = np.where(four, 255, 0)
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None, :]) & 3
    return np.take_along_axis(pal, idx[:, :, None].astype(np.intp), axis=1).astype(np.uint8)


def _alpha_blocks(blocks: np.ndarray) -> np.ndarray:
    """``(N, 8)`` interpolated-alpha blocks -> ``(N, 16)`` alpha values."""
    n = blocks.shape[0]
    a0 = blocks[:, 0].astype(np.int32)
    a1 = blocks[:, 1].astype(np.int32)
    pal = np.empty((n, 8), dtype=np.int32)
    pal[:, 0] = a0
    pal[:, 1] = a1
    eight = a0 > a1
    for i in range(1, 7):
        six = ((5 - i) * a0 + i * a1) // 5 if i < 5 else (0 if i == 5 else 255)
        pal[:, i + 1] = np.where(eight, ((7 - i) * a0 + i * a1) // 7, six)
    bits = np.zeros(n, dtype=np.uint64)
    for i in range(6):
        bits |= blocks[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    idx = (bits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(7)
    return np.take_along_axis(pal, idx.astype(np.intp), axis=1).astype(np.uint8)


def _from_blocks(texels: np.ndarray, width: int, height: int) -> np.ndarray:
    bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
    img = texels.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(img[:height, :width])


def _unpremultiply(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.uint32)
    rgb = rgba[..., :3].astype(np.uint32)
    out = rgba.copy()
    out[..., :3] = np.where(a > 0, np.minimum(255, (rgb * 255 + a // 2) // np.maximum(a, 1)), 0).astype(np.uint8)
    return out


def _decode_dxt(fmt: Format, data, width: int, height: int) -> np.ndarray:
    n = max(1, (width + 3) // 4) * max(1, (height + 3) // 4)
    if fmt is Format.DXT1:
        blocks = np.frombuffer(data, dtype=np.uint8, count=n * 8).reshape(n, 8)
        return _from_blocks(_colour_blocks(blocks, True), width, height)
    blocks = np.frombuffer(data, dtype=np.uint8, count=n * 16).reshape(n, 16)
    texels = _colour_blocks(blocks[:, 8:], False)
    if fmt in (Format.DXT2, Format.DXT3):
        a = blocks[:, :8]
        texels[:, :, 3] = np.stack([a & 15, a >> 4], -1).reshape(n, 16) * 17
    else:
        texels[:, :, 3] = _alpha_blocks(blocks[:, :8])
    out = _from_blocks(texels, width, height)
    return _unpremultiply(out) if fmt in (Format.DXT2, Format.DXT4) else out


# --------------------------------------------------------------------------
# uncompressed formats
# --------------------------------------------------------------------------

def decode_pixels(fmt: Format, data, width: int, height: int) -> np.ndarray:
    """Stored bytes of one mipmap -> ``(height, width, 4)`` RGBA ``uint8``."""
    want = encoded_size(fmt, width, height)
    if len(data) < want:
        raise PaaError(f"{fmt.name} {width}x{height}: {len(data)} bytes, expected {want}")
    if fmt.is_dxt:
        return _decode_dxt(fmt, data, width, height)
    if fmt is Format.ARGB8888:
        px = np.frombuffer(data, dtype=np.uint8, count=width * height * 4).reshape(height, width, 4)
        return np.ascontiguousarray(px[:, :, [2, 1, 0, 3]])       # stored B, G, R, A
    px = np.frombuffer(data, dtype="<u2", count=width * height).reshape(height, width).astype(np.uint32)
    out = np.empty((height, width, 4), dtype=np.uint8)
    if fmt is Format.ARGB4444:
        out[..., 3] = ((px >> 12) & 15) * 17
        out[..., 0] = ((px >> 8) & 15) * 17
        out[..., 1] = ((px >> 4) & 15) * 17
        out[..., 2] = (px & 15) * 17
    elif fmt is Format.ARGB1555:
        out[..., 3] = ((px >> 15) & 1) * 255
        for ch, shift in ((0, 10), (1, 5), (2, 0)):
            v = (px >> shift) & 31
            out[..., ch] = (v << 3) | (v >> 2)
    else:                                                          # AI88: intensity low, alpha high
        out[..., 0] = out[..., 1] = out[..., 2] = px & 255
        out[..., 3] = px >> 8
    return out
