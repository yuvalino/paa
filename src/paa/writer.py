"""Making a texture from a picture."""
from __future__ import annotations

import os
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import dxt
from ._lzss import LzssState, lzss_pack
from .codec import Format, PaaError
from .file import Mipmap, Paa
from .hints import DEFAULT, Hint, hint_for
from .transform import apply_filter, average_color, halve, halving_mode, swizzle

__all__ = ["encode", "write", "as_rgba", "lzo_available"]

_F = np.float32

try:                                        # optional: smaller files
    import lzo as _lzo
except ImportError:                         # pragma: no cover
    _lzo = None


def lzo_available() -> bool:
    """Whether large DXT mipmaps are LZO-compressed on writing (needs the ``python-lzo``
    package).  Without it they are stored as they are, which every reader accepts."""
    return _lzo is not None


def as_rgba(image) -> np.ndarray:
    """A picture as an ``(H, W, 4)`` ``uint8`` RGBA array.

    Accepts arrays of shape ``(H, W)`` (grey), ``(H, W, 2)`` (grey, alpha), ``(H, W, 3)`` and
    ``(H, W, 4)``, of ``uint8`` or of floats 0..1, and Pillow images.
    """
    if not isinstance(image, np.ndarray):
        if hasattr(image, "convert") and hasattr(image, "mode"):        # a Pillow image
            image = np.asarray(image.convert("RGBA"))
        else:
            image = np.asarray(image)
    a = image
    if a.dtype != np.uint8:
        if a.dtype.kind == "f":
            a = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
        elif a.dtype.kind in "iu":
            a = np.clip(a, 0, 255).astype(np.uint8)
        else:
            raise PaaError(f"cannot use an array of {a.dtype} as a picture")
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4):
        raise PaaError(f"cannot use an array of shape {image.shape} as a picture")
    if a.shape[2] == 4:
        return np.ascontiguousarray(a)
    h, w, c = a.shape
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., 3] = a[..., 1] if c == 2 else 255
    out[..., :3] = a[..., :1] if c <= 2 else a[..., :3]
    return out


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _rn(x) -> np.ndarray:
    return np.rint(np.asarray(x, dtype=_F)).astype(np.int32)


def _pack16(image: np.ndarray, fmt: Format) -> bytes:
    c = image.astype(_F)
    if fmt is Format.ARGB4444:
        v = _rn(c * _F(15.0 / 255.0)).astype(np.uint16)
        px = (v[..., 3] << 12) | (v[..., 0] << 8) | (v[..., 1] << 4) | v[..., 2]
    elif fmt is Format.ARGB1555:
        v = _rn(c[..., :3] * _F(31.0 / 255.0)).astype(np.uint16)
        a = _rn(c[..., 3] / _F(255.0)).astype(np.uint16)
        px = (a << 15) | (v[..., 0] << 10) | (v[..., 1] << 5) | v[..., 2]
    else:                                   # AI88
        grey = np.clip(_rn(c[..., 0] * _F(0.299) + c[..., 1] * _F(0.587) + c[..., 2] * _F(0.114)), 0, 255)
        px = (image[..., 3].astype(np.uint16) << 8) | grey.astype(np.uint16)
    return px.astype("<u2").tobytes()


def _choose_format(image: np.ndarray, hint: Hint, pow2: bool) -> Format:
    h, w = image.shape[:2]
    name = (hint.format or "").upper()
    if name in ("DXT1", "DXT2", "DXT3", "DXT4", "DXT5") and pow2:
        return Format[name]
    if name == "ARGB1555":
        return Format.ARGB1555
    if name in ("ARGB4444", "ARGB8888"):
        return Format.ARGB4444
    if name == "AI88":
        return Format.AI88
    if name and not name.startswith("DXT") and name != "DEFAULT":
        raise PaaError(f"cannot write format {hint.format!r}")
    alpha = image[..., 3]
    binary = bool(((alpha == 0) | (alpha == 255)).all())
    dxt_ok = hint.enable_dxt and w >= 4 and h >= 4 and pow2
    if binary:
        return Format.DXT1 if dxt_ok else Format.ARGB1555
    return Format.DXT5 if dxt_ok else Format.ARGB4444


def encode(image, name: str | os.PathLike | None = None, *, hint: Hint | None = None, format=None,
           mipmaps: bool = True, lzo: bool | None = None) -> Paa:
    """Make a texture from a picture.

    ``image``
        anything :func:`as_rgba` accepts.  DXT formats need a width and height that are powers
        of two, and at least 4.
    ``name``
        the texture's file name: its suffix (``_co``, ``_nohq``, ``_lca`` ...) selects the
        conversion rule, as the game's tools do.  Without it the plain rule applies: DXT1 for
        a picture whose alpha is all 0 or 255, DXT5 otherwise.
    ``hint``
        a conversion rule to use instead of the one the name gives.
    ``format``
        a :class:`~paa.codec.Format` or its name, overriding the rule's.
    ``mipmaps``
        ``False`` stores only the full-size level.
    ``lzo``
        compress large DXT levels with LZO; default: when ``python-lzo`` is installed.
    """
    src = as_rgba(image)
    if hint is None:
        hint = hint_for(name) if name is not None else DEFAULT
    if format is not None:
        hint = replace(hint, format=format.name if isinstance(format, Format) else str(format))
    if lzo is None:
        lzo = _lzo is not None
    elif lzo and _lzo is None:
        raise PaaError("LZO compression needs the python-lzo package")
    h, w = src.shape[:2]
    if w > 0x7FFF or h > 0xFFFF:
        raise PaaError(f"a {w}x{h} picture is too large for a texture")
    pow2 = _pow2(w) and _pow2(h)
    mode = halving_mode(hint.dyn_range, hint.mipmap_filter)

    fmt_name = (hint.format or "").upper()
    if pow2:
        while max(src.shape[0], src.shape[1]) > hint.limit_size and min(src.shape[0], src.shape[1]) > 1:
            src = halve(src, mode)
        if hint.autoreduce:
            flat = src.reshape(-1, 4)
            if (flat == flat[0]).all():
                src = np.ascontiguousarray(np.broadcast_to(
                    flat[0], (min(src.shape[0], 4), min(src.shape[1], 4), 4)))
            if fmt_name in ("DXT2", "DXT3", "DXT4", "DXT5") and (src[..., 3] >= 0xF0).all():
                hint = replace(hint, format="DXT1")
    fmt = _choose_format(src, hint, pow2)
    if fmt in (Format.DXT2, Format.DXT4):
        raise PaaError(f"writing {fmt.name} (premultiplied alpha) is not supported")
    if fmt.is_dxt and (src.shape[0] < 4 or src.shape[1] < 4):
        raise PaaError(f"{fmt.name} needs at least 4x4 pixels")

    alpha = src[..., 3]
    tags: dict[str, bytes] = {}
    r, g, b, a = average_color(src, srgb=hint.dyn_range)
    tags["AVGC"] = bytes((b, g, r, a))
    tags["MAXC"] = b"\xff\xff\xff\xff"
    if not ((alpha & 0xF0) == 0xF0).all():
        if fmt in (Format.DXT1, Format.ARGB1555):
            flag = 2
        elif fmt.is_dxt:
            flag = 1
        else:
            flag = 2 if ((alpha == 0) | (alpha == 255)).all() else 1
        tags["FLAG"] = struct.pack("<I", flag)
    codes = hint.swizzle_codes
    if hint.virtual_swizzle and codes != (0, 1, 2, 3):
        tags["SWIZ"] = bytes(codes)

    weights = dxt.WEIGHTS[hint.error_metrics.lower()]
    levels: list[Mipmap] = []
    packing = LzssState()                    # shared by the levels of the file
    while True:
        lh, lw = src.shape[:2]
        level = swizzle(apply_filter(src, hint.mipmap_filter), codes)
        if fmt is Format.DXT1:
            data = dxt.encode_dxt1(dxt.binarise_alpha(level), weights)
        elif fmt is Format.DXT3:
            data = dxt.encode_dxt3(level, weights)
        elif fmt is Format.DXT5:
            data = dxt.encode_dxt5(level, weights)
        else:
            data = _pack16(level, fmt)
        stored, packed = data, False
        if fmt.is_dxt:
            if lzo and lw >= 256:
                small = _lzo.compress(data, 9, False)
                if len(small) < len(data):
                    stored, packed = small, True
        else:
            stored = lzss_pack(data, state=packing)
        levels.append(Mipmap(lw, lh, stored, packed, fmt, data))
        if not mipmaps or len(levels) >= 13 or lw % 2 or lh % 2:
            break
        if fmt.is_dxt and (lw // 2 < 4 or lh // 2 < 4):
            break
        if lw // 2 < 1 or lh // 2 < 1:
            break
        src = halve(src, mode)
    return Paa(fmt, levels, tags)


def write(path, image, *, name: str | os.PathLike | None = None, **options) -> Paa:
    """Make a texture from a picture and save it; the conversion rule comes from the file name
    (or from ``name`` when given).  Options are those of :func:`encode`.  Returns the texture."""
    paa = encode(image, name if name is not None else Path(os.fspath(path)).name, **options)
    paa.save(path)
    return paa
