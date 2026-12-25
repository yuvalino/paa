"""What happens to a picture on its way into a texture: halving for mipmaps, per-level filters,
channel swizzle, average colour.  Images are ``(H, W, 4)`` ``uint8`` arrays in R, G, B, A order.

Rounding is single-precision round-half-to-even throughout, so results are repeatable to the bit.
"""
from __future__ import annotations

import numpy as np

__all__ = ["SWIZZLE_CODES", "swizzle", "restore", "halve", "apply_filter", "average_color", "fade_factor",
           "FILTERS"]

_F = np.float32


def _rn(x) -> np.ndarray:
    return np.rint(np.asarray(x, dtype=_F)).astype(np.int32)


# --------------------------------------------------------------------------
# gamma tables
# --------------------------------------------------------------------------

def _tables():
    i = np.arange(256, dtype=_F)
    base = ((i * _F(1.0 / 255.0) + _F(0.055)) * _F(0.94786733)).astype(_F)
    lin = np.power(base.astype(np.float64), 2.4000000953674316).astype(_F)
    to_lin = np.clip(_rn(lin * _F(255.0) * _F(256.0)), 0, 65280)
    j = np.arange(2041, dtype=_F)
    p = np.power((j * _F(0.00049019611)).astype(_F).astype(np.float64), 0.4166666567325592).astype(_F)
    to_srgb = np.clip(_rn((p * _F(1.0549999) - _F(0.055)) * _F(255.0)), 0, 255)
    return to_lin.astype(np.int64), to_srgb.astype(np.uint8)


_TO_LIN, _TO_SRGB = _tables()


# --------------------------------------------------------------------------
# swizzle
# --------------------------------------------------------------------------

#: What a stored channel can hold: a source channel, its inverse, or a constant.
SWIZZLE_CODES = {"A": 0, "R": 1, "G": 2, "B": 3, "1-A": 4, "1-R": 5, "1-G": 6, "1-B": 7, "1": 8, "0": 9}
_IDENTITY = (0, 1, 2, 3)
_SOURCE = {0: 3, 1: 0, 2: 1, 3: 2}             # code of a source channel -> its index in R, G, B, A
_STORED = (3, 0, 1, 2)                         # order A, R, G, B -> index in R, G, B, A


def swizzle(image: np.ndarray, codes) -> np.ndarray:
    """Move channels as a texture stores them.  ``codes`` gives, for stored A, R, G, B in that
    order, a value of :data:`SWIZZLE_CODES`."""
    codes = tuple(int(c) for c in codes)
    if codes == _IDENTITY:
        return image
    out = np.empty_like(image)
    for place, code in zip(_STORED, codes):
        if code == 8:
            out[..., place] = 255
        elif code == 9:
            out[..., place] = 0
        elif code >= 4:
            out[..., place] = 255 - image[..., _SOURCE[code - 4]]
        else:
            out[..., place] = image[..., _SOURCE[code]]
    return out


def restore(image: np.ndarray, codes=None, max_color=None) -> np.ndarray:
    """Undo :func:`swizzle` as far as the stored channels allow, and scale by the texture's
    brightest colour.  A source channel that no stored channel holds becomes 255."""
    out = image
    if codes is not None and tuple(codes) != _IDENTITY:
        out = np.full_like(image, 255)
        found = set()
        for place, code in zip(_STORED, (int(c) for c in codes)):
            if code >= 8:
                continue
            src = _SOURCE[code % 4]
            if src in found:
                continue
            found.add(src)
            out[..., src] = 255 - image[..., place] if code >= 4 else image[..., place]
    if max_color is not None and tuple(max_color) != (255, 255, 255, 255):
        scale = np.array(max_color, dtype=np.uint32)
        out = ((out.astype(np.uint32) * scale + 127) // 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# halving
# --------------------------------------------------------------------------

def _quads(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return image.reshape(h // 2, 2, w // 2, 2, 4).transpose(0, 2, 1, 3, 4).reshape(h // 2, w // 2, 4, 4)


def halve(image: np.ndarray, mode: str = "box") -> np.ndarray:
    """Half the width and height, each output pixel from a 2x2 square.

    ``"box"``: the mean of every channel (red and green rounded down, blue and alpha to nearest).
    ``"alpha"``: colour weighted by alpha (a see-through pixel does not bleed its colour).
    ``"srgb"``: alpha-weighted and averaged in linear light.
    """
    q = _quads(image).astype(np.int64)
    a = q[..., 3]
    a_sum = a.sum(-1)
    out = np.empty(q.shape[:2] + (4,), dtype=np.uint8)
    out[..., 3] = (a_sum + 2) >> 2
    if mode == "box":
        total = q[..., :3].sum(2)
        out[..., 0] = total[..., 0] >> 2                 # red and green round down,
        out[..., 1] = total[..., 1] >> 2
        out[..., 2] = (total[..., 2] + 2) >> 2           # blue and alpha to nearest
        return out
    flat = (a_sum == 0) | (a_sum == 1020)
    inv = (_F(1.0) / np.where(a_sum == 0, 1, a_sum).astype(_F)).astype(_F)
    c = _TO_LIN[q[..., :3]] if mode == "srgb" else q[..., :3]
    plain = (c.sum(2) + 2) >> 2
    if mode != "srgb":                                   # as in the plain mean
        plain[..., 0] = c[..., 0].sum(2) >> 2
        plain[..., 1] = c[..., 1].sum(2) >> 2
    weighted = _rn((c * a[..., None]).sum(2).astype(_F) * inv[..., None])
    value = np.where(flat[..., None], plain, weighted)
    if mode == "srgb":
        out[..., :3] = _TO_SRGB[np.clip((value + 16) >> 5, 0, 2040)]
    else:
        out[..., :3] = np.clip(value, 0, 255)
    return out


# --------------------------------------------------------------------------
# per-level filters
# --------------------------------------------------------------------------

_FADE = (1.0, 0.8, 0.75, 0.67, 0.5, 0.25, 0.125, 0.0)


def fade_factor(width: int, height: int) -> float:
    """1 for a level of 128 pixels or more, falling to 0 at one pixel."""
    size = max(width, height)
    steps = 0
    while size < 128 and steps < 7:
        size *= 2
        steps += 1
    return _FADE[steps]


def _fade_out(image: np.ndarray, factor: float) -> np.ndarray:
    k = int(np.rint(_F(factor) * _F(65536.0)))
    if k == 65536:
        return image
    return (((65536 - k) * 128 + k * image.astype(np.int64)) >> 16).astype(np.uint8)


def _normalize(image: np.ndarray, factor: float) -> np.ndarray:
    f = _F(factor)
    v = image[..., :3].astype(_F) / _F(127.5) - _F(1.0)
    x, y = v[..., 0] * f, v[..., 1] * f
    z = v[..., 2] * f + (_F(1.0) - f)
    s = (y * y + x * x).astype(_F)
    s = (s + z * z).astype(_F)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = (_F(1.0) / np.sqrt(s.astype(np.float64)).astype(_F)).astype(_F)
    out = image.copy()
    for ch, c in enumerate((x, y, z)):
        out[..., ch] = np.clip(_rn(np.nan_to_num((inv * c + _F(1.0)) * _F(127.5))), 0, 255)
    return out


_PERM = np.array([
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69, 142, 8, 99, 37,
    240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32, 57, 177,
    33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175, 74, 165, 71, 134, 139, 48, 27, 166, 77, 146,
    158, 231, 83, 111, 229, 122, 60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25,
    63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100,
    109, 198, 173, 186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206,
    59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163, 70, 221, 153,
    101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104, 218, 246,
    97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192,
    214, 31, 181, 199, 106, 157, 184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222,
    114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180], dtype=np.int64)
_PERM = np.concatenate([_PERM, _PERM])


def _noise(width: int, height: int) -> np.ndarray:
    """Perlin's improved noise at 500 periods across the image, mapped to 0..1 (float32)."""
    x = (np.arange(width, dtype=_F) * (_F(1.0) / _F(width)) * _F(500.0)).astype(_F)[None, :]
    y = (np.arange(height, dtype=_F) * (_F(1.0) / _F(height)) * _F(500.0)).astype(_F)[:, None]
    x, y = np.broadcast_arrays(x, y)
    xi, yi = _rn(x - _F(0.5)), _rn(y - _F(0.5))
    xf, yf = (x - xi.astype(_F)).astype(_F), (y - yi.astype(_F)).astype(_F)
    xi, yi = xi & 255, yi & 255

    def fade(t):
        return (t * t * t * (t * (t * _F(6.0) - _F(15.0)) + _F(10.0))).astype(_F)

    def lerp(t, a, b):
        return (a + t * (b - a)).astype(_F)

    def grad(h, gx, gy):
        h = h & 15
        u = np.where(h < 8, gx, gy)
        v = np.where(h < 4, gy, np.where((h == 12) | (h == 14), gx, _F(0.0)))
        return (np.where(h & 1, -u, u) + np.where(h & 2, -v, v)).astype(_F)

    u, v = fade(xf), fade(yf)
    a = _PERM[xi] + yi
    b = _PERM[xi + 1] + yi
    aa, ab, ba, bb = _PERM[a], _PERM[a + 1], _PERM[b], _PERM[b + 1]
    one = _F(1.0)
    n = lerp(v, lerp(u, grad(_PERM[aa], xf, yf), grad(_PERM[ba], xf - one, yf)),
             lerp(u, grad(_PERM[ab], xf, yf - one), grad(_PERM[bb], xf - one, yf - one)))
    return (n * _F(0.5) + _F(0.5)).astype(_F)


def _alpha_noise(image: np.ndarray, keep: float, noise: float) -> np.ndarray:
    h, w = image.shape[:2]
    n = _noise(w, h)
    a = image[..., 3].astype(_F) * _F(0.0039215689)
    a = np.clip(_rn((n * _F(noise) + a * _F(keep)) * _F(255.0)), 0, 255)
    hist = np.bincount(a.reshape(-1), minlength=256).astype(_F)
    cdf = np.zeros(256, dtype=_F)
    run = _F(0.0)
    total = _F(w * h)
    for i in range(256):
        run = _F(run + hist[i] / total)
        cdf[i] = run
    out = image.copy()
    out[..., 3] = np.clip(_rn(cdf * _F(255.0)), 0, 255)[a]
    return out


def _add_alpha_noise(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    n = _noise(w, h)
    a = image[..., 3]
    mixed = np.clip(_rn((a.astype(_F) * _F(0.0039215689) + n) * _F(0.5) * _F(255.0)), 0, 255)
    out = image.copy()
    out[..., 3] = np.where(a == 0, 0, mixed)
    return out


#: The per-level filters by name (lower case).
FILTERS = ("default", "fadeout", "normalizenormalmap", "normalizenormalmapalpha", "normalizenormalmapfade",
           "alphanoise", "normalizenormalmapnoise", "addalphanoise")


def apply_filter(image: np.ndarray, name: str = "default") -> np.ndarray:
    """The filter a mipmap level gets before it is stored."""
    name = name.lower()
    if name == "default":
        return image
    h, w = image.shape[:2]
    if name == "fadeout":
        return _fade_out(image, fade_factor(w, h))
    if name in ("normalizenormalmap", "normalizenormalmapalpha"):
        return _normalize(image, 1.0)
    if name == "normalizenormalmapfade":
        return _normalize(image, fade_factor(w, h))
    if name == "alphanoise":
        return _alpha_noise(image, 0.50196081, 0.49803921)
    if name == "normalizenormalmapnoise":
        return _alpha_noise(_normalize(image, 1.0), 0.0, 1.0)
    if name == "addalphanoise":
        return _add_alpha_noise(image)
    raise ValueError(f"unknown mipmap filter {name!r}")


def halving_mode(dyn_range: bool, mipmap_filter: str) -> str:
    if dyn_range:
        return "srgb"
    if mipmap_filter.lower() in ("normalizenormalmapalpha", "normalizenormalmapnoise", "addalphanoise"):
        return "alpha"
    return "box"


# --------------------------------------------------------------------------
# average colour
# --------------------------------------------------------------------------

def average_color(image: np.ndarray, srgb: bool = False) -> tuple[int, int, int, int]:
    """Alpha-weighted mean colour ``(r, g, b, a)`` as the ``AVGC`` tag holds it; ``srgb``
    averages in linear light."""
    a = image[..., 3].reshape(-1)
    n = a.size
    s_a = float(a.sum(dtype=np.int64))
    avg_a = min(255, int(_rn(_F(s_a / n))))
    if s_a <= 0:
        return 0, 0, 0, avg_a
    f = (a * 0.00392156862745098).astype(_F)
    k = 255.0 / s_a
    out = []
    for ch in range(3):
        prod = (image[..., ch].reshape(-1).astype(_F) * f).astype(_F)
        if srgb:
            s = float(_TO_LIN[prod.astype(np.int64)][a != 0].sum(dtype=np.int64))
            v = min(2040, max(0, (int(_rn(_F(k * s))) + 16) >> 5))
            out.append(int(_TO_SRGB[v]))
        else:
            s = float(np.cumsum(prod.astype(np.float64))[-1])
            out.append(min(255, int(_rn(_F(k * s)))))
    return out[0], out[1], out[2], avg_a
