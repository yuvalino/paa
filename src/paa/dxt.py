"""DXT block compression.

The search per 4x4 block, for colour:

1. a first guess: the block's mean colour direction scaled to its darkest and brightest pixel;
2. every pair of the distinct RGB565 colours present in the block as end points;
3. one pass that moves each end point channel one step outwards (64 combinations);

keeping the first candidate with the smallest error.  The error is a weighted sum of squared
channel differences between each pixel and its nearest palette entry.  DXT1 blocks try both the
4-colour and the 3-colour palette; a pixel whose alpha is below 128 takes the transparent index.

Interpolated alpha (DXT5) tries every pair of the alpha values present, in both the 8- and the
6-value palette, by sum of absolute differences.

All rounding is single-precision round-half-to-even, which is what makes the result repeatable.
"""
from __future__ import annotations

import os

import numpy as np

__all__ = ["WEIGHTS", "encode_dxt1", "encode_dxt3", "encode_dxt5", "binarise_alpha", "accelerated"]

try:                                    # the same search, compiled
    if os.environ.get("PAA_NO_JIT"):
        raise ImportError
    from . import _jit
except Exception:                       # numba missing, or unusable on this machine
    _jit = None


def accelerated() -> bool:
    """Whether block compression runs compiled (numba is installed) rather than in numpy."""
    return _jit is not None

#: channel weights (R, G, B) of the error metrics
WEIGHTS = {"eye": (5, 9, 2), "distance": (5, 5, 5), "distancexy": (5, 5, 0)}

_F = np.float32
_BIG = np.int64(1) << 62


def _rn(x) -> np.ndarray:
    """float32 round half to even -> int32"""
    return np.rint(np.asarray(x, dtype=_F)).astype(np.int32)


def _f32(bits: int) -> np.float32:
    return np.array([bits], dtype="<u4").view("<f4")[0]


_TO5 = _rn(np.arange(256, dtype=_F) * _f32(0x3DF8F8F9))          # 31 / 255
_TO6 = _rn(np.arange(256, dtype=_F) * _f32(0x3E7CFCFD))          # 63 / 255
_FROM5 = _rn(np.arange(32, dtype=_F) * _F(8.2258062))
_FROM6 = _rn(np.arange(64, dtype=_F) * _F(4.0476189))
_TO5_64, _TO6_64, _FROM5_64, _FROM6_64 = (t.astype(np.int64) for t in (_TO5, _TO6, _FROM5, _FROM6))


def _to565(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) 0..255 -> packed 565 (int32)"""
    return (_TO5[rgb[..., 0]] << 11) | (_TO6[rgb[..., 1]] << 5) | _TO5[rgb[..., 2]]


def _to888(c: np.ndarray) -> np.ndarray:
    """packed 565 -> (..., 3) int32"""
    return np.stack([_FROM5[(c >> 11) & 31], _FROM6[(c >> 5) & 63], _FROM5[c & 31]], -1)


def _pal4(c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    """(M, 3) end points -> (M, 4, 3)"""
    d = c1 - c0
    t = np.where(d >= 0, (d + 1) // 3, -((1 - d) // 3))
    return np.stack([c0, c1, c0 + t, c1 - t], 1)


def _pal3(c0: np.ndarray, c1: np.ndarray) -> np.ndarray:
    return np.stack([c0, c1, (c0 + c1) >> 1], 1)


# --------------------------------------------------------------------------
# the order equal elements are tried in
# --------------------------------------------------------------------------

def _sort_order(counts: tuple) -> tuple:
    """Positions of ``counts`` after sorting by count descending with an unstable quicksort:
    the order of equal counts follows from its steps, and decides which of two equally good
    candidates is tried first."""
    a = list(range(len(counts)))

    def greater(x, y):          # comparator(x, y) > 0: x belongs after y
        return counts[a[y]] - counts[a[x]] > 0

    def cmp(x, y):
        return counts[a[y]] - counts[a[x]]

    def short(lo, hi):
        while hi > lo:
            m = lo
            for p in range(lo + 1, hi + 1):
                if greater(p, m):
                    m = p
            a[m], a[hi] = a[hi], a[m]
            hi -= 1

    stack = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        while True:
            size = hi - lo + 1
            if size < 2:
                break
            if size <= 8:
                short(lo, hi)
                break
            mid = lo + size // 2
            if greater(lo, mid):
                a[lo], a[mid] = a[mid], a[lo]
            if greater(lo, hi):
                a[lo], a[hi] = a[hi], a[lo]
            if greater(mid, hi):
                a[mid], a[hi] = a[hi], a[mid]
            loguy, higuy = lo, hi
            while True:
                if mid > loguy:
                    loguy += 1
                    while loguy < mid and cmp(loguy, mid) <= 0:
                        loguy += 1
                if mid <= loguy:
                    loguy += 1
                    while loguy <= hi and cmp(loguy, mid) <= 0:
                        loguy += 1
                higuy -= 1
                while higuy > mid and cmp(higuy, mid) > 0:
                    higuy -= 1
                if higuy < loguy:
                    break
                a[loguy], a[higuy] = a[higuy], a[loguy]
                if mid == higuy:
                    mid = loguy
            higuy += 1
            if mid < higuy:
                higuy -= 1
                while higuy > mid and cmp(higuy, mid) == 0:
                    higuy -= 1
            if mid >= higuy:
                higuy -= 1
                while higuy > lo and cmp(higuy, mid) == 0:
                    higuy -= 1
            if higuy - lo >= hi - loguy:
                if lo < higuy:
                    stack.append((lo, higuy))
                if loguy < hi:
                    lo = loguy
                    continue
            else:
                if loguy < hi:
                    stack.append((loguy, hi))
                if higuy > lo:
                    hi = higuy
                    continue
            break
    return tuple(a)


_ORDER_CACHE: dict[tuple, tuple] = {}


def _sorted_positions(counts: np.ndarray) -> np.ndarray:
    """``counts`` (N, 16), entries in front and zeros after them -> (N, 16) positions that put the
    entries of each row into sorted order (padding stays behind)."""
    rows, inverse = np.unique(counts, axis=0, return_inverse=True)
    perms = np.empty((rows.shape[0], 16), dtype=np.intp)
    for r, row in enumerate(rows):
        n = int(np.count_nonzero(row))
        key = tuple(int(v) for v in row[:n])
        p = _ORDER_CACHE.get(key)
        if p is None:
            p = _ORDER_CACHE[key] = _sort_order(key)
        perms[r, :n] = p
        perms[r, n:] = np.arange(n, 16)
    return perms[inverse.reshape(-1)]


def _distinct(keys: np.ndarray, weight: np.ndarray):
    """Distinct ``keys`` per row among entries with ``weight`` > 0, in order of first appearance.

    Returns ``(position, total, n)``: for each row the positions of the first appearances moved to
    the front, the summed weight of each (0 behind them), and how many there are.
    """
    used = weight > 0
    eq = (keys[:, :, None] == keys[:, None, :]) & used[:, None, :] & used[:, :, None]
    first = used & (eq.argmax(2) == np.arange(16)[None, :])
    total = np.where(first, (eq * weight[:, None, :]).sum(2), 0)
    position = np.argsort(~first, axis=1, kind="stable")
    return position, np.take_along_axis(total, position, 1), first.sum(1)


# --------------------------------------------------------------------------
# colour blocks
# --------------------------------------------------------------------------

def _colour_blocks_some(px: np.ndarray, force_opaque: bool, weights) -> np.ndarray:
    """``px`` (N, 16, 4) uint8 R, G, B, A -> (N, 8) uint8 colour blocks."""
    n_blocks = px.shape[0]
    wr, wg, wb = (int(v) for v in weights)
    w2 = np.array([wr * wr, wg * wg, wb * wb], dtype=np.int32)
    rgb = px[:, :, :3].astype(np.int32)
    alpha = px[:, :, 3]
    if force_opaque:
        opaque = np.ones((n_blocks, 16), dtype=bool)
    else:
        opaque = alpha >= 0x80
    has_t = ~opaque.all(1)
    all_t = ~opaque.any(1)
    # the pixels that count: the opaque ones, or only the first pixel of a fully transparent block
    counted = opaque.copy()
    counted[all_t, 0] = True

    wv = np.array([wr, wg, wb], dtype=np.int32)
    rgbw = rgb * wv                                   # channels scaled by their weights

    def error(sel, pal):
        d = rgbw[sel][:, :, None, :] - (pal * wv)[:, None, :, :]
        e = np.einsum("mpkc,mpkc->mpk", d, d)
        return (e.min(2) * counted[sel]).sum(1, dtype=np.int64)

    # ---- first guess: mean colour direction at the darkest and the brightest luminance
    cw = counted[:, :, None]
    sums = (rgb * cw).sum(1)
    lum = rgb[:, :, 0] * wr + rgb[:, :, 1] * wg + rgb[:, :, 2] * wb
    lmin = np.where(counted, lum, np.iinfo(np.int32).max).min(1)
    lmax = np.where(counted, lum, -1).max(1)
    den = (sums[:, 0].astype(_F) * _F(wr) + sums[:, 1].astype(_F) * _F(wg)) + sums[:, 2].astype(_F) * _F(wb)
    den = np.where(den <= _F(0.1), _F(0.1), den).astype(_F)
    lo = np.clip(_rn(sums.astype(_F) * (lmin.astype(_F) / den)[:, None]), 0, 255)
    hi = np.clip(_rn(sums.astype(_F) * (lmax.astype(_F) / den)[:, None]), 0, 255)
    a, b = _to565(lo), _to565(hi)
    c_min, c_max = np.minimum(a, b), np.maximum(a, b)

    best = np.full(n_blocks, _BIG, dtype=np.int64)
    c0 = np.where(has_t, c_min, c_max)
    c1 = np.where(has_t, c_max, c_min)
    every = np.arange(n_blocks)
    sel = every[has_t & ~all_t]
    if sel.size:
        best[sel] = error(sel, _pal3(_to888(c0[sel]), _to888(c1[sel])))
    sel = every[~has_t]
    if sel.size:
        best[sel] = error(sel, _pal4(_to888(c0[sel]), _to888(c1[sel])))

    def distances(sel, entries):
        """(M, 16, P): weighted squared distance of each pixel of the blocks ``sel`` to each of
        ``entries`` (M, P, 3)."""
        d = rgbw[sel][:, :, None, :] - (entries * wv)[:, None, :, :]
        return np.einsum("mpkc,mpkc->mpk", d, d)

    def attempt(sel, a, b, da, db, four: bool):
        """Try end points (a, b) of the blocks ``sel``; keep them where strictly better.
        ``da``, ``db`` (M, 16) are the pixels' distances to the two end points."""
        nonlocal best, c0, c1
        if not sel.size:
            return
        if four:
            p, q = np.maximum(a, b), np.minimum(a, b)
            e0, e1 = _to888(p), _to888(q)
            d = e1 - e0
            t = np.where(d >= 0, (d + 1) // 3, -((1 - d) // 3))
            between = distances(sel, np.stack([e0 + t, e1 - t], 1)).min(2)
        else:
            p, q = np.minimum(a, b), np.maximum(a, b)
            between = distances(sel, ((_to888(p) + _to888(q)) >> 1)[:, None, :])[:, :, 0]
        e = (np.minimum(np.minimum(da, db), between) * counted[sel]).sum(1, dtype=np.int64)
        better = e < best[sel]
        idx = sel[better]
        best[idx] = e[better]
        c0[idx] = p[better]
        c1[idx] = q[better]

    # ---- every pair of the distinct 565 colours in the block
    key = (px[:, :, 3].astype(np.uint32) << 24) | (rgb[:, :, 0].astype(np.uint32) << 16) \
        | (rgb[:, :, 1].astype(np.uint32) << 8) | rgb[:, :, 2].astype(np.uint32)
    position, total, _ = _distinct(key, counted.astype(np.int32))
    perm = _sorted_positions(total)
    position = np.take_along_axis(position, perm, 1)
    total = np.take_along_axis(total, perm, 1)
    c565 = _to565(np.take_along_axis(rgb, position[:, :, None], 1))
    pos2, total2, n565 = _distinct(c565, total)
    order = np.take_along_axis(pos2, _sorted_positions(total2), 1)
    colours = np.take_along_axis(c565, order, 1)
    n565 = np.where(all_t, 0, n565)

    most = int(n565.max()) if n_blocks else 0
    if most:
        own = distances(every, _to888(colours[:, :most]))          # to each of the block's colours
    for i in range(most):
        for j in range(i + 1):
            live = (n565 > i) & (best > 0)
            sel = every[live & has_t]
            attempt(sel, colours[sel, i], colours[sel, j], own[sel, :, i], own[sel, :, j], False)
            sel = every[live & ~has_t]
            attempt(sel, colours[sel, i], colours[sel, j], own[sel, :, i], own[sel, :, j], True)
            if not force_opaque:
                attempt(sel, colours[sel, i], colours[sel, j], own[sel, :, i], own[sel, :, j], False)
    del colours

    # ---- move each end point channel one step outwards
    limits = np.array([31, 63, 31], dtype=np.int32)
    x0 = np.stack([(c0 >> 11) & 31, (c0 >> 5) & 63, c0 & 31], 1)
    x1 = np.stack([(c1 >> 11) & 31, (c1 >> 5) & 63, c1 & 31], 1)
    up0, up1 = x0 > x1, x1 >= x0
    lo0 = np.clip(np.where(up0, x0, x0 - 1), 0, limits)
    hi0 = np.clip(np.where(up0, x0 + 1, x0), 0, limits)
    lo1 = np.clip(np.where(up1, x1, x1 - 1), 0, limits)
    hi1 = np.clip(np.where(up1, x1 + 1, x1), 0, limits)

    def corners(lo, hi):
        """The 8 end points of a range per channel (r, g, b bits, r highest), and for each
        whether it repeats another because a range holds a single value."""
        cols = np.zeros((n_blocks, 8), dtype=np.int32)
        again = np.zeros((n_blocks, 8), dtype=bool)
        for k in range(8):
            for ch, shift in enumerate((11, 5, 0)):
                if (k >> (2 - ch)) & 1:
                    cols[:, k] |= hi[:, ch] << shift
                    again[:, k] |= lo[:, ch] == hi[:, ch]
                else:
                    cols[:, k] |= lo[:, ch] << shift
        return cols, again

    ends0, again0 = corners(lo0, hi0)
    ends1, again1 = corners(lo1, hi1)
    near0 = distances(every, _to888(ends0))
    near1 = distances(every, _to888(ends1))
    for k0 in range(8):
        for k1 in range(8):
            fresh = ~(again0[:, k0] | again1[:, k1])
            sel = every[fresh & ~has_t]
            attempt(sel, ends0[sel, k0], ends1[sel, k1], near0[sel, :, k0], near1[sel, :, k1], True)
            if not force_opaque:
                sel = every[fresh]
                attempt(sel, ends0[sel, k0], ends1[sel, k1], near0[sel, :, k0], near1[sel, :, k1], False)

    # ---- indices
    three = c0 <= c1
    e0, e1 = _to888(c0), _to888(c1)
    pal = np.where(three[:, None, None], np.concatenate([_pal3(e0, e1), e0[:, None, :]], 1), _pal4(e0, e1))
    d = rgb[:, :, None, :] - pal[:, None, :, :]
    d *= d
    e = (d * w2).sum(-1).astype(np.int64)
    e[:, :, 3] = np.where(three[:, None], _BIG, e[:, :, 3])
    idx = e.argmin(2).astype(np.uint32)
    if not force_opaque:
        idx = np.where(opaque, idx, 3).astype(np.uint32)
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))[None, :]).sum(1, dtype=np.uint64).astype("<u4")
    out = np.empty((n_blocks, 8), dtype=np.uint8)
    out[:, 0:2] = c0.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = c1.astype("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 4:8] = bits.view(np.uint8).reshape(-1, 4)
    return out


# --------------------------------------------------------------------------
# alpha blocks
# --------------------------------------------------------------------------

_K8 = np.array([[6, 1], [5, 2], [4, 3], [3, 4], [2, 5], [1, 6]], dtype=np.int32)
_K6 = np.array([[4, 1], [3, 2], [2, 3], [1, 4]], dtype=np.int32)


def _alpha8(a0: np.ndarray, a1: np.ndarray) -> np.ndarray:
    k = a0[:, None] * _K8[None, :, 0] + a1[:, None] * _K8[None, :, 1] + 3
    mid = _rn(k.astype(_F) * _F(0.14285715) - _F(0.5))
    return np.concatenate([a0[:, None], a1[:, None], mid], 1)


def _alpha6(a0: np.ndarray, a1: np.ndarray) -> np.ndarray:
    k = a0[:, None] * _K6[None, :, 0] + a1[:, None] * _K6[None, :, 1] + 2
    mid = _rn(k.astype(_F) * _F(0.2) - _F(0.5))
    z = np.zeros_like(a0)
    return np.concatenate([a0[:, None], a1[:, None], mid, z[:, None], z[:, None] + 255], 1)


def _alpha_blocks_some(alpha: np.ndarray) -> np.ndarray:
    """``alpha`` (N, 16) uint8 -> (N, 8) uint8 interpolated-alpha blocks."""
    n_blocks = alpha.shape[0]
    a = alpha.astype(np.int32)
    s = -np.sort(-a, axis=1)                                   # descending
    keep = np.ones_like(s, dtype=bool)
    keep[:, 1:] = s[:, 1:] != s[:, :-1]
    n = keep.sum(1)
    vals = np.take_along_axis(s, np.argsort(~keep, axis=1, kind="stable"), 1)
    every = np.arange(n_blocks)
    a0 = vals[every, n - 1].copy()                             # smallest
    a1 = vals[:, 0].copy()                                     # largest
    best = np.full(n_blocks, _BIG, dtype=np.int64)

    def error(sel, pal):
        return np.abs(pal[:, None, :] - a[sel][:, :, None]).min(2).sum(1, dtype=np.int64)

    for t in range(15):
        j = n - 1 - t
        for i in range(15 - t):
            sel = every[(j >= 1) & (i < j) & (best > 0)]
            if not sel.size:
                continue
            hi, lo = vals[sel, i], vals[sel, j[sel]]
            e = error(sel, _alpha8(hi, lo))
            better = e < best[sel]
            idx = sel[better]
            best[idx], a0[idx], a1[idx] = e[better], hi[better], lo[better]
            e = error(sel, _alpha6(lo, hi))
            better = e < best[sel]
            idx = sel[better]
            best[idx], a0[idx], a1[idx] = e[better], lo[better], hi[better]

    pal = np.where((a0 <= a1)[:, None], _alpha6(a0, a1), _alpha8(a0, a1))
    idx = np.abs(pal[:, None, :] - a[:, :, None]).argmin(2).astype(np.uint64)
    bits = (idx << (np.uint64(3) * np.arange(16, dtype=np.uint64))[None, :]).sum(1, dtype=np.uint64)
    out = np.empty((n_blocks, 8), dtype=np.uint8)
    out[:, 0] = a0
    out[:, 1] = a1
    out[:, 2:] = bits.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :6]
    return out


_PIECE = 8192          # blocks worked on at a time


def _each_distinct(rows: np.ndarray, work, width: int) -> np.ndarray:
    """``work`` on the distinct rows of ``rows`` (N, ...), a piece at a time; the result (N, width)
    for all rows.  Pictures with flat areas repeat the same block many times."""
    flat = np.ascontiguousarray(rows.reshape(rows.shape[0], -1))
    keys = flat.view(np.dtype((np.void, flat.shape[1]))).reshape(-1)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    distinct = rows[first]
    out = np.empty((distinct.shape[0], width), dtype=np.uint8)
    for at in range(0, distinct.shape[0], _PIECE):
        out[at:at + _PIECE] = work(distinct[at:at + _PIECE])
    return out[inverse.reshape(-1)]


def _colour_blocks(px: np.ndarray, force_opaque: bool, weights) -> np.ndarray:
    """``px`` (N, 16, 4) uint8 R, G, B, A -> (N, 8) uint8 colour blocks."""
    if _jit is not None:
        return _jit.colour_blocks(np.ascontiguousarray(px), bool(force_opaque), np.array(weights, dtype=np.int64),
                                  _TO5_64, _TO6_64, _FROM5_64, _FROM6_64)
    return _each_distinct(px, lambda part: _colour_blocks_some(part, force_opaque, weights), 8)


def _alpha_blocks(alpha: np.ndarray) -> np.ndarray:
    """``alpha`` (N, 16) uint8 -> (N, 8) uint8 interpolated-alpha blocks."""
    if _jit is not None:
        return _jit.alpha_blocks(np.ascontiguousarray(alpha))
    return _each_distinct(alpha, _alpha_blocks_some, 8)


# --------------------------------------------------------------------------
# whole images
# --------------------------------------------------------------------------

def _blocks(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if h % 4 or w % 4:
        raise ValueError("DXT needs a width and height that are multiples of 4")
    return image.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)


def binarise_alpha(image: np.ndarray) -> np.ndarray:
    """Turn alpha into 0 or 255 for a format with 1-bit alpha, keeping how much of each 8x8 tile
    is covered.  An image whose alpha is 240 or more everywhere is returned unchanged."""
    alpha = image[..., 3]
    if (alpha >= 0xF0).all():
        return image
    out = image.copy()
    h, w = alpha.shape
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            tile = alpha[y:y + 8, x:x + 8]
            target = int(tile.sum(dtype=np.int64)) >> 8
            hist = np.bincount(tile.reshape(-1), minlength=256)
            above = np.cumsum(hist[::-1])                  # pixels with alpha >= 255, 254, ...
            reached = np.flatnonzero(above >= target)
            threshold = 255 - int(reached[0]) if reached.size else 1
            if target <= 0:
                threshold = 255
            out[y:y + 8, x:x + 8, 3] = np.where(tile < threshold, 0, 255)
    return out


def encode_dxt1(image: np.ndarray, weights=WEIGHTS["eye"]) -> bytes:
    """``image`` (H, W, 4) uint8 RGBA -> DXT1 blocks.  Pixels with alpha below 128 become
    transparent; use :func:`binarise_alpha` first for an image with soft alpha."""
    return _colour_blocks(_blocks(image), False, weights).tobytes()


def encode_dxt5(image: np.ndarray, weights=WEIGHTS["eye"]) -> bytes:
    """``image`` (H, W, 4) uint8 RGBA -> DXT5 blocks (interpolated alpha, then colour)."""
    blocks = _blocks(image)
    out = np.empty((blocks.shape[0], 16), dtype=np.uint8)
    out[:, :8] = _alpha_blocks(blocks[:, :, 3])
    out[:, 8:] = _colour_blocks(blocks, True, weights)
    return out.tobytes()


def encode_dxt3(image: np.ndarray, weights=WEIGHTS["eye"]) -> bytes:
    """``image`` (H, W, 4) uint8 RGBA -> DXT3 blocks (4-bit alpha, then colour)."""
    blocks = _blocks(image)
    out = np.empty((blocks.shape[0], 16), dtype=np.uint8)
    nib = (blocks[:, :, 3] >> 4).astype(np.uint8)
    out[:, :8] = nib[:, 0::2] | (nib[:, 1::2] << 4)
    out[:, 8:] = _colour_blocks(blocks, True, weights)
    return out.tobytes()
