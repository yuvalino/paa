"""The block search of :mod:`paa.dxt`, compiled with numba and run on all cores.

It gives the same blocks
as the numpy code in :mod:`paa.dxt`, only much sooner.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

_BIG = 1 << 62


@njit(cache=True, nogil=True)
def _rn(x):
    return int(np.rint(np.float32(x)))


@njit(cache=True, nogil=True)
def _sort_desc(cnt, val, n):
    """Sort ``n`` (count, value) entries by count, largest first, with an unstable quicksort whose
    steps decide the order of equal counts."""
    if n < 2:
        return
    lostk = np.empty(32, np.int64)
    histk = np.empty(32, np.int64)
    top = 0
    lo = 0
    hi = n - 1
    while True:
        size = hi - lo + 1
        again = False
        if size <= 8:
            h = hi
            while h > lo:
                m = lo
                for p in range(lo + 1, h + 1):
                    if cnt[m] - cnt[p] > 0:
                        m = p
                cnt[m], cnt[h] = cnt[h], cnt[m]
                val[m], val[h] = val[h], val[m]
                h -= 1
        else:
            mid = lo + size // 2
            if cnt[mid] - cnt[lo] > 0:
                cnt[lo], cnt[mid] = cnt[mid], cnt[lo]
                val[lo], val[mid] = val[mid], val[lo]
            if cnt[hi] - cnt[lo] > 0:
                cnt[lo], cnt[hi] = cnt[hi], cnt[lo]
                val[lo], val[hi] = val[hi], val[lo]
            if cnt[hi] - cnt[mid] > 0:
                cnt[mid], cnt[hi] = cnt[hi], cnt[mid]
                val[mid], val[hi] = val[hi], val[mid]
            loguy = lo
            higuy = hi
            while True:
                if mid > loguy:
                    loguy += 1
                    while loguy < mid and cnt[mid] - cnt[loguy] <= 0:
                        loguy += 1
                if mid <= loguy:
                    loguy += 1
                    while loguy <= hi and cnt[mid] - cnt[loguy] <= 0:
                        loguy += 1
                higuy -= 1
                while higuy > mid and cnt[mid] - cnt[higuy] > 0:
                    higuy -= 1
                if higuy < loguy:
                    break
                cnt[loguy], cnt[higuy] = cnt[higuy], cnt[loguy]
                val[loguy], val[higuy] = val[higuy], val[loguy]
                if mid == higuy:
                    mid = loguy
            higuy += 1
            if mid < higuy:
                higuy -= 1
                while higuy > mid and cnt[mid] - cnt[higuy] == 0:
                    higuy -= 1
            if mid >= higuy:
                higuy -= 1
                while higuy > lo and cnt[mid] - cnt[higuy] == 0:
                    higuy -= 1
            if higuy - lo >= hi - loguy:
                if lo < higuy:
                    lostk[top] = lo
                    histk[top] = higuy
                    top += 1
                if loguy < hi:
                    lo = loguy
                    again = True
            else:
                if loguy < hi:
                    lostk[top] = loguy
                    histk[top] = hi
                    top += 1
                if higuy > lo:
                    hi = higuy
                    again = True
        if again:
            continue
        top -= 1
        if top < 0:
            return
        lo = lostk[top]
        hi = histk[top]


@njit(cache=True, nogil=True)
def _palette(c0, c1, four, from5, from6, pal):
    """Fill ``pal`` (4, 3) from 565 end points; returns the number of entries."""
    pal[0, 0] = from5[(c0 >> 11) & 31]
    pal[0, 1] = from6[(c0 >> 5) & 63]
    pal[0, 2] = from5[c0 & 31]
    pal[1, 0] = from5[(c1 >> 11) & 31]
    pal[1, 1] = from6[(c1 >> 5) & 63]
    pal[1, 2] = from5[c1 & 31]
    if four:
        for ch in range(3):
            d = pal[1, ch] - pal[0, ch]
            t = (d + 1) // 3 if d >= 0 else -((1 - d) // 3)
            pal[2, ch] = pal[0, ch] + t
            pal[3, ch] = pal[1, ch] - t
        return 4
    for ch in range(3):
        pal[2, ch] = (pal[0, ch] + pal[1, ch]) >> 1
    return 3


@njit(cache=True, nogil=True)
def _error(hr, hg, hb, hc, nh, pal, n, w2, best):
    s = 0
    for k in range(nh):
        m = _BIG
        for i in range(n):
            dr = hr[k] - pal[i, 0]
            dg = hg[k] - pal[i, 1]
            db = hb[k] - pal[i, 2]
            d = w2[0] * dr * dr + w2[1] * dg * dg + w2[2] * db * db
            if d < m:
                m = d
        s += hc[k] * m
        if s >= best:
            break
    return s


@njit(cache=True, nogil=True)
def _colour_block(px, force_opaque, w, to5, to6, from5, from6, out):
    """One 4x4 block: ``px`` (16, 4) uint8 R, G, B, A -> 8 bytes in ``out``."""
    w2 = np.empty(3, np.int64)
    for ch in range(3):
        w2[ch] = w[ch] * w[ch]
    has_t = False
    all_t = True
    for p in range(16):
        if force_opaque or px[p, 3] >= 128:
            all_t = False
        else:
            has_t = True
    if force_opaque:
        has_t = False
        all_t = False

    # the distinct pixels that count, with how often each occurs
    hk = np.empty(16, np.int64)
    hc = np.empty(16, np.int64)
    nh = 0
    if has_t and all_t:
        hk[0] = (np.int64(px[0, 3]) << 24) | (np.int64(px[0, 0]) << 16) | (np.int64(px[0, 1]) << 8) | np.int64(px[0, 2])
        hc[0] = 1
        nh = 1
    else:
        for p in range(16):
            if force_opaque or px[p, 3] >= 128:
                key = (np.int64(px[p, 3]) << 24) | (np.int64(px[p, 0]) << 16) | (np.int64(px[p, 1]) << 8) \
                    | np.int64(px[p, 2])
                found = False
                for k in range(nh):
                    if hk[k] == key:
                        hc[k] += 1
                        found = True
                        break
                if not found:
                    hk[nh] = key
                    hc[nh] = 1
                    nh += 1
        _sort_desc(hc, hk, nh)
    hr = np.empty(16, np.int64)
    hg = np.empty(16, np.int64)
    hb = np.empty(16, np.int64)
    for k in range(nh):
        hr[k] = (hk[k] >> 16) & 255
        hg[k] = (hk[k] >> 8) & 255
        hb[k] = hk[k] & 255

    # first guess: the mean colour direction at the darkest and the brightest luminance
    sr = 0
    sg = 0
    sb = 0
    lmin = 1 << 40
    lmax = -1
    for k in range(nh):
        sr += hc[k] * hr[k]
        sg += hc[k] * hg[k]
        sb += hc[k] * hb[k]
        lum = w[0] * hr[k] + w[1] * hg[k] + w[2] * hb[k]
        if lum < lmin:
            lmin = lum
        if lum > lmax:
            lmax = lum
    den = (np.float32(sr) * np.float32(w[0]) + np.float32(sg) * np.float32(w[1])) + np.float32(sb) * np.float32(w[2])
    if den <= np.float32(0.1):
        den = np.float32(0.1)
    klo = np.float32(lmin) / den
    khi = np.float32(lmax) / den
    lo = (to5[min(255, max(0, _rn(np.float32(sr) * klo)))] << 11) | (to6[min(255, max(0, _rn(np.float32(sg) * klo)))] << 5) \
        | to5[min(255, max(0, _rn(np.float32(sb) * klo)))]
    hi = (to5[min(255, max(0, _rn(np.float32(sr) * khi)))] << 11) | (to6[min(255, max(0, _rn(np.float32(sg) * khi)))] << 5) \
        | to5[min(255, max(0, _rn(np.float32(sb) * khi)))]

    pal = np.empty((4, 3), np.int64)
    best = _BIG
    if has_t:
        c0 = min(lo, hi)
        c1 = max(lo, hi)
    else:
        c0 = max(lo, hi)
        c1 = min(lo, hi)
    if not (has_t and all_t):
        n = _palette(c0, c1, not has_t, from5, from6, pal)
        best = _error(hr, hg, hb, hc, nh, pal, n, w2, _BIG)
        if best > 0:
            # every pair of the distinct 565 colours in the block
            ck = np.empty(16, np.int64)
            cc = np.empty(16, np.int64)
            nc = 0
            for k in range(nh):
                c = (to5[hr[k]] << 11) | (to6[hg[k]] << 5) | to5[hb[k]]
                found = False
                for m in range(nc):
                    if ck[m] == c:
                        cc[m] += hc[k]
                        found = True
                        break
                if not found:
                    ck[nc] = c
                    cc[nc] = hc[k]
                    nc += 1
            _sort_desc(cc, ck, nc)
            done = False
            for i in range(nc):
                for j in range(i + 1):
                    a = max(ck[i], ck[j])
                    b = min(ck[i], ck[j])
                    if has_t:
                        n = _palette(b, a, False, from5, from6, pal)
                        e = _error(hr, hg, hb, hc, nh, pal, n, w2, best)
                        if e < best:
                            best = e
                            c0 = b
                            c1 = a
                    else:
                        n = _palette(a, b, True, from5, from6, pal)
                        e = _error(hr, hg, hb, hc, nh, pal, n, w2, best)
                        if e < best:
                            best = e
                            c0 = a
                            c1 = b
                        if not force_opaque:
                            n = _palette(b, a, False, from5, from6, pal)
                            e = _error(hr, hg, hb, hc, nh, pal, n, w2, best)
                            if e < best:
                                best = e
                                c0 = b
                                c1 = a
                    if best <= 0:
                        done = True
                        break
                if done:
                    break

    # move each end point channel one step outwards
    r0 = (c0 >> 11) & 31
    g0 = (c0 >> 5) & 63
    b0 = c0 & 31
    r1 = (c1 >> 11) & 31
    g1 = (c1 >> 5) & 63
    b1 = c1 & 31
    lo0 = np.empty(3, np.int64)
    hi0 = np.empty(3, np.int64)
    lo1 = np.empty(3, np.int64)
    hi1 = np.empty(3, np.int64)
    x0 = (r0, g0, b0)
    x1 = (r1, g1, b1)
    limit = (31, 63, 31)
    for ch in range(3):
        if x0[ch] > x1[ch]:
            lo0[ch] = x0[ch]
            hi0[ch] = x0[ch] + 1
        else:
            lo0[ch] = x0[ch] - 1
            hi0[ch] = x0[ch]
        if x1[ch] >= x0[ch]:
            lo1[ch] = x1[ch]
            hi1[ch] = x1[ch] + 1
        else:
            lo1[ch] = x1[ch] - 1
            hi1[ch] = x1[ch]
        lo0[ch] = min(limit[ch], max(0, lo0[ch]))
        hi0[ch] = min(limit[ch], max(0, hi0[ch]))
        lo1[ch] = min(limit[ch], max(0, lo1[ch]))
        hi1[ch] = min(limit[ch], max(0, hi1[ch]))
    for ra in range(lo0[0], hi0[0] + 1):
        for ga in range(lo0[1], hi0[1] + 1):
            for ba in range(lo0[2], hi0[2] + 1):
                for rb in range(lo1[0], hi1[0] + 1):
                    for gb in range(lo1[1], hi1[1] + 1):
                        for bb in range(lo1[2], hi1[2] + 1):
                            a = (ra << 11) | (ga << 5) | ba
                            b = (rb << 11) | (gb << 5) | bb
                            big = max(a, b)
                            small = min(a, b)
                            if not has_t:
                                n = _palette(big, small, True, from5, from6, pal)
                                e = _error(hr, hg, hb, hc, nh, pal, n, w2, best)
                                if e < best:
                                    best = e
                                    c0 = big
                                    c1 = small
                            if not force_opaque:
                                n = _palette(small, big, False, from5, from6, pal)
                                e = _error(hr, hg, hb, hc, nh, pal, n, w2, best)
                                if e < best:
                                    best = e
                                    c0 = small
                                    c1 = big

    # indices
    n = _palette(c0, c1, c0 > c1, from5, from6, pal)
    bits = 0
    for p in range(16):
        idx = 0
        if (not force_opaque) and px[p, 3] < 128:
            idx = 3
        else:
            m = _BIG
            for i in range(n):
                dr = np.int64(px[p, 0]) - pal[i, 0]
                dg = np.int64(px[p, 1]) - pal[i, 1]
                db = np.int64(px[p, 2]) - pal[i, 2]
                d = w2[0] * dr * dr + w2[1] * dg * dg + w2[2] * db * db
                if d < m:
                    m = d
                    idx = i
        bits |= idx << (2 * p)
    out[0] = c0 & 255
    out[1] = c0 >> 8
    out[2] = c1 & 255
    out[3] = c1 >> 8
    out[4] = bits & 255
    out[5] = (bits >> 8) & 255
    out[6] = (bits >> 16) & 255
    out[7] = (bits >> 24) & 255


@njit(cache=True, nogil=True)
def _alpha_palette(a0, a1, eight, pal):
    pal[0] = a0
    pal[1] = a1
    if eight:
        for i in range(6):
            k = (6 - i) * a0 + (i + 1) * a1 + 3
            pal[2 + i] = _rn(np.float32(k) * np.float32(0.14285715) - np.float32(0.5))
    else:
        for i in range(4):
            k = (4 - i) * a0 + (i + 1) * a1 + 2
            pal[2 + i] = _rn(np.float32(k) * np.float32(0.2) - np.float32(0.5))
        pal[6] = 0
        pal[7] = 255


@njit(cache=True, nogil=True)
def _alpha_error(vals, cnts, n, pal, best):
    s = 0
    for k in range(n):
        m = _BIG
        for i in range(8):
            d = abs(pal[i] - vals[k])
            if d < m:
                m = d
        s += cnts[k] * m
        if s >= best:
            break
    return s


@njit(cache=True, nogil=True)
def _alpha_block(alpha, out):
    """One 4x4 block of alpha (16,) uint8 -> 8 bytes in ``out``."""
    seen = np.zeros(256, np.int64)
    for p in range(16):
        seen[alpha[p]] += 1
    vals = np.empty(16, np.int64)
    cnts = np.empty(16, np.int64)
    n = 0
    for v in range(255, -1, -1):                 # largest first
        if seen[v]:
            vals[n] = v
            cnts[n] = seen[v]
            n += 1
    a0 = vals[n - 1]
    a1 = vals[0]
    best = _BIG
    pal = np.empty(8, np.int64)
    done = False
    for j in range(n - 1, 0, -1):
        for i in range(j):
            hi = vals[i]
            lo = vals[j]
            _alpha_palette(hi, lo, True, pal)
            e = _alpha_error(vals, cnts, n, pal, best)
            if e < best:
                best = e
                a0 = hi
                a1 = lo
            _alpha_palette(lo, hi, False, pal)
            e = _alpha_error(vals, cnts, n, pal, best)
            if e < best:
                best = e
                a0 = lo
                a1 = hi
            if best <= 0:
                done = True
                break
        if done:
            break
    _alpha_palette(a0, a1, a0 > a1, pal)
    bits = 0
    for p in range(16):
        m = _BIG
        idx = 0
        for i in range(8):
            d = abs(pal[i] - np.int64(alpha[p]))
            if d < m:
                m = d
                idx = i
        bits |= idx << (3 * p)
    out[0] = a0
    out[1] = a1
    for i in range(6):
        out[2 + i] = (bits >> (8 * i)) & 255


@njit(cache=True, nogil=True, parallel=True)
def colour_blocks(px, force_opaque, w, to5, to6, from5, from6):
    """``px`` (N, 16, 4) uint8 -> (N, 8) uint8 colour blocks."""
    out = np.empty((px.shape[0], 8), np.uint8)
    for i in prange(px.shape[0]):
        _colour_block(px[i], force_opaque, w, to5, to6, from5, from6, out[i])
    return out


@njit(cache=True, nogil=True, parallel=True)
def alpha_blocks(alpha):
    """``alpha`` (N, 16) uint8 -> (N, 8) uint8 interpolated-alpha blocks."""
    out = np.empty((alpha.shape[0], 8), np.uint8)
    for i in prange(alpha.shape[0]):
        _alpha_block(alpha[i], out[i])
    return out
