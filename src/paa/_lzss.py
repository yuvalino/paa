"""LZSS packing as the game's tools do it: a 4096 byte window that starts out filled with spaces,
matches of 3 to 18 bytes found through a binary search tree, then a 4 byte sum of the data.

The streams of one file are not independent: the last part of the window (the look-ahead and
its mirrored tail, 35 bytes) is carried from one stream to the next, and decides between
equally long matches near the end of a short stream.  Pass the same :class:`LzssState` to the
calls for a file's mipmaps, largest first; without one the carried bytes are zero.
"""
from __future__ import annotations

import struct

__all__ = ["lzss_pack", "LzssState", "advance_state"]

_N = 4096
_F = 18
_THRESHOLD = 2
_NIL = _N


class LzssState:
    """The window bytes carried from one packed stream to the next."""

    def __init__(self) -> None:
        self.tail = bytearray(_F + _F - 1)


def advance_state(state: LzssState, data: bytes) -> None:
    """Leave ``state`` as packing ``data`` would, without packing (fast)."""
    tail = state.tail
    n = len(data)
    head = min(_F, n)
    tail[:head] = data[:head]
    # byte j >= 18 lands at ring position (j - 18) & 4095; only 4078..4095 and
    # 0..16 (mirrored at 4096..4112) are kept.  The last write to each wins.
    for j in range(max(_F, n - _N), n):
        s = (j - _F) & (_N - 1)
        if s >= _N - _F:
            tail[s - (_N - _F)] = data[j]
        elif s < _F - 1:
            tail[_F + s] = data[j]


def lzss_pack(data: bytes, signed_sum: bool = True, state: LzssState | None = None) -> bytes:
    """Pack ``data``.  ``signed_sum`` sums the bytes as signed values (textures do)."""
    n_in = len(data)
    if state is None:
        state = LzssState()
    text = bytearray(b" " * (_N - _F)) + state.tail
    lson = [_NIL] * (_N + 1)
    rson = [_NIL] * (_N + 257)
    dad = [_NIL] * (_N + 1)
    match_position = 0
    match_length = 0

    def insert(r: int) -> None:
        nonlocal match_position, match_length
        cmp = 1
        p = _N + 1 + text[r]
        rson[r] = lson[r] = _NIL
        match_length = 0
        while True:
            if cmp >= 0:
                if rson[p] != _NIL:
                    p = rson[p]
                else:
                    rson[p] = r
                    dad[r] = p
                    return
            else:
                if lson[p] != _NIL:
                    p = lson[p]
                else:
                    lson[p] = r
                    dad[r] = p
                    return
            i = 1
            while i < _F:
                cmp = text[r + i] - text[p + i]
                if cmp != 0:
                    break
                i += 1
            if i > match_length:
                match_position = p
                match_length = i
                if i >= _F:
                    break
        dad[r] = dad[p]
        lson[r] = lson[p]
        rson[r] = rson[p]
        dad[lson[p]] = r
        dad[rson[p]] = r
        if rson[dad[p]] == p:
            rson[dad[p]] = r
        else:
            lson[dad[p]] = r
        dad[p] = _NIL

    def delete(p: int) -> None:
        if dad[p] == _NIL:
            return
        if rson[p] == _NIL:
            q = lson[p]
        elif lson[p] == _NIL:
            q = rson[p]
        else:
            q = lson[p]
            if rson[q] != _NIL:
                while rson[q] != _NIL:
                    q = rson[q]
                rson[dad[q]] = lson[q]
                dad[lson[q]] = dad[q]
                lson[q] = lson[p]
                dad[lson[p]] = q
            rson[q] = rson[p]
            dad[rson[p]] = q
        dad[q] = dad[p]
        if rson[dad[p]] == p:
            rson[dad[p]] = q
        else:
            lson[dad[p]] = q
        dad[p] = _NIL

    out = bytearray()
    pos = 0
    s = 0
    r = _N - _F
    length = min(_F, n_in)
    text[r:r + length] = data[:length]
    pos = length
    if length:
        for i in range(1, _F + 1):
            insert(r - i)
        insert(r)
        code = bytearray(17)
        code_ptr = 1
        mask = 1
        while length > 0:
            if match_length > length:
                match_length = length
            if match_length <= _THRESHOLD:
                match_length = 1
                code[0] |= mask
                code[code_ptr] = text[r]
                code_ptr += 1
            else:
                back = (r - match_position) & (_N - 1)
                code[code_ptr] = back & 0xFF
                code[code_ptr + 1] = ((back >> 4) & 0xF0) | (match_length - (_THRESHOLD + 1))
                code_ptr += 2
            mask = (mask << 1) & 0xFF
            if mask == 0:
                out += code[:code_ptr]
                code[0] = 0
                code_ptr = mask = 1
            last = match_length
            i = 0
            while i < last and pos < n_in:
                c = data[pos]
                pos += 1
                delete(s)
                text[s] = c
                if s < _F - 1:
                    text[s + _N] = c
                s = (s + 1) & (_N - 1)
                r = (r + 1) & (_N - 1)
                insert(r)
                i += 1
            while i < last:
                i += 1
                delete(s)
                s = (s + 1) & (_N - 1)
                r = (r + 1) & (_N - 1)
                length -= 1
                if length:
                    insert(r)
        if code_ptr > 1:
            out += code[:code_ptr]
    state.tail[:] = text[_N - _F:]
    if signed_sum:
        total = sum(data) - 256 * sum(1 for b in data if b >= 128)
    else:
        total = sum(data)
    return bytes(out) + struct.pack("<I", total & 0xFFFFFFFF)
