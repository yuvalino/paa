"""LZSS packing as the game's tools do it: a 4096 byte window that starts out filled with spaces,
matches of 3 to 18 bytes found through a binary search tree, then a 4 byte sum of the data.

The matches chosen are those of the classic tree-based encoder, so the stream comes out the same.
"""
from __future__ import annotations

import struct

__all__ = ["lzss_pack"]

_N = 4096
_F = 18
_THRESHOLD = 2
_NIL = _N


def lzss_pack(data: bytes, signed_sum: bool = True) -> bytes:
    """Pack ``data``.  ``signed_sum`` sums the bytes as signed values (textures do)."""
    n_in = len(data)
    text = bytearray(b" " * (_N + _F - 1))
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
    if signed_sum:
        total = sum(data) - 256 * sum(1 for b in data if b >= 128)
    else:
        total = sum(data)
    return bytes(out) + struct.pack("<I", total & 0xFFFFFFFF)
