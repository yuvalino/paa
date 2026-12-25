"""``paa``: look at and convert PAA textures.

    paa info rock_co.paa
    paa convert grass_co.png                 -> grass_co.paa
    paa convert rock_co.paa rock_co.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import Format, PaaError, __version__, encode, hint_for, lzo_available, read

_PAA = (".paa", ".pac")


def _info(paths) -> int:
    status = 0
    for path in paths:
        try:
            tex = read(path)
        except (OSError, PaaError) as e:
            print(f"{path}: {e}", file=sys.stderr)
            status = 1
            continue
        print(f"{path}: {tex.format.name} {tex.width}x{tex.height}, {len(tex.mipmaps)} mipmaps")
        for name, value in (("average colour", tex.average_color), ("max colour", tex.max_color)):
            if value is not None:
                print(f"  {name:15s} r {value[0]}  g {value[1]}  b {value[2]}  a {value[3]}")
        if "FLAG" in tex.tags:
            print(f"  {'alpha':15s} " + {1: "blended", 2: "on or off"}.get(tex.flags, str(tex.flags)))
        if tex.swizzle is not None:
            names = {v: k for k, v in __import__("paa.transform", fromlist=["x"]).SWIZZLE_CODES.items()}
            a, r, g, b = (names.get(c, str(c)) for c in tex.swizzle)
            print(f"  {'stored channels':15s} R={r}  G={g}  B={b}  A={a}")
        for m in tex.mipmaps:
            how = " (LZO)" if m.lzo else ""
            print(f"  {m.width:5d} x {m.height:<5d} {len(m.stored):9d} bytes{how}")
    return status


def _pillow():
    try:
        from PIL import Image
    except ImportError:
        raise PaaError("reading and writing other picture formats needs Pillow (pip install paa[pillow])") from None
    return Image


def _convert(args) -> int:
    src = Path(args.source)
    to_paa = src.suffix.lower() not in _PAA
    dst = Path(args.destination) if args.destination else src.with_suffix(".paa" if to_paa else ".png")
    if dst.suffix.lower() in _PAA:
        if src.suffix.lower() in _PAA:
            pixels = read(src).to_numpy()
        else:
            pixels = _pillow().open(src).convert("RGBA")
        tex = encode(pixels, dst.name, format=args.format, mipmaps=not args.no_mipmaps)
        tex.save(dst)
        hint = hint_for(dst.name)
        print(f"{dst}: {tex.format.name} {tex.width}x{tex.height}, {len(tex.mipmaps)} mipmaps"
              f" (rule {hint.name})" + ("" if lzo_available() or not tex.format.is_dxt else ", stored without LZO"))
    else:
        tex = read(src)
        _pillow().fromarray(tex.to_numpy(args.level, raw=args.raw), "RGBA").save(dst)
        print(f"{dst}: {tex.mipmaps[args.level].width}x{tex.mipmaps[args.level].height}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="paa", description="Look at and convert PAA textures.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("info", help="format, size, tags and mipmaps of textures")
    sp.add_argument("files", nargs="+")
    sp = sub.add_parser("convert", help="a picture to a texture, or a texture to a picture")
    sp.add_argument("source")
    sp.add_argument("destination", nargs="?", help="default: the source with .paa, or .png for a texture")
    sp.add_argument("--format", choices=[f.name for f in Format if f.name not in ("DXT2", "DXT4", "ARGB8888")],
                    help="texture format, instead of the one the file name's suffix gives")
    sp.add_argument("--no-mipmaps", action="store_true", help="store only the full-size level")
    sp.add_argument("--level", type=int, default=0, help="which mipmap to take from a texture (default 0)")
    sp.add_argument("--raw", action="store_true", help="take the stored channels as they are (no un-swizzle)")
    args = ap.parse_args(argv)
    try:
        return _info(args.files) if args.command == "info" else _convert(args)
    except (OSError, PaaError, ValueError, IndexError) as e:
        print(f"paa: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
