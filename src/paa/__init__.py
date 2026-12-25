"""PAA textures of Bohemia Interactive's games: read, write, convert.

    import paa

    tex = paa.read("rock_co.paa")
    tex.format, tex.size, len(tex.mipmaps)
    pixels = tex.to_numpy()                 # (H, W, 4) uint8 RGBA

    paa.write("grass_co.paa", pixels)       # the suffix picks the conversion, as the game's tools do

With Pillow installed, ``import paa.pillow`` makes ``Image.open("x.paa")`` and
``image.save("x.paa")`` work.
"""
from .codec import Format, PaaError
from .file import Mipmap, Paa, read
from .hints import DEFAULT, HINTS, Hint, hint_for
from .writer import as_rgba, encode, lzo_available, write

__version__ = "0.0.1"

__all__ = ["Paa", "Mipmap", "Format", "PaaError", "read", "write", "encode", "as_rgba", "Hint", "HINTS",
           "DEFAULT", "hint_for", "lzo_available", "__version__"]
