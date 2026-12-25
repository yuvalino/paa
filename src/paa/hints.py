"""How a texture's file name decides its conversion: the suffix rules of DayZ's ``TexConvert.cfg``.

``hint_for("rock_nohq.paa")`` gives the rule for a name; the first rule whose pattern matches
wins, and a name no rule matches gets :data:`DEFAULT`.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, replace
from pathlib import PureWindowsPath

from .transform import SWIZZLE_CODES

__all__ = ["Hint", "DEFAULT", "HINTS", "hint_for"]


@dataclass(frozen=True)
class Hint:
    #: file-name pattern (``*`` and ``?``, case-insensitive)
    name: str = "*"
    #: ``"DXT1"`` ... ``"AI88"``, or ``None`` to choose from the picture's alpha
    format: str | None = None
    #: without a ``format``: allow DXT (else 16-bit formats are used)
    enable_dxt: bool = True
    #: average in linear light (colour textures)
    dyn_range: bool = True
    #: a picture of one single colour is stored 4x4, and a DXT5 without alpha becomes DXT1
    autoreduce: bool = False
    #: per-level filter, a name of :data:`paa.transform.FILTERS`
    mipmap_filter: str = "default"
    #: ``"eye"``, ``"distance"`` or ``"distancexy"``
    error_metrics: str = "eye"
    #: what stored A, R, G, B hold, as keys of :data:`paa.transform.SWIZZLE_CODES`
    swizzle: tuple[str, str, str, str] = ("A", "R", "G", "B")
    #: larger pictures are halved until they fit
    limit_size: int = 4096
    #: write the swizzle into the file's ``SWIZ`` tag
    virtual_swizzle: bool = True

    @property
    def swizzle_codes(self) -> tuple[int, int, int, int]:
        return tuple(SWIZZLE_CODES[c.upper()] for c in self.swizzle)

    def matches(self, filename: str) -> bool:
        return fnmatch.fnmatchcase(PureWindowsPath(filename).name.lower(), self.name.lower())


#: The rule for a name that matches nothing.
DEFAULT = Hint()

_N = "normalizenormalmap"
_detail = Hint("*_detail.*", "DXT1", dyn_range=False, mipmap_filter="fadeout", swizzle=("1", "A", "A", "A"))
_normalmap = Hint("*_normalmap.*", dyn_range=False, mipmap_filter=_N + "alpha", error_metrics="distance")
_normalmap_hq = Hint("*_nohq.*", "DXT5", dyn_range=False, mipmap_filter=_N + "alpha", error_metrics="distance",
                     swizzle=("1-R", "1-A", "G", "B"))
_normalmap_fade = Hint("*_nof.*", dyn_range=False, mipmap_filter=_N + "fade", error_metrics="distance")
_normalmap_spec = Hint("*_ns.*", dyn_range=False, mipmap_filter=_N, error_metrics="distance")

#: The rules, in the order they are tried.
HINTS: tuple[Hint, ...] = (
    Hint("*_8888.*", "ARGB1555"),
    Hint("*_co.*", "DXT1"),
    Hint("*_raw.*", "ARGB1555", dyn_range=False),
    Hint("*_ca.*", "DXT5"),
    Hint("*_cat.*", "DXT5", mipmap_filter="alphanoise"),
    Hint("*_sky.*", "DXT5", dyn_range=False, swizzle=("1-G", "R", "1-A", "B")),
    _detail,
    Hint("*_cdt.*", "DXT1", dyn_range=False, mipmap_filter="fadeout"),
    Hint("*_lco.*", "DXT1", dyn_range=False, autoreduce=True),
    Hint("*_mco.*", "DXT1", dyn_range=False, autoreduce=True),
    Hint("*_draftlco.*", enable_dxt=False, dyn_range=False),
    Hint("*_lca.*", "DXT5", dyn_range=False),
    Hint("*_mask.*", "DXT1", dyn_range=False, autoreduce=True),
    Hint("*_pr.*", "DXT5", dyn_range=False, autoreduce=True),
    Hint("*_ads.*", "DXT1", dyn_range=False, error_metrics="distance", swizzle=("1", "1", "G", "B")),
    Hint("*_adshq.*", "DXT5", dyn_range=False, error_metrics="distance", swizzle=("G", "0", "B", "0")),
    Hint("*_dtsmdi.*", "DXT1", dyn_range=False, error_metrics="distance", swizzle=("1", "R", "G", "B")),
    Hint("*_mc.*", "DXT5", dyn_range=False),
    Hint("*_as.*", "DXT1", dyn_range=False, swizzle=("1", "1", "G", "1")),
    Hint("*_sm.*", "DXT1", dyn_range=False, swizzle=("1", "R", "G", "B")),
    Hint("*_smdi.*", "DXT1", dyn_range=False, swizzle=("1", "1", "G", "B")),
    replace(_detail, name="*_dt.*"),
    _normalmap,
    replace(_normalmap, name="*_no.*", format="DXT1", swizzle=("1", "R", "G", "B")),
    replace(_normalmap, name="*_noex.*", enable_dxt=False),
    Hint("*_non.*", "DXT5", dyn_range=False, mipmap_filter=_N + "noise", error_metrics="distance"),
    _normalmap_hq,
    Hint("*_novhq.*", "DXT5", dyn_range=False, mipmap_filter=_N + "alpha", error_metrics="distance",
         swizzle=("1-R", "1", "G", "1")),
    replace(_normalmap_hq, name="*_nofhq.*", mipmap_filter=_N + "fade"),
    _normalmap_fade,
    replace(_normalmap_fade, name="*_nofex.*", enable_dxt=False),
    _normalmap_spec,
    Hint("*_nopx.*", "DXT5", dyn_range=False, mipmap_filter=_N, error_metrics="distance",
         swizzle=("1-R", "A", "G", "B")),
    replace(_normalmap_spec, name="*_nsex.*", enable_dxt=False),
    replace(_normalmap_hq, name="*_nshq.*"),
    Hint("*_gs.*", "AI88"),
    Hint("*_can.*", "DXT5", mipmap_filter="addalphanoise", error_metrics="distance"),
    Hint("*_4444.*", "ARGB4444", dyn_range=False),
    Hint("*_1555.*", "ARGB1555", dyn_range=False),
    Hint("*_88.*", "AI88", dyn_range=False),
    Hint("*_dxt1.*", "DXT1", dyn_range=False),
    Hint("*_dxt5.*", "DXT5", dyn_range=False),
)


def hint_for(filename, hints=HINTS) -> Hint:
    """The rule for a file name (only its last part is looked at)."""
    name = str(filename)
    for h in hints:
        if h.matches(name):
            return h
    return DEFAULT
