"""Collision-safe object replacement for generating the LIBERO-PRO object suite (L4/X2, tools/cluster/build_liberopro.sbatch).

Upstream ObjectReplacePerturbator (LIBERO-PRO eafdb80, perturbation.py) applies ``str.replace`` once per mapping, in
order. That rewrites substrings of other identifiers and of names it has just produced: in LIVING_ROOM_SCENE5,
white_yellow_mug -> white_porcelain_mug followed by porcelain_mug -> white_porcelain_mug yields the unknown object
white_white_porcelain_mug, and even a correct simultaneous replacement would give both mugs the same name.

Here a replacement:
  * matches whole identifiers only: an object type, or an instance name ``<type>_<digits>...``;
  * runs simultaneously (one regex pass), outside the ``(:language ...)`` block, which upstream also keeps;
  * is skipped when its target is shared with another mapping or already present in the scene (it would merge two
    objects into one name).
The random choice of the mapping stays upstream's (same seed, same order); only how the mapping is applied changes.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

_ID = r"A-Za-z0-9_"


def _pattern(name: str) -> str:
    return rf"(?<![{_ID}]){re.escape(name)}(?=_\d|[^{_ID}]|$)"


def _split_language(text: str) -> Tuple[str, str, str]:
    m = re.search(r"\(:language\b.*?\)", text, flags=re.S)
    return (text[: m.start()], text[m.start() : m.end()], text[m.end() :]) if m else (text, "", "")


def replace_objects(text: str, mapping: Dict[str, str]) -> Tuple[str, Dict[str, str], List[str]]:
    """Apply ``mapping`` (old object type -> new type) to a BDDL problem. Returns (new text, applied, skipped)."""
    prefix, language, suffix = _split_language(text)
    body = prefix + "\0" + suffix
    targets = list(mapping.values())
    applied, skipped = {}, []
    for old, new in mapping.items():
        if old == new or targets.count(new) > 1 or re.search(_pattern(new), body):
            skipped.append(old)
        elif re.search(_pattern(old), body):
            applied[old] = new
        else:
            skipped.append(old)
    if applied:
        alt = "|".join(_pattern(o) for o in sorted(applied, key=len, reverse=True))
        body = re.sub(alt, lambda m: applied[m.group(0)], body)
    prefix, suffix = body.split("\0", 1)
    return prefix + language + suffix, applied, skipped
