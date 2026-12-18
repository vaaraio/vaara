# SPDX-FileCopyrightText: 2026 Henri Sirkkavaara
# SPDX-License-Identifier: AGPL-3.0-or-later
"""JSON reading for verifiers: one document, one meaning.

A member repeated in one object reads as its last value to Python's
``json.loads`` and as its first to a first-wins parser, so the same bytes
can verify as one thing here and be read as another by the party relying on
them. A verifier refuses such a document instead of picking a winner.

``vaara trail verify`` has its own reader with the same rule plus refusals
for NaN and Infinity (``audit/verify.py`` ``_loads``); this module is the
rule for the other verifiers' entry points.
"""

from __future__ import annotations

import json
from typing import Any, Union


class DuplicateMember(ValueError):
    """An object in the document names one member twice."""


def _refuse_repeats(pairs: list[tuple[str, Any]]) -> dict:
    seen: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            raise DuplicateMember(f'duplicate member "{key}"')
        seen.add(key)
    return dict(pairs)


def loads_strict(raw: Union[str, bytes]) -> Any:
    """``json.loads`` that raises ``DuplicateMember`` on a repeated member, at any depth."""
    return json.loads(raw, object_pairs_hook=_refuse_repeats)
