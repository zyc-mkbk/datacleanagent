"""Selected upstream Dedupe v3.0.3 predicates. See DEDUPE-SOURCE.md and DEDUPE-LICENSE."""

import re
from typing import FrozenSet

words = re.compile(r"[\w']+").findall


def tokenFieldPredicate(field: str) -> FrozenSet[str]:
    """returns the tokens"""
    return frozenset(words(field))


def fingerprint(field: str) -> FrozenSet[str]:
    return frozenset(("".join(sorted(field.split())),))
