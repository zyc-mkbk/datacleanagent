"""Host contracts for the graph runs, shared by Val, preflight and reporting."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cohort:
    label: str
    split_key: str
    targets: int
    raw_tables: int
    parallel: bool = False


_COHORTS = {
    "k29": Cohort("K29", "hadm_id", 12, 28),
    "icu5000": Cohort("ICU5000", "stay_id", 13, 28),
    "i48": Cohort("I48", "subject_id", 13, 27, parallel=True),
    "n18": Cohort("N18", "subject_id", 18, 34, parallel=True),
}

GRAPH_PROFILES = {f"{name}-{tier}": cohort for name, cohort in _COHORTS.items()
                  for tier in ("1p6", "4p7")}


def graph_profile(name: str) -> Cohort | None:
    """Only empty profile names are eligible for the generic harness."""
    if name == "":
        return None
    if not isinstance(name, str) or name not in GRAPH_PROFILES:
        raise ValueError("unknown graph benchmark profile")
    return GRAPH_PROFILES[name]
