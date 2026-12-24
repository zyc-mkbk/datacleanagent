"""Local K29 event index. Only dictionary terms and allowlisted units cross the sandbox boundary."""

from functools import cached_property

import pandas as pd

if __package__:
    from .agent import digest, frozen_selection
    from .main import LABS, DICTIONARY, UNITS
else:
    from agent import digest, frozen_selection
    from main import LABS, DICTIONARY, UNITS


MIN_ADMISSIONS = 20
CONTEXT_LIMIT = 5
FIELDS = ["label", "fluid", "category"]


def read_columns(path, columns):
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)[columns]


class LabTable:
    """A local index, keyed by itemid, with no result values, patient IDs or reference labels."""

    view_names = ("labs.csv", "d_labitems.csv", "co_tests.csv")
    multi_table = False

    @classmethod
    def k29(cls, labs=LABS, dictionary=DICTIONARY):
        selection = frozen_selection()
        source = {"labs": digest(labs), "dictionary": digest(dictionary)}
        if source != selection["source_sha256"]:
            raise ValueError("输入与固定选样的来源不同，不能复用该批项目或发送陌生字典。")
        pilot = {x["project"]["item"]: x["itemid"] for x in selection["pilot"]}
        obj = cls(labs, dictionary, pilot)
        if len(obj.events) != selection["records"] or len(obj.catalog) != selection["items"]:
            raise ValueError("事件数或项目数与原始批次不符。")
        obj.source = source
        return obj

    def __init__(self, labs, dictionary, pilot):
        self.labs = labs
        self.dictionary = dictionary
        self.source = {}
        terms = read_columns(dictionary, ["itemid", *FIELDS]).set_index("itemid", verify_integrity=True)
        self.events = read_columns(labs, ["itemid", "valueuom"])
        if self.events.empty or self.events.itemid.eq("").any():
            raise ValueError("检验表为空或缺少 itemid。")
        self.events.valueuom = self.events.valueuom.str.strip()
        self.groups = self.events.groupby("itemid", sort=True)
        self.catalog = self.groups.size().rename("rows").to_frame().join(terms, validate="1:1")
        if self.catalog.isna().any().any() or self.catalog.label.str.strip().eq("").any():
            raise ValueError("检验字典缺少对应项目或项目名称。")
        if len(set(pilot.values())) != len(pilot) or set(pilot.values()) - set(self.catalog.index):
            raise ValueError("试验项目缺失或重复。")
        self.pilot = tuple(pilot)
        rest = self.catalog.index.difference(list(pilot.values())).sort_values()
        self.keys = {**pilot, **{f"L{i:04d}": v for i, v in enumerate(rest, 1)}}
        if len(self.keys) != len(self.catalog):
            raise ValueError("代理编号重复。")

    def source_paths(self):
        return {"labs": self.labs, "dictionary": self.dictionary}

    def verify_sources(self):
        if self.source and self.source != {k: digest(p) for k, p in self.source_paths().items()}:
            raise ValueError("本次运行中源文件发生变化。")

    def project(self, key):
        """The initial message has no unit, precomputed context, real ID or counts."""
        return dict(item=key, **self.catalog.loc[self.keys[key], FIELDS].to_dict())

    def units(self, key):
        observed = self.groups.get_group(self.keys[key]).valueuom.unique()
        return sorted({u if u in UNITS or not u else "[unknown]" for u in observed})

    @cached_property
    def coindex(self):
        # This table stays on the host. Open it only if the Agent requests co-observations.
        e = read_columns(self.labs, ["hadm_id", "charttime", "itemid"])
        e.hadm_id = e.hadm_id.str.replace(r"\.0$", "", regex=True)
        e.charttime = pd.to_datetime(e.charttime, errors="coerce", format="mixed")
        e = e[e.hadm_id.str.fullmatch("[1-9][0-9]*") & e.charttime.notna()].drop_duplicates()
        e["event"] = e.groupby(["hadm_id", "charttime"], sort=False).ngroup()
        e = e[["event", "hadm_id", "itemid"]]
        return e, e.groupby("itemid", sort=False).indices

    def cotests(self, key):
        """Only common terms. One vote per admission. Coincidence is not specimen identity."""
        target = self.keys[key]
        e, groups = self.coindex
        if target not in groups:
            return []
        times = e.iloc[groups[target]].event
        related = e.loc[e.event.isin(times) & e.itemid.ne(target), ["hadm_id", "itemid"]]
        counts = related.drop_duplicates().groupby("itemid").size()
        ids = counts[counts.ge(MIN_ADMISSIONS)].sort_values(ascending=False, kind="stable").index
        return self.catalog.loc[ids, FIELDS].drop_duplicates().head(CONTEXT_LIMIT).to_dict("records")

    def read(self, key, view):
        """Three closed, read-only projections. No user SQL, row predicates or paths."""
        if view == "labs.csv":
            return [{"valueuom": u} for u in self.units(key)]
        if view == "d_labitems.csv":
            label = self.project(key)["label"]
            items = self.catalog[self.catalog.label.eq(label)][FIELDS].copy()
            items["target"] = items.index == self.keys[key]
            return items.drop_duplicates().to_dict("records")
        if view == "co_tests.csv":
            return self.cotests(key)
        raise ValueError("unknown table")
