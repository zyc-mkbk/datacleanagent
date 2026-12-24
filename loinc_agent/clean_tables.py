"""K29 post-cleaning context. Only aggregate, item-scoped views leave this module."""

import json
import re

import pandas as pd

if __package__:
    from .lab_table import LabTable, LABS, DICTIONARY, UNITS, MIN_ADMISSIONS, CONTEXT_LIMIT, read_columns
else:
    from lab_table import LabTable, LABS, DICTIONARY, UNITS, MIN_ADMISSIONS, CONTEXT_LIMIT, read_columns


from lib.terminology.k29 import NOTES, PINS

ADMISSION = ["subject_id", "hadm_id"]
STAY = [*ADMISSION, "stay_id"]
MEASURE = ["charttime", "itemid", "valuenum", "valueuom"]
CHART = "icu/chartevents.csv"
ICU_DICT = "d_items.csv"
CONTEXT = {
    "admissions.csv": "in_admission",
    "cohort.csv": "cohort_encounter",
    "demographics.csv": "person_linked",
    "diagnoses.csv": "diagnosis_recorded",
    "procedures.csv": "procedure_recorded",
    "medications.csv": "in_medication_interval",
    "icu/icustays.csv": "in_icu_stay",
    "icu/inputevents.csv": "in_input_interval",
    "icu/outputevents.csv": "output_same_hour",
    NOTES: "note_in_encounter",
}
CLEANED = ("labs.csv", CHART, *CONTEXT)
METHODS = ("dipstick", "automated count", "manual count", "microscopy", "immunoassay",
           "flow cytometry", "co-oximetry", "mass spectrometry", "colorimetry")


def identifiers(df, columns):
    """Reject missing or malformed identifiers before joins, including empty-to-empty matches."""
    for col in columns:
        values = df[col].str.strip().str.replace(r"\.0$", "", regex=True)
        valid = values.str.fullmatch(r"[1-9][0-9]{0,17}", na=False)
        df = df.loc[valid].copy()
        df[col] = values.loc[valid].astype("int64")
    return df


def times(values):
    return pd.to_datetime(values, errors="coerce", format="mixed")


def measurements(frame, keys):
    frame = identifiers(frame, keys)
    frame["charttime"] = times(frame.charttime)
    frame["valuenum"] = pd.to_numeric(frame.valuenum, errors="coerce")
    frame["valueuom"] = frame.valueuom.str.strip()
    return frame[frame.charttime.notna()]


def during(events, periods, keys, start, stop):
    """Union of overlapping intervals without a patient-by-event Cartesian product."""
    spans = periods[keys + [start, stop]].copy()
    spans[start], spans[stop] = times(spans[start]), times(spans[stop])
    spans = spans[spans[start].le(spans[stop])].sort_values(start)
    spans[stop] = spans.groupby(keys, sort=False)[stop].cummax()
    joined = pd.merge_asof(events.sort_values("charttime"), spans, by=keys,
                           left_on="charttime", right_on=start)
    return joined.loc[joined.charttime.le(joined[stop]), events.columns]


def supported(frame, fields):
    """No subject, encounter, raw value, date or frequency is exposed to the script."""
    counts = frame.groupby(fields, sort=True)[ADMISSION].nunique()
    return counts[counts.min(axis=1).ge(MIN_ADMISSIONS)].sort_values(
        "hadm_id", ascending=False, kind="stable").reset_index()[fields]


def context_rows(frame, relation):
    rows = {item: [{"relation": relation, "units": []}]
            for item in supported(frame, ["itemid"]).itemid}
    valid = frame.loc[frame.valueuom.isin(UNITS - {"N/A"})]
    for item, unit in supported(valid, ["itemid", "valueuom"]).itertuples(index=False, name=None):
        rows[item][0]["units"].append(unit)
    return rows


def note_methods(notes, targets, catalog, selected):
    """Only explicit test/method phrases, never arbitrary text or patient-level excerpts."""
    related = catalog.label.str.casefold().isin(catalog.loc[list(selected), "label"].str.casefold())
    names = targets.loc[targets.itemid.isin(catalog.index[related]), [*ADMISSION, "itemid"]]
    names = names.drop_duplicates().join(catalog.label, on="itemid")
    names["label"] = names.label.str.casefold()
    # When several local items have this name in the encounter, don't assign a note to any.
    names = names.drop_duplicates([*ADMISSION, "label"], keep=False)
    names = names[names.itemid.isin(selected)]
    if names.empty:
        return {}
    labels = "|".join(map(re.escape, sorted(names.label.unique(), key=len, reverse=True)))
    methods = "|".join(map(re.escape, METHODS))
    pattern = re.compile(rf"(?<!\w)({labels})[ \t]+(?:by[ \t]+|via[ \t]+|\()({methods})\b", re.I)
    match = notes.text.str.extractall(pattern).rename(columns={0: "label", 1: "method"})
    match.index = match.index.get_level_values(0)
    match["label"] = match.label.str.casefold()
    match["method"] = match.method.str.casefold()
    linked = match[match.method.isin(METHODS)].join(notes[ADMISSION]).merge(
        names, on=[*ADMISSION, "label"], validate="many_to_one")
    hits = supported(linked, ["itemid", "method"])
    return hits.groupby("itemid").method.agg(list).to_dict()


def matchable(frame):
    # Require nonempty equal units and finite values. Avoid assigning one value to two tests.
    frame = frame[frame.valuenum.abs().lt(float("inf")) &
                  frame.valueuom.str.casefold().isin({u.casefold() for u in UNITS - {"N/A"}})].copy()
    frame["valueuom"] = frame.valueuom.str.casefold()
    identity = [*STAY, "charttime", "valuenum", "valueuom"]
    return frame[identity + ["itemid"]].drop_duplicates().drop_duplicates(identity, keep=False)


class CleanTables(LabTable):
    """Build once on the host. Agent scripts choose which views to consult per item."""

    view_names = (*LabTable.view_names, CHART, ICU_DICT, *CONTEXT)
    multi_table = True

    def source_paths(self):
        return {**super().source_paths(),
                **{name: self.labs.parent / name for name in CLEANED if name != "labs.csv"},
                ICU_DICT: self.dictionary.parent.parent / "icu/d_items.csv.gz"}

    @classmethod
    def k29(cls, labs=LABS, dictionary=DICTIONARY):
        data = super().k29(labs, dictionary)
        if {p.relative_to(labs.parent).as_posix() for p in labs.parent.rglob("*.csv")} != set(CLEANED):
            raise ValueError("结果包与 K29 的 12 张清洗表不符，需核对来源。")
        pins = json.loads(PINS.read_text())
        data.source.update(pins)
        data.verify_sources()
        return data

    def chart_rows(self, icu, paths, selected):
        dictionary = read_columns(paths[ICU_DICT], ["itemid", "linksto", "label", "category"])
        terms = dictionary.loc[dictionary.linksto.eq("chartevents") & dictionary.category.eq("Labs")]
        terms = terms.set_index("itemid", verify_integrity=True)
        labs = matchable(icu)
        labs = labs[labs.itemid.isin(selected)]
        labels, definitions = {}, {}
        if labs.empty:
            return labels, definitions
        cols = [*STAY, *MEASURE]
        parts = []
        for chunk in pd.read_csv(paths[CHART], usecols=cols, dtype=str, keep_default_na=False,
                                 chunksize=250_000):
            subset = chunk[chunk.itemid.isin(terms.index)]
            if not subset.empty:
                part = measurements(subset, STAY)
                parts.append(part[part.stay_id.isin(labs.stay_id)])
        if not parts:
            return labels, definitions
        chart = matchable(pd.concat(parts, ignore_index=True)).rename(columns={"itemid": "icu_id"})
        shared = labs.merge(chart, on=[*STAY, "charttime", "valuenum", "valueuom"], validate="1:1")
        hits = shared.join(terms[["label", "category"]], on="icu_id")
        for item, label, category in supported(hits, ["itemid", "label", "category"]).itertuples(
                index=False, name=None):
            if len(labels.get(item, [])) < CONTEXT_LIMIT:
                labels.setdefault(item, []).append({"label": label})
                definitions.setdefault(item, []).append({"label": label, "category": category})
        return labels, definitions

    def prepare(self, keys):
        paths = self.source_paths()
        selected = {self.keys[k] for k in keys}
        # Include other local items in collision checks, even when running one target alone.
        all_events = measurements(read_columns(self.labs, [*ADMISSION, *MEASURE]), ADMISSION)
        events = all_events[all_events.itemid.isin(selected)]
        all_names = all_events[[*ADMISSION, "itemid"]].drop_duplicates()
        views = {}

        def load(name, fields=(), on=ADMISSION):
            return identifiers(read_columns(paths[name], [*on, *fields]), on)

        def record(name, linked):
            views[name] = context_rows(linked, CONTEXT[name])

        admit = load("admissions.csv", ["admittime", "dischtime"])
        inpatient = during(events, admit, ADMISSION, "admittime", "dischtime")
        record("admissions.csv", inpatient)
        people = load("demographics.csv", on=["subject_id"])
        record("demographics.csv", events[events.subject_id.isin(people.subject_id)])
        for name in ("cohort.csv", "diagnoses.csv", "procedures.csv"):
            record(name, events.merge(load(name).drop_duplicates(), on=ADMISSION, validate="m:1"))
        meds = load("medications.csv", ["starttime", "stoptime"])
        record("medications.csv", during(inpatient, meds, ADMISSION, "starttime", "stoptime"))
        notes = load(NOTES, ["text"])
        record(NOTES, events.merge(notes[ADMISSION].drop_duplicates(), on=ADMISSION, validate="m:1"))
        for item, methods in note_methods(notes, all_names, self.catalog, selected).items():
            views[NOTES][item][0]["method_terms"] = methods
        del notes, all_names

        stays = load("icu/icustays.csv", ["intime", "outtime"], STAY)
        admitted_keys = inpatient[[*ADMISSION, "charttime"]].drop_duplicates()
        attended = all_events.merge(admitted_keys, on=[*ADMISSION, "charttime"], validate="m:1")
        del all_events
        attended = attended.merge(stays, on=ADMISSION)
        icu = attended.loc[attended.charttime.between(times(attended.intime), times(attended.outtime)),
                           [*STAY, *MEASURE]].drop_duplicates()
        icu = icu.drop_duplicates([*ADMISSION, *MEASURE], keep=False)
        del attended
        views[CHART], views[ICU_DICT] = self.chart_rows(icu, paths, selected)
        icu = icu[icu.itemid.isin(selected)]
        record("icu/icustays.csv", icu)
        inputs = load("icu/inputevents.csv", ["starttime", "endtime"], STAY)
        record("icu/inputevents.csv", during(icu, inputs, STAY, "starttime", "endtime"))
        outputs = load("icu/outputevents.csv", ["charttime"], STAY)
        outputs["hour"] = times(outputs.pop("charttime")).dt.floor("h")
        record("icu/outputevents.csv", icu.assign(hour=icu.charttime.dt.floor("h")).merge(
            outputs.drop_duplicates(), on=[*STAY, "hour"], validate="m:1"))
        self.verify_sources()
        self.prepared = selected
        self.context = views

    def read(self, key, view):
        if view not in self.view_names or self.keys[key] not in getattr(self, "prepared", ()):
            raise ValueError("unavailable table or item")
        if view in LabTable.view_names:
            return super().read(key, view)
        return self.context[view].get(self.keys[key], [])
