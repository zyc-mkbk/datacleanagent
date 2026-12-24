"""Locations and fixed checksums only. Importing this module does not open any table."""

from pathlib import Path

LABS = Path.home() / "Downloads/ceshi1/K29/1.6pct_我们的agent_pi+val_mimicraw/实验1/结果包/labs.csv"
DICTIONARY = Path.home() / "PycharmProjects/MIMIC-IV-Data-Pipeline-main/mimiciv/3.1/hosp/d_labitems.csv.gz"
NOTES = "multimodal/notes.csv"
PINS = Path(__file__).with_name("k29_context_sha256.json")
