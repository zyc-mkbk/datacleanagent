import csv
import pytest

from scoring.score_joint_cells import score_split


def write(path, header, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(records)


def test_mimicraw_coordinate_spaces_and_distinct_truth_sources(tmp_path):
    d, c = tmp_path / "dirty/test", tmp_path / "clean/test"
    name = "icu/chartevents.csv"
    header = ["subject_id", "valuenum"]
    originals = [("p", "100"), ("q", "before"), ("r", "G"), ("s", "stable")]
    actual = [("p", "700"), ("p", "700"), ("q", "after"), ("r", "G"), ("s", "new")]
    for split, records in ((d, actual), (c, originals)):
        write(split / "keys.csv", ["hadm_id"], [["synthetic"]])
        write(split / "raw" / name, header, records)
    write(d / "mimic_native_error_log.csv",
          ["source_error_id", "split", "raw_file", "raw_row_index", "column", "raw_dirty_value",
           "repaired_value", "detection_mode", "also_had_injection"],
          [["native", "test", name, 0, "valuenum", "700.0", "120", "T2_impossible", "yes"]])
    write(d / "modification_log.csv", ["raw_file", "raw_row_index", "operation", "column", "clean_value",
                                       "dirty_value", "source_error_id"], [
          [name, 0, "duplicate", "(duplicate)", "", "(duplicate)", "copy"],
          [name, 1, "duplicate", "(row)", "", "(extra_row)", "projected"],
          [name, 2, "cell_update", "valuenum", "projected-other", "G", "projection"],
          [name, 3, "cell_update", "valuenum", "stable", "new", "inj"],
          [name, 0, "cell_update", "valuenum", "120", "700.0", "native"]])
    records = []
    repairs = {1: "120", 3: "before", 5: "stable"}
    for physical, values in enumerate(actual, 1):
        for col in header:
            new = repairs.get(physical) if col == "valuenum" else None
            flag = int(new is not None)
            records.append(["icu/chartevents", physical, col, flag, "agent_error" if flag else "agent_clean",
                            flag, flag, new or ""])
    evidence = tmp_path / "sealed.csv"
    write(evidence, ["table", "raw_row_index", "column", "prediction", "decision_source", "graph_prediction",
                     "repair_applied", "repaired_value"], records)
    out = score_split(d, c, evidence=evidence)
    assert out["total_observations"] == 10 and out["groups"]["all"]["effective_error_cells"] == 3
    assert out["groups"]["all"]["repair"]["f1"] == 1.0
    assert out["alignment"]["reconstructed_row_markers"] == 1
    assert out["alignment"]["added_row_cells"] == 2
    assert out["alignment"]["native_with_historical_injection"] == 1
    labels = out["source_positive_counts"]
    assert labels["native_with_historical_injection"]["correctly_repaired"] == 1
    assert labels["raw_difference_without_matching_cell_log"]["correctly_repaired"] == 1
    assert labels["modification_log_non_native_cell_update"]["positive_cells"] == 2
    assert labels["modification_log_non_native_cell_update"]["repair_recall_exact_string"] == 0.5
    path = d / "raw" / name
    path.write_text(path.read_text().replace("q,after", "different,after"))
    with pytest.raises(ValueError, match="row identity"):
        score_split(d, c, evidence=evidence)
