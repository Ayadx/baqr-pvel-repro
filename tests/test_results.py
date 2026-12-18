"""Consistency checks for all nine configurations reported in the manuscript."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reference"
NAMES = {
    "baseline", "clean_control", "plain_baqr", "entropy_baqr", "bce_top50",
    "generic_hnm", "el_hnm", "el_hnm_baqr", "reduced_el_hnm",
}
EXPECTED_PAIRS = {
    "clean_control_vs_plain_baqr",
    "plain_baqr_vs_bce_top50",
    "baseline_vs_generic_hnm",
    "generic_hnm_vs_el_hnm",
    "generic_hnm_vs_reduced_el_hnm",
    "el_hnm_vs_el_hnm_baqr",
}


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def manuscript_rows():
    with (ROOT / "manuscript_results.csv").open(newline="", encoding="utf-8") as f:
        return {row["model"]: row for row in csv.DictReader(f)}


def test_results_match_nine_model_reference():
    rows = manuscript_rows()
    expected = read_json("expected_results.json")["models"]
    assert set(rows) == set(expected) == NAMES
    for model in NAMES:
        for key in ("good_alarms", "good_boxes", "tp", "fn", "fp_defect"):
            assert int(rows[model][key]) == expected[model][key]
        assert expected[model]["tp"] + expected[model]["fn"] == 3550


def test_native_ap_matches_manuscript_table():
    rows = manuscript_rows()
    ap = read_json("native_coco_ap.json")["models"]
    assert set(ap) == NAMES
    for model in NAMES:
        for key in ("AP", "AP50", "AP75"):
            assert float(rows[model][key]) == ap[model][key]
    aps = [ap[m]["AP"] for m in NAMES]
    assert round(max(aps) - min(aps), 3) == 0.048


def test_crack_counts_and_precommitted_contrasts():
    r = manuscript_rows()
    assert {name: int(r[name]["matched_cracks"]) for name in NAMES} == {
        "baseline": 228,
        "clean_control": 241,
        "plain_baqr": 235,
        "entropy_baqr": 225,
        "bce_top50": 211,
        "generic_hnm": 175,
        "el_hnm": 177,
        "el_hnm_baqr": 159,
        "reduced_el_hnm": 181,
    }
    # Precommitted contrast 1: Plain BAQR vs Clean control
    assert int(r["clean_control"]["good_alarms"]) - int(r["plain_baqr"]["good_alarms"]) == 27
    assert int(r["clean_control"]["tp"]) - int(r["plain_baqr"]["tp"]) == 12
    assert int(r["clean_control"]["matched_cracks"]) - int(r["plain_baqr"]["matched_cracks"]) == 6
    # Precommitted contrast 2: Generic HNM vs Baseline
    assert int(r["baseline"]["good_alarms"]) - int(r["generic_hnm"]["good_alarms"]) == 273
    assert int(r["baseline"]["tp"]) - int(r["generic_hnm"]["tp"]) == 150
    assert int(r["baseline"]["matched_cracks"]) - int(r["generic_hnm"]["matched_cracks"]) == 53
    # Full 9-model alarm span: Baseline (282/500 = 56.4%) to EL-HNM (7/500 = 1.4%) = 55.0 pp
    alarms = [int(r[m]["good_alarms"]) for m in NAMES]
    assert max(alarms) - min(alarms) == 275
    # Verify all 6 paired tables exist
    pairs = read_json("expected_results.json")["pairs"]
    assert set(pairs) == EXPECTED_PAIRS
    assert pairs["clean_control_vs_plain_baqr"]["good_images"] == {
        "both": 93, "comparator_only": 10, "neither": 360, "reference_only": 37,
    }
    assert pairs["baseline_vs_generic_hnm"]["good_images"] == {
        "both": 9, "comparator_only": 0, "neither": 218, "reference_only": 273,
    }


def test_model_fingerprints_are_well_formed():
    models = read_json("checkpoints.json")
    assert models["version"] == "2.0.0"
    assert models["doi"] == "10.5281/zenodo.25399019"
    assert models["previous_version_doi"] == "10.5281/zenodo.24160247"
    assert models["concept_doi"] == "10.5281/zenodo.24160246"
    assert set(models["models"]) == NAMES
    flagged = {m for m, item in models["models"].items() if item["parity_status"] == "flagged"}
    assert flagged == {"entropy_baqr", "el_hnm_baqr"}
    for item in models["models"].values():
        assert len(item["sha256"]) == 64
        assert item["epoch"] > 0
        assert item["size_bytes"] == 4386538021
        assert item["schedule"] in {"1-stage", "2-stage"}
