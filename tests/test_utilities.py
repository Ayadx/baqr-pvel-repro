"""Tests of utility code without accessing Zenodo or checkpoint data."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_checkpoint_sha_works_on_synthetic_blob(tmp_path):
    mod = module("ckpt", "scripts/verify_checkpoint_files.py")
    p = tmp_path / "synthetic.bin"
    p.write_bytes(b"BAQR synthetic test only")
    assert mod.sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()


def test_zenodo_file_metadata_shapes_and_defaults():
    mod = module("zenodo", "scripts/verify_zenodo_record.py")
    assert mod.DEFAULT_RECORD_ID == "25401298"
    assert mod.DEFAULT_DOI == "10.5281/zenodo.25401298"
    assert mod.DEFAULT_EXPECTED_FILES == 12
    assert mod.record_doi({"doi": "10.5281/zenodo.25401298"}) == "10.5281/zenodo.25401298"
    assert mod.record_doi({"pids": {"doi": {"identifier": "10.5281/zenodo.25401298"}}}) == "10.5281/zenodo.25401298"
    assert mod.record_resource_type({"metadata": {"resource_type": {"id": "model"}}}) == "model"
    assert mod.record_resource_type({"metadata": {"resource_type": {"type": "figure"}}}) == "figure"
    item = {"key": "model.pth", "size": 100}
    assert mod.get_record_files({"files": [item]}) == [item]
    assert mod.get_record_files({"files": {"entries": {"model.pth": item}}}) == [item]


def test_zenodo_verifier_rejects_figure_resource_type(tmp_path, monkeypatch):
    mod = module("zenodo", "scripts/verify_zenodo_record.py")
    rec_path = tmp_path / "bad_record.json"
    rec_path.write_text(json.dumps({
        "doi": "10.5281/zenodo.25401298",
        "metadata": {"title": "Test", "resource_type": {"type": "figure"}},
        "files": [{"key": f"f{i}", "size": 1} for i in range(12)],
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["verify_zenodo_record.py", "--record-json", str(rec_path)])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 4


def test_zenodo_verifier_accepts_model_record_with_12_files(tmp_path, monkeypatch):
    mod = module("zenodo", "scripts/verify_zenodo_record.py")
    rec_path = tmp_path / "good_record.json"
    rec_path.write_text(json.dumps({
        "doi": "10.5281/zenodo.25401298",
        "metadata": {"title": "BAQR v2.0.1", "resource_type": {"id": "model"}},
        "files": [{"key": f"f{i}", "size": 1} for i in range(12)],
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["verify_zenodo_record.py", "--record-json", str(rec_path)])
    mod.main()
