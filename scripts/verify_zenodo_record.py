#!/usr/bin/env python3
"""Inspect Zenodo checkpoint-record metadata without downloading model weights."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_DOI = "10.5281/zenodo.25401298"
DEFAULT_RECORD_ID = "25401298"
DEFAULT_EXPECTED_FILES = 12


def get_record_files(record):
    f = record.get("files", [])
    if isinstance(f, dict):
        f = f.get("entries", [])
    if isinstance(f, dict):
        return list(f.values())
    return list(f)


def record_doi(record):
    identifier = record.get("doi")
    if identifier:
        return str(identifier).lower()
    pids = record.get("pids") or {}
    return str((pids.get("doi") or {}).get("identifier", "")).lower()


def record_resource_type(record):
    rt = (record.get("metadata") or {}).get("resource_type")
    if isinstance(rt, dict):
        val = rt.get("id") or rt.get("type") or rt.get("title") or ""
        return str(val).strip().lower()
    return str(rt or "").strip().lower()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record-id", default=DEFAULT_RECORD_ID)
    p.add_argument("--doi", default=DEFAULT_DOI)
    p.add_argument("--expected-files", type=int, default=DEFAULT_EXPECTED_FILES,
                   help="Expected file count in the v2.0.1 release (9 .pth + 3 companion files = 12; 0 disables check)")
    p.add_argument("--record-json", type=Path, help="Offline metadata JSON, if Zenodo is inaccessible")
    args = p.parse_args()
    if args.record_json:
        record = json.loads(args.record_json.read_text(encoding="utf-8"))
    else:
        url = "https://zenodo.org/api/records/" + args.record_id
        req = Request(url, headers={"User-Agent": "BAQR-repro/2.0.1 (metadata check)"})
        try:
            with urlopen(req, timeout=20) as response:
                record = json.load(response)
        except (HTTPError, URLError, TimeoutError) as exc:
            p.exit(2, f"Zenodo record cannot be verified at present: {exc}\n"
                      "A draft or pre-published DOI may not yet be publicly accessible.\n")
    observed = record_doi(record)
    if observed != args.doi.lower():
        p.exit(1, f"DOI mismatch: expected {args.doi!r}, observed {observed!r}\n")
    rtype = record_resource_type(record)
    if rtype == "figure":
        p.exit(4, "Invalid Zenodo resource_type: 'figure' (expected 'model').\n")
    files = get_record_files(record)
    print("DOI record metadata verified:", observed)
    print("Resource type:", rtype or "[unspecified]")
    print("Title:", (record.get("metadata") or {}).get("title", "[unknown]"))
    print("Number of files listed:", len(files))
    for entry in files:
        print(" -", entry.get("key") or entry.get("filename") or entry.get("name", "[unnamed]"),
              "| bytes", entry.get("size") or entry.get("filesize", "unknown"),
              "|", entry.get("checksum", "checksum unavailable"))
    print("IMPORTANT: metadata listing is not a SHA-256 check of checkpoint bytes.")
    print("Compare downloaded checkpoint files with reference/checkpoints.json.")
    if not files:
        p.exit(3, "Record has no listed files accessible in the metadata.\n")
    if args.expected_files > 0 and len(files) != args.expected_files:
        p.exit(3, f"File count mismatch: expected {args.expected_files}, observed {len(files)}.\n")


if __name__ == "__main__":
    main()
