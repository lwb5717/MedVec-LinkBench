#!/usr/bin/env python3
"""Sealed Holdout Guard (S0).

Usage in EVERY future data-loading script (Track B, Track E, exploratory extensions):
    import sys
    sys.path.insert(0, "/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1")
    import sealed_guard
    sealed_guard.assert_not_sealed("chexpert", patient_ids)
    sealed_guard.assert_not_sealed("nih", patient_ids)

Only Track C3/C4 confirmatory scripts (AFTER Track C2 public preregistration) may bypass
this guard, and must explicitly document the bypass and preregistration timestamp in RECEIPT.
"""
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable, Optional

RUN_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = RUN_DIR / "SEALED_HOLDOUT_MANIFEST.json"
SHA256_PATH = RUN_DIR / "SEALED_HOLDOUT_MANIFEST.sha256"

_CACHE = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_pid(dataset: str, val) -> int:
    s = str(val).strip()
    if dataset == "chexpert":
        m = re.search(r"(\d+)", s)
        if not m:
            raise ValueError("Invalid CheXpert patient_id format in sealed_guard")
        return int(m.group(1))
    if dataset == "nih":
        m = re.search(r"(\d+)", s)
        if not m:
            raise ValueError("Invalid NIH patient_id format in sealed_guard")
        return int(m.group(1))
    raise ValueError(f"Unsupported dataset for sealed_guard: {dataset!r}")


def _load_sealed(verify_sha256: bool = True) -> dict:
    if "sealed" in _CACHE:
        return _CACHE["sealed"]
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Sealed manifest missing: {MANIFEST_PATH}")
    if verify_sha256 and SHA256_PATH.exists():
        expected = SHA256_PATH.read_text(encoding="utf-8").strip().split()[0]
        actual = _sha256_file(MANIFEST_PATH)
        if actual != expected:
            raise RuntimeError(
                f"SEALED_HOLDOUT_MANIFEST.json SHA256 mismatch! expected={expected} actual={actual}"
            )
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out = {}
    for ds, block in data["datasets"].items():
        ids = set()
        for rec in block["patients"]:
            if "patient_id_int" in rec:
                ids.add(int(rec["patient_id_int"]))
            else:
                ids.add(_normalize_pid(ds, rec["patient_id"]))
        out[ds] = frozenset(ids)
    _CACHE["sealed"] = out
    return out


def get_sealed_count(dataset: str) -> int:
    ds = dataset.strip().lower()
    if ds in ("chexpert_cv", "chexpert_fl"):
        ds = "chexpert"
    sealed = _load_sealed(verify_sha256=True)
    if ds not in sealed:
        raise ValueError(f"Dataset {dataset!r} not in sealed manifest (known: {sorted(sealed)})")
    return len(sealed[ds])


def assert_not_sealed(
    dataset: str,
    patient_ids: Iterable,
    verify_sha256: bool = True,
    context: Optional[str] = None,
) -> int:
    """Hard-assert that NONE of `patient_ids` belong to the S0 sealed holdout pool.

    Returns the count of unique checked patient_ids on success.
    Raises AssertionError (without printing raw patient IDs) on any violation.
    """
    ds = dataset.strip().lower()
    if ds in ("chexpert_cv", "chexpert_fl"):
        ds = "chexpert"
    if ds in ("odir", "odir_raw", "odir_cropnorm", "ptbxl", "ptb_xl", "mimic_iv_ecg", "grape"):
        # No S0 sealed subset exists for these datasets.
        return len(set(patient_ids))
    sealed = _load_sealed(verify_sha256=verify_sha256)
    if ds not in sealed:
        raise ValueError(f"Unknown dataset {dataset!r} in sealed_guard.assert_not_sealed")
    checked = {_normalize_pid(ds, pid) for pid in patient_ids}
    overlap = checked & sealed[ds]
    if overlap:
        ctx = f" [{context}]" if context else ""
        raise AssertionError(
            f"SEALED HOLDOUT VIOLATION{ctx}: dataset={ds} attempted to load "
            f"{len(overlap)} sealed patient(s) out of {len(checked)} unique IDs! "
            f"(Raw patient IDs suppressed per data-access rule.)"
        )
    return len(checked)
