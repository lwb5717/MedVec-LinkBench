#!/usr/bin/env python3
"""Sealed Holdout Guard (S1 — MIMIC-IV-ECG Unused Cross-Cart & Same-Cart Holdout).

Usage in EVERY future data-loading script alongside S0 sealed_guard:
    import sys
    sys.path.insert(0, "/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1")
    sys.path.insert(0, "/2020900074/MAP/EvidenceFP/runs/run_20261207T1510Z_d2_nc_I1_v1/s1_seal")
    import sealed_guard
    import sealed_guard_s1
    sealed_guard.assert_not_sealed(dataset, patient_ids)
    sealed_guard_s1.assert_not_sealed_s1(dataset, patient_ids)
"""
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

RUN_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = RUN_DIR / "SEALED_HOLDOUT_MANIFEST_S1.json"
SHA256_PATH = RUN_DIR / "SEALED_HOLDOUT_MANIFEST_S1.sha256"
S0_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1")

_CACHE = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_pid(val) -> int:
    m = re.search(r"(\d+)", str(val).strip())
    if not m:
        raise ValueError("Invalid patient_id format in sealed_guard_s1")
    return int(m.group(1))


def _load_sealed_s1(verify_sha256: bool = True) -> frozenset:
    if "s1" in _CACHE:
        return _CACHE["s1"]
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"S1 manifest missing: {MANIFEST_PATH}")
    if verify_sha256 and SHA256_PATH.exists():
        expected = SHA256_PATH.read_text(encoding="utf-8").strip().split()[0]
        actual = _sha256_file(MANIFEST_PATH)
        if actual != expected:
            raise RuntimeError(
                f"SEALED_HOLDOUT_MANIFEST_S1.json SHA256 mismatch! expected={expected} actual={actual}"
            )
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ids = frozenset(int(r["patient_id_int"]) for r in data["datasets"]["mimic_iv_ecg_s1"]["patients"])
    _CACHE["s1"] = ids
    return ids


def get_sealed_count_s1() -> int:
    return len(_load_sealed_s1(verify_sha256=True))


def assert_not_sealed_s1(
    dataset: str,
    patient_ids: Iterable,
    verify_sha256: bool = True,
    context: Optional[str] = None,
) -> int:
    """Hard-assert that NONE of `patient_ids` belong to the S1 sealed MIMIC-IV-ECG pool."""
    ds = dataset.strip().lower()
    if ds not in ("mimic_iv_ecg", "mimic_ecg", "mimic_iv_ecg_s1"):
        return len(set(patient_ids))
    sealed = _load_sealed_s1(verify_sha256=verify_sha256)
    checked = {_normalize_pid(pid) for pid in patient_ids}
    overlap = checked & sealed
    if overlap:
        ctx = f" [{context}]" if context else ""
        raise AssertionError(
            f"S1 SEALED HOLDOUT VIOLATION{ctx}: dataset={ds} attempted to load "
            f"{len(overlap)} S1-sealed subject(s) out of {len(checked)} unique IDs! "
            f"(Raw patient IDs suppressed per data-access rule.)"
        )
    return len(checked)


def assert_not_sealed_all(dataset: str, patient_ids: Iterable, context: Optional[str] = None) -> int:
    """Convenience combined guard calling BOTH S0 sealed_guard and S1 sealed_guard_s1."""
    if str(S0_DIR) not in sys.path:
        sys.path.insert(0, str(S0_DIR))
    import sealed_guard
    sealed_guard.assert_not_sealed(dataset, patient_ids, context=context)
    return assert_not_sealed_s1(dataset, patient_ids, context=context)
