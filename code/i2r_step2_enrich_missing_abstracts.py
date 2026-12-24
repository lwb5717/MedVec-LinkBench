#!/usr/bin/env python3
"""Track I2r Re-Screening Step 1:
Targeted DOI/title abstract enrichment for all 552 missing-abstract records in
I2_DEDUP_CANDIDATES_ROUND2.csv via Crossref -> OpenAlex -> Semantic Scholar.
Any record still lacking an abstract is flagged abstract_status='PASS_NO_ABSTRACT'
and passes directly to full-text screening (NEVER excluded at TA stage).
"""
import csv
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import requests

I2R_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1")
IN_CSV = I2R_DIR / "I2_DEDUP_CANDIDATES_ROUND2.csv"
OUT_CSV = I2R_DIR / "I2_DEDUP_CANDIDATES_ROUND2_ENRICHED.csv"
OUT_LOG = I2R_DIR / "I2r_ABSTRACT_ENRICHMENT_LOG.json"

HDR = {"User-Agent": "MedVecAudit-I2r-Enrich/1.0 (mailto:research@example.edu)"}


def norm_doi(val: str) -> str:
    v = (val or "").strip()
    m = re.search(r"(10\.\d{4,9}/[^\s\"<>]+)", v, re.I)
    return m.group(1).rstrip(".,;)") if m else ""


def norm_arxiv(val: str) -> str:
    v = (val or "").strip()
    m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", v, re.I)
    if m:
        return m.group(1)
    m2 = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", v, re.I)
    return m2.group(1) if m2 else ""


def reconstruct_oa_abs(inv_idx) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pw = [(p, w) for w, ps in inv_idx.items() for p in ps]
    pw.sort()
    return " ".join(w for _, w in pw).strip()


def enrich_one(args):
    idx, rec = args
    doi = norm_doi(rec.get("doi_or_arxiv", ""))
    ax = norm_arxiv(rec.get("doi_or_arxiv", ""))
    s = requests.Session()
    s.trust_env = False

    # 1. Crossref by DOI
    if doi:
        try:
            r = s.get(f"https://api.crossref.org/works/{doi}", headers=HDR, timeout=12)
            if r.status_code == 200:
                ab = r.json().get("message", {}).get("abstract") or ""
                ab = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ab)).strip()
                if len(ab) >= 30:
                    return idx, ab, "crossref_doi"
        except Exception:
            pass

    # 2. OpenAlex by DOI
    if doi:
        try:
            r = s.get(
                f"https://api.openalex.org/works/https://doi.org/{doi}",
                params={"mailto": "research@example.edu"},
                headers=HDR,
                timeout=12,
            )
            if r.status_code == 200:
                ab = reconstruct_oa_abs(r.json().get("abstract_inverted_index"))
                if len(ab) >= 30:
                    return idx, ab, "openalex_doi"
        except Exception:
            pass

    # 3. Semantic Scholar by DOI or arXiv
    s2_id = f"DOI:{doi}" if doi else (f"ARXIV:{ax}" if ax else "")
    if s2_id:
        try:
            r = s.get(
                f"https://api.semanticscholar.org/graph/v1/paper/{s2_id}",
                params={"fields": "abstract"},
                headers=HDR,
                timeout=12,
            )
            if r.status_code == 200:
                ab = (r.json().get("abstract") or "").strip()
                ab = re.sub(r"\s+", " ", ab)
                if len(ab) >= 30:
                    return idx, ab, "semantic_scholar"
        except Exception:
            pass

    return idx, "", "missing"


def main():
    rows = list(csv.DictReader(open(IN_CSV, encoding="utf-8")))
    missing_targets = [(i, r) for i, r in enumerate(rows) if not (r.get("abstract") or "").strip()]
    print(f"Total records: {len(rows)}, initially missing abstract: {len(missing_targets)}", flush=True)

    counts = {"crossref_doi": 0, "openalex_doi": 0, "semantic_scholar": 0, "still_missing": 0}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(enrich_one, t) for t in missing_targets]
        for fut in as_completed(futs):
            idx, ab, src = fut.result()
            if ab:
                rows[idx]["abstract"] = ab
                counts[src] += 1
            else:
                counts["still_missing"] += 1

    fieldnames = list(rows[0].keys()) + ["abstract_status"]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            has_abs = bool((r.get("abstract") or "").strip())
            r["abstract_status"] = "HAS_ABSTRACT" if has_abs else "PASS_NO_ABSTRACT"
            w.writerow(r)

    log = {
        "executed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_records": len(rows),
        "initially_missing_abstract": len(missing_targets),
        "backfilled_by_source": {k: v for k, v in counts.items() if k != "still_missing"},
        "total_backfilled": sum(v for k, v in counts.items() if k != "still_missing"),
        "remaining_pass_no_abstract": counts["still_missing"],
        "has_abstract_for_llm_screening": len(rows) - counts["still_missing"],
    }
    OUT_LOG.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2), flush=True)


if __name__ == "__main__":
    main()
