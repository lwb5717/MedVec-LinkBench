#!/usr/bin/env python3
"""Track I2r Round 2:
1. Verify SHA256 of all 3 locked files against I2_LOCK_MANIFEST.json.
2. Execute 100% full retrieval of Round-2 locked queries (Q4, Q5, Q6) on PubMed, arXiv, OpenAlex.
3. Merge with Round-1 I2_DEDUP_CANDIDATES.csv (1,074 records, read-only), deduplicate on
   normalized title + DOI/arXiv, backfill missing DOIs/abstracts via Semantic Scholar batch + Crossref.
4. Re-evaluate Dev-10 and Val-11 recall using exact Round-1 matching criteria and check Val >= 90% gate.
"""
import csv
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import requests

I2R_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1")
LOCK_MANIFEST = I2R_DIR / "I2_LOCK_MANIFEST.json"
R1_CSV = I2R_DIR / "I2_DEDUP_CANDIDATES.csv"

UA = "MedVecAudit-I2r-R2/1.0 (mailto:research@example.edu)"
HDR = {"User-Agent": UA}

S_DIRECT = requests.Session()
S_DIRECT.trust_env = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locks():
    manifest = json.loads(LOCK_MANIFEST.read_text(encoding="utf-8"))
    verified = {}
    for fname, meta in manifest["files"].items():
        fpath = I2R_DIR / fname
        actual = sha256_file(fpath)
        expected = meta["sha256"]
        if actual != expected:
            raise RuntimeError(f"SHA256 MISMATCH for {fname}: actual={actual} expected={expected}")
        verified[fname] = actual
    return manifest, verified


def norm_title(t: str) -> str:
    t = (t or "").lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def norm_doi_or_arxiv(val: str) -> str:
    v = (val or "").strip().lower()
    if not v:
        return ""
    m_ax = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", v)
    if m_ax:
        return "arxiv:" + m_ax.group(1)
    m_ax2 = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", v)
    if m_ax2:
        return "arxiv:" + m_ax2.group(1)
    m_doi = re.search(r"(10\.\d{4,9}/[^\s\"<>]+)", v)
    if m_doi:
        return "doi:" + m_doi.group(1).rstrip(".,;)")
    return v


def reconstruct_openalex_abstract(inv_idx) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pos_word = []
    for word, positions in inv_idx.items():
        for p in positions:
            pos_word.append((p, word))
    pos_word.sort()
    return " ".join(w for _, w in pos_word)


ROUND2_QUERIES = [
    {
        "id": "Q4_fundus_deid",
        "raw_string": '("fundus" OR "retinal" OR "retina" OR "ophthalmology") AND ("de-identification" OR "anonymization" OR "privacy") AND ("re-identification" OR "patient" OR "identification")',
        "pubmed": '("fundus"[Title/Abstract] OR "retinal"[Title/Abstract] OR "retina"[Title/Abstract] OR "ophthalmology"[Title/Abstract]) AND ("de-identification"[Title/Abstract] OR "anonymization"[Title/Abstract] OR "privacy"[Title/Abstract]) AND ("re-identification"[Title/Abstract] OR "patient"[Title/Abstract] OR "identification"[Title/Abstract]) AND ("2018/01/01"[Date - Publication] : "2026/12/31"[Date - Publication])',
        "arxiv": '(ti:fundus OR abs:fundus OR ti:retinal OR abs:retinal OR ti:retina OR abs:retina OR ti:ophthalmology OR abs:ophthalmology) AND (ti:"de-identification" OR abs:"de-identification" OR ti:anonymization OR abs:anonymization OR ti:privacy OR abs:privacy) AND (ti:"re-identification" OR abs:"re-identification" OR ti:patient OR abs:patient OR ti:identification OR abs:identification)',
        "openalex": '("fundus" OR "retinal" OR "retina" OR "ophthalmology") AND ("de-identification" OR "anonymization" OR "privacy") AND ("re-identification" OR "patient" OR "identification")',
    },
    {
        "id": "Q5_ecg_ppg_biometric",
        "raw_string": '("ECG" OR "electrocardiogram" OR "electrocardiography" OR "photoplethysmography" OR "PPG") AND ("re-identification" OR "de-anonymization" OR "biometric" OR "privacy" OR "linkage")',
        "pubmed": '("ECG"[Title/Abstract] OR "electrocardiogram"[Title/Abstract] OR "electrocardiography"[Title/Abstract] OR "photoplethysmography"[Title/Abstract] OR "PPG"[Title/Abstract]) AND ("re-identification"[Title/Abstract] OR "de-anonymization"[Title/Abstract] OR "biometric"[Title/Abstract] OR "privacy"[Title/Abstract] OR "linkage"[Title/Abstract]) AND ("2018/01/01"[Date - Publication] : "2026/12/31"[Date - Publication])',
        "arxiv": '(ti:ECG OR abs:ECG OR ti:electrocardiogram OR abs:electrocardiogram OR ti:electrocardiography OR abs:electrocardiography OR ti:photoplethysmography OR abs:photoplethysmography OR ti:PPG OR abs:PPG) AND (ti:"re-identification" OR abs:"re-identification" OR ti:"de-anonymization" OR abs:"de-anonymization" OR ti:biometric OR abs:biometric OR ti:privacy OR abs:privacy OR ti:linkage OR abs:linkage)',
        "openalex": '("ECG" OR "electrocardiogram" OR "electrocardiography" OR "photoplethysmography" OR "PPG") AND ("re-identification" OR "de-anonymization" OR "biometric" OR "privacy" OR "linkage")',
    },
    {
        "id": "Q6_pathology_wsi",
        "raw_string": '("whole slide image" OR "whole-slide" OR "digital pathology" OR "histopathology") AND ("privacy" OR "re-identification" OR "de-identification" OR "anonymization")',
        "pubmed": '("whole slide image"[Title/Abstract] OR "whole-slide"[Title/Abstract] OR "digital pathology"[Title/Abstract] OR "histopathology"[Title/Abstract]) AND ("privacy"[Title/Abstract] OR "re-identification"[Title/Abstract] OR "de-identification"[Title/Abstract] OR "anonymization"[Title/Abstract]) AND ("2018/01/01"[Date - Publication] : "2026/12/31"[Date - Publication])',
        "arxiv": '(ti:"whole slide image" OR abs:"whole slide image" OR ti:"whole-slide" OR abs:"whole-slide" OR ti:"digital pathology" OR abs:"digital pathology" OR ti:histopathology OR abs:histopathology) AND (ti:privacy OR abs:privacy OR ti:"re-identification" OR abs:"re-identification" OR ti:"de-identification" OR abs:"de-identification" OR ti:anonymization OR abs:anonymization)',
        "openalex": '("whole slide image" OR "whole-slide" OR "digital pathology" OR "histopathology") AND ("privacy" OR "re-identification" OR "de-identification" OR "anonymization")',
    },
]


def fetch_pubmed(q):
    r = S_DIRECT.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "pubmed", "retmode": "json", "retmax": 1000, "term": q["pubmed"]},
        headers=HDR,
        timeout=30,
    ).json()
    total = int(r["esearchresult"]["count"])
    pmids = r["esearchresult"]["idlist"]
    records = []
    for i in range(0, len(pmids), 100):
        batch = pmids[i : i + 100]
        time.sleep(0.35)
        fx = S_DIRECT.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "retmode": "xml", "id": ",".join(batch)},
            headers=HDR,
            timeout=45,
        )
        root = ET.fromstring(fx.text)
        for art in root.findall(".//PubmedArticle"):
            title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
            abs_parts = ["".join(el.itertext()).strip() for el in art.findall(".//Abstract/AbstractText")]
            abstract = " ".join(p for p in abs_parts if p)
            year = ""
            for yp in [".//Journal/JournalIssue/PubDate/Year", ".//ArticleDate/Year", ".//Journal/JournalIssue/PubDate/MedlineDate"]:
                yel = art.find(yp)
                if yel is not None and yel.text:
                    m = re.search(r"(20\d{2}|19\d{2})", yel.text)
                    if m:
                        year = m.group(1)
                        break
            fa = ""
            au = art.find(".//AuthorList/Author[1]/LastName")
            if au is not None and au.text:
                fa = au.text.strip()
            venue = ""
            jel = art.find(".//Journal/Title")
            if jel is not None and jel.text:
                venue = jel.text.strip()
            doi = ""
            for aid in art.findall(".//ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "doi" and aid.text:
                    doi = "https://doi.org/" + aid.text.strip()
                    break
            pmid = art.findtext(".//MedlineCitation/PMID", default="").strip()
            if not doi and pmid:
                doi = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            records.append({
                "source": f"SuppR2_PubMed_{q['id']}",
                "year": year,
                "first_author": fa,
                "title": title,
                "venue": venue,
                "venue_type": "journal",
                "doi_or_arxiv": doi,
                "abstract": abstract,
            })
    return total, records


def fetch_arxiv(q):
    records = []
    total = 0
    start = 0
    while True:
        time.sleep(0.6)
        r = S_DIRECT.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": q["arxiv"], "start": start, "max_results": 200},
            headers=HDR,
            timeout=30,
        )
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/"}
        total = int(root.find("os:totalResults", ns).text)
        entries = root.findall("a:entry", ns)
        if not entries:
            break
        for ent in entries:
            pub = ent.findtext("a:published", default="", namespaces=ns)
            year = pub[:4] if len(pub) >= 4 else ""
            if year and (int(year) < 2018 or int(year) > 2026):
                continue
            title = re.sub(r"\s+", " ", ent.findtext("a:title", default="", namespaces=ns)).strip()
            abstract = re.sub(r"\s+", " ", ent.findtext("a:summary", default="", namespaces=ns)).strip()
            au_el = ent.find("a:author/a:name", ns)
            fa = au_el.text.strip().split()[-1] if (au_el is not None and au_el.text) else ""
            aid = ent.findtext("a:id", default="", namespaces=ns).strip()
            aid_clean = re.sub(r"v\d+$", "", aid.replace("http://", "https://"))
            records.append({
                "source": f"SuppR2_arXiv_{q['id']}",
                "year": year,
                "first_author": fa,
                "title": title,
                "venue": "arXiv",
                "venue_type": "preprint_arxiv",
                "doi_or_arxiv": aid_clean,
                "abstract": abstract,
            })
        start += len(entries)
        if start >= total:
            break
    return total, records


def get_with_retry(url, params=None, timeout=30, max_retries=5):
    for attempt in range(max_retries):
        try:
            r = S_DIRECT.get(url, params=params, headers=HDR, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}")


def fetch_openalex(q):
    records = []
    total = 0
    page = 1
    flt = f"title_and_abstract.search:{q['openalex']},publication_year:2018-2026"
    while True:
        time.sleep(0.35)
        r = get_with_retry(
            "https://api.openalex.org/works",
            params={"filter": flt, "per-page": 200, "page": page, "mailto": "research@example.edu"},
            timeout=60,
        ).json()
        total = int(r["meta"]["count"])
        results = r.get("results", [])
        if not results:
            break
        for w in results:
            title = (w.get("display_name") or "").strip()
            year = str(w.get("publication_year") or "")
            auths = w.get("authorships") or []
            fa = ""
            if auths:
                dn = (auths[0].get("author") or {}).get("display_name") or ""
                fa = dn.split()[-1] if dn else ""
            pl = w.get("primary_location") or {}
            src = pl.get("source") or {}
            venue = (src.get("display_name") or "").strip()
            stype = (src.get("type") or "").lower()
            vtype = "journal" if stype == "journal" else ("preprint_arxiv" if "arxiv" in venue.lower() else "conference_or_other")
            doi = (w.get("doi") or "").strip()
            if not doi:
                lp = (pl.get("landing_page_url") or "").strip()
                if "arxiv.org" in lp:
                    doi = lp
                else:
                    doi = (w.get("id") or "").strip()
            abstract = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
            records.append({
                "source": f"SuppR2_OpenAlex_{q['id']}",
                "year": year,
                "first_author": fa,
                "title": title,
                "venue": venue,
                "venue_type": vtype,
                "doi_or_arxiv": doi,
                "abstract": abstract,
            })
        if len(records) >= total or page >= 50:
            break
        page += 1
    return total, records


def batch_enrich_semantic_scholar(deduped):
    """Batch-query Semantic Scholar for records that have a DOI or arXiv ID but lack an abstract."""
    targets = []
    for idx, rec in enumerate(deduped):
        if (rec.get("abstract") or "").strip():
            continue
        nid = norm_doi_or_arxiv(rec.get("doi_or_arxiv", ""))
        if nid.startswith("doi:"):
            targets.append((idx, "DOI:" + nid[4:]))
        elif nid.startswith("arxiv:"):
            targets.append((idx, "ARXIV:" + nid[6:]))
    enriched = 0
    for i in range(0, len(targets), 200):
        batch = targets[i : i + 200]
        ids = [x[1] for x in batch]
        try:
            time.sleep(0.5)
            r = S_DIRECT.post(
                "https://api.semanticscholar.org/graph/v1/paper/batch",
                params={"fields": "abstract,externalIds"},
                json={"ids": ids},
                headers=HDR,
                timeout=30,
            )
            if r.status_code == 200:
                arr = r.json()
                for (idx, _), item in zip(batch, arr):
                    if item and item.get("abstract"):
                        deduped[idx]["abstract"] = re.sub(r"\s+", " ", item["abstract"]).strip()
                        enriched += 1
        except Exception:
            pass
    return enriched


def enrich_crossref_one(args):
    idx, rec = args
    nid = norm_doi_or_arxiv(rec.get("doi_or_arxiv", ""))
    has_real_id = nid.startswith("doi:") or nid.startswith("arxiv:")
    has_abs = bool((rec.get("abstract") or "").strip())
    if has_real_id and has_abs:
        return idx, None, None
    s = requests.Session()
    s.trust_env = False
    new_doi = None
    new_abs = None
    try:
        if nid.startswith("doi:") and not has_abs:
            r = s.get(f"https://api.crossref.org/works/{nid[4:]}", headers=HDR, timeout=12)
            if r.status_code == 200:
                it = r.json().get("message", {})
                if it.get("abstract"):
                    ab = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", it["abstract"])).strip()
                    if ab:
                        new_abs = ab
        elif not has_real_id and rec.get("title"):
            r = s.get("https://api.crossref.org/works", params={"query.title": rec["title"], "rows": 2}, headers=HDR, timeout=12)
            if r.status_code == 200:
                nt = norm_title(rec["title"])
                for it in r.json().get("message", {}).get("items", []):
                    t_list = it.get("title") or []
                    if t_list and norm_title(t_list[0]) == nt:
                        if it.get("DOI"):
                            new_doi = "https://doi.org/" + it["DOI"]
                        if not has_abs and it.get("abstract"):
                            ab = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", it["abstract"])).strip()
                            if ab:
                                new_abs = ab
                        break
    except Exception:
        pass
    return idx, new_doi, new_abs


DEV10 = [
    {"id": "D1", "name": "Packhauser 2023 PriCheXy-Net", "doi": "10.1007/978-3-031-43898-1_26", "arxiv": "", "title_kw": "prichexy"},
    {"id": "D2", "name": "LAPIS 2026", "doi": "", "arxiv": "2610.40722", "title_kw": "lapis"},
    {"id": "D3", "name": "Packhauser 2022 Sci Rep", "doi": "10.1038/s41598-022-19045-3", "arxiv": "", "title_kw": "deep learning-based patient re-identification is able to circumvent"},
    {"id": "D4", "name": "Schwarz 2019 NEJM", "doi": "10.1056/nejmc1908881", "arxiv": "", "title_kw": "identification of anonymous mri research participants with face-recognition"},
    {"id": "D5", "name": "Schwarz 2021 NeuroImage", "doi": "10.1016/j.neuroimage.2021.117845", "arxiv": "", "title_kw": "changing the face of neuroimaging research"},
    {"id": "D6", "name": "Fast Refacing MR Images 2023", "doi": "", "arxiv": "2305.16922", "title_kw": "fast refacing mr images"},
    {"id": "D7", "name": "Nebbia 2025 npj Digit Med", "doi": "10.1038/s41746-025-01801-0", "arxiv": "", "title_kw": "foundation models"},
    {"id": "D8", "name": "Bajar 2026", "doi": "", "arxiv": "2610.20494", "title_kw": "bajar"},
    {"id": "D9", "name": "Tayebi Arasteh 2026", "doi": "", "arxiv": "2606.02276", "title_kw": "tayebi"},
    {"id": "D10", "name": "Wang 2025 IEEE EMBC", "doi": "10.1109/embc58623.2025.11253028", "arxiv": "", "title_kw": "ecg"},
]

VAL11 = [
    {"id": "V1", "name": "Schwarz 2023 NeuroImage", "doi": "10.1016/j.neuroimage.2023.120199", "arxiv": "", "title_kw": "a face-off of mri research sequences"},
    {"id": "V2", "name": "Macpherson 2023 Radiology AI", "doi": "10.1148/ryai.230019", "arxiv": "", "title_kw": "patient reidentification from chest radiographs"},
    {"id": "V3", "name": "Tian 2025 ICCV", "doi": "", "arxiv": "2507.21703", "title_kw": "semantic versus identity a divide-and-conquer approach"},
    {"id": "V4", "name": "Ghaffary & Moghaddam 2025 IMAVIS", "doi": "10.1016/j.imavis.2025.105849", "arxiv": "", "title_kw": "privacy-aware knowledge distillation for retinal scans"},
    {"id": "V5", "name": "Macierzanka 2025 EHJDH", "doi": "10.1093/ehjdh/ztaf011", "arxiv": "", "title_kw": "siamese neural network-enhanced electrocardiography can re-identify"},
    {"id": "V6", "name": "Zhu 2026 IEEE CHASE", "doi": "10.1109/chase69719.2026.00030", "arxiv": "", "title_kw": "when ppg meets ecg uncovering the risks"},
    {"id": "V7", "name": "TransECG 2025", "doi": "", "arxiv": "2503.13495", "title_kw": "transeceg" if False else "transecg"},
    {"id": "V8", "name": "Aguelal & Palmieri 2025 IEEE CBMS", "doi": "10.1109/cbms65348.2025.00095", "arxiv": "", "title_kw": "ecg de-anonymization real-world risks"},
    {"id": "V9", "name": "Tian 2025 MaMI CVPR", "doi": "", "arxiv": "2503.08173", "title_kw": "towards all-in-one medical image re-identification"},
    {"id": "V10", "name": "Engelmann 2026 npj Digit Med", "doi": "10.1038/s41746-026-02440-9", "arxiv": "", "title_kw": "near-identical images not foundation models"},
    {"id": "V11", "name": "Holub 2023 Nat Commun", "doi": "10.1038/s41467-023-37991-y", "arxiv": "", "title_kw": "privacy risks of whole-slide image sharing"},
]

BUFFER = [
    {"id": "B1", "name": "Santos 2026 npj Digit Med (non-empirical buffer)", "doi": "10.1038/s41746-026-02533-5", "arxiv": "", "title_kw": "cautious optimism on foundation models in medical imaging"},
]


def match_sentinel(item, corpus):
    doi_target = item["doi"].lower()
    ax_target = item["arxiv"].lower()
    tkw = norm_title(item["title_kw"])
    for rec in corpus:
        r_id = (rec["doi_or_arxiv"] or "").lower()
        r_nt = norm_title(rec["title"])
        if doi_target and doi_target in r_id:
            return True, rec["cand_id"], rec["source"], "doi_match", rec["title"]
        if ax_target and ax_target in r_id:
            return True, rec["cand_id"], rec["source"], "arxiv_match", rec["title"]
        if tkw and len(tkw) >= 12 and tkw in r_nt:
            return True, rec["cand_id"], rec["source"], "title_match", rec["title"]
    return False, None, None, "miss", None


def main():
    manifest, verified_hashes = verify_locks()
    print("ALL 3 LOCKS VERIFIED:", json.dumps(verified_hashes, indent=2), flush=True)

    # 1. Load Round-1 merged deduplicated corpus (1,074 records)
    r1_rows = []
    with open(R1_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r1_rows.append(dict(row))
    print(f"Loaded Round-1 merged corpus: {len(r1_rows)} records", flush=True)

    # 2. Fetch Round-2 locked queries (100% retrieval across PubMed, arXiv, OpenAlex)
    search_log = {
        "osf_doi": "https://doi.org/10.17605/OSF.IO/DUSXQ",
        "amended_run_id": "run_20261208T0205Z_d2_nc_I2r_v1",
        "round": 2,
        "executed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lock_sha256_verified": verified_hashes,
        "round1_merged_corpus_count": len(r1_rows),
        "round2_queries": [],
    }
    r2_raw = []
    raw_jsonl = I2R_DIR / "round2_raw_hits.jsonl"
    with open(raw_jsonl, "w", encoding="utf-8") as jf:
        for q in ROUND2_QUERIES:
            pm_tot, pm_recs = fetch_pubmed(q)
            ax_tot, ax_recs = fetch_arxiv(q)
            oa_tot, oa_recs = fetch_openalex(q)
            print(f"{q['id']}: PubMed={pm_tot} (got {len(pm_recs)}), arXiv={ax_tot} (got {len(ax_recs)}), OpenAlex={oa_tot} (got {len(oa_recs)})", flush=True)
            search_log["round2_queries"].append({
                "query_id": q["id"],
                "raw_locked_string": q["raw_string"],
                "pubmed": {"query": q["pubmed"], "total_reported": pm_tot, "retrieved": len(pm_recs)},
                "arxiv": {"query": q["arxiv"], "total_reported": ax_tot, "retrieved_in_window": len(ax_recs)},
                "openalex": {"query": q["openalex"], "total_reported": oa_tot, "retrieved": len(oa_recs)},
            })
            for rec in pm_recs + ax_recs + oa_recs:
                r2_raw.append(rec)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jf.flush()

    search_log["round2_raw_total"] = len(r2_raw)
    print(f"Total Round-2 raw retrieved: {len(r2_raw)}", flush=True)

    # 3. Merge + Dedup Pass 1
    combined = []
    for r in r1_rows:
        combined.append(dict(r))
    for r in r2_raw:
        rc = dict(r)
        rc["cand_id"] = ""
        rc["origin_batch"] = "supplemental_round2"
        combined.append(rc)

    seen_id = {}
    seen_title = {}
    deduped = []
    dup1 = 0
    for rec in combined:
        nid = norm_doi_or_arxiv(rec.get("doi_or_arxiv", ""))
        nt = norm_title(rec.get("title", ""))
        if not nt:
            continue
        ex_idx = None
        if (nid.startswith("doi:") or nid.startswith("arxiv:")) and nid in seen_id:
            ex_idx = seen_id[nid]
        elif nt in seen_title:
            ex_idx = seen_title[nt]
        if ex_idx is not None:
            dup1 += 1
            ex = deduped[ex_idx]
            if not (ex.get("abstract") or "").strip() and (rec.get("abstract") or "").strip():
                ex["abstract"] = rec["abstract"]
            ex_nid = norm_doi_or_arxiv(ex.get("doi_or_arxiv", ""))
            if not (ex_nid.startswith("doi:") or ex_nid.startswith("arxiv:")) and (nid.startswith("doi:") or nid.startswith("arxiv:")):
                ex["doi_or_arxiv"] = rec["doi_or_arxiv"]
                seen_id[nid] = ex_idx
            if rec["source"] not in ex["source"]:
                ex["source"] = ex["source"] + ";" + rec["source"]
        else:
            idx = len(deduped)
            deduped.append(rec)
            if nid.startswith("doi:") or nid.startswith("arxiv:"):
                seen_id[nid] = idx
            seen_title[nt] = idx

    print(f"After Pass-1 dedup: {len(deduped)} unique (removed {dup1} dups)", flush=True)

    # 4. Backfill missing abstracts/DOIs via Semantic Scholar batch + Crossref parallel
    s2_enriched = batch_enrich_semantic_scholar(deduped)
    print(f"Semantic Scholar batch backfilled abstracts: {s2_enriched}", flush=True)

    cr_targets = [
        (idx, rec)
        for idx, rec in enumerate(deduped)
        if (not (rec.get("abstract") or "").strip())
        or (not (norm_doi_or_arxiv(rec.get("doi_or_arxiv", "")).startswith(("doi:", "arxiv:"))))
    ]
    print(f"Crossref enrichment targets: {len(cr_targets)}", flush=True)
    cr_enriched = 0
    with ThreadPoolExecutor(max_workers=8) as ex_pool:
        futs = [ex_pool.submit(enrich_crossref_one, t) for t in cr_targets]
        for f in as_completed(futs):
            idx, new_doi, new_abs = f.result()
            changed = False
            if new_doi:
                deduped[idx]["doi_or_arxiv"] = new_doi
                changed = True
            if new_abs:
                deduped[idx]["abstract"] = new_abs
                changed = True
            if changed:
                cr_enriched += 1
    print(f"Crossref backfilled: {cr_enriched}", flush=True)

    # 5. Dedup Pass 2
    seen_id2 = {}
    seen_title2 = {}
    final_deduped = []
    dup2 = 0
    for rec in deduped:
        nid = norm_doi_or_arxiv(rec.get("doi_or_arxiv", ""))
        nt = norm_title(rec.get("title", ""))
        ex_idx = None
        if (nid.startswith("doi:") or nid.startswith("arxiv:")) and nid in seen_id2:
            ex_idx = seen_id2[nid]
        elif nt in seen_title2:
            ex_idx = seen_title2[nt]
        if ex_idx is not None:
            dup2 += 1
            ex = final_deduped[ex_idx]
            if not (ex.get("abstract") or "").strip() and (rec.get("abstract") or "").strip():
                ex["abstract"] = rec["abstract"]
            if rec["source"] not in ex["source"]:
                ex["source"] = ex["source"] + ";" + rec["source"]
        else:
            idx = len(final_deduped)
            final_deduped.append(rec)
            if nid.startswith("doi:") or nid.startswith("arxiv:"):
                seen_id2[nid] = idx
            seen_title2[nt] = idx

    r2_counter = 1
    no_abs_count = 0
    for rec in final_deduped:
        if not rec.get("cand_id"):
            rec["cand_id"] = f"R2_{r2_counter:04d}"
            r2_counter += 1
        if not (rec.get("abstract") or "").strip():
            no_abs_count += 1

    fieldnames = ["cand_id", "source", "origin_batch", "year", "first_author", "title", "venue", "venue_type", "doi_or_arxiv", "abstract"]
    out_csv = I2R_DIR / "I2_DEDUP_CANDIDATES_ROUND2.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in final_deduped:
            w.writerow({k: rec.get(k, "") for k in fieldnames})

    search_log["deduplication"] = {
        "combined_before_dedup": len(combined),
        "duplicates_removed_pass1": dup1,
        "enriched_semantic_scholar": s2_enriched,
        "enriched_crossref": cr_enriched,
        "duplicates_removed_pass2": dup2,
        "total_unique_after_round2": len(final_deduped),
        "net_new_records_added_round2": len(final_deduped) - len(r1_rows),
        "remaining_missing_abstract_count": no_abs_count,
    }
    (I2R_DIR / "I2_SEARCH_LOG_ROUND2.json").write_text(json.dumps(search_log, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Evaluate Recall
    def eval_set(items):
        res = []
        hits = 0
        for it in items:
            ok, cid, src, how, mtitle = match_sentinel(it, final_deduped)
            if ok:
                hits += 1
            res.append({
                "id": it["id"],
                "name": it["name"],
                "doi_or_arxiv": it["doi"] or ("arXiv:" + it["arxiv"]),
                "hit": ok,
                "matched_cand_id": cid,
                "matched_source": src,
                "match_method": how,
                "matched_title": mtitle,
            })
        return hits, len(items), round(100.0 * hits / len(items), 2), res

    dev_hits, dev_n, dev_pct, dev_details = eval_set(DEV10)
    val_hits, val_n, val_pct, val_details = eval_set(VAL11)
    buf_hits, buf_n, buf_pct, buf_details = eval_set(BUFFER)
    gate_pass = val_pct >= 90.0

    recall_report = {
        "round": 2,
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_size": len(final_deduped),
        "dev10": {"hits": dev_hits, "total": dev_n, "recall_pct": dev_pct, "details": dev_details},
        "val11_core": {"hits": val_hits, "total": val_n, "recall_pct": val_pct, "details": val_details},
        "buffer_non_empirical": {"hits": buf_hits, "total": buf_n, "recall_pct": buf_pct, "details": buf_details},
        "binding_gate_threshold_pct": 90.0,
        "BINDING_GATE_PASS": gate_pass,
        "action": "REPORT_TO_PI_AWAIT_RESCREEN_CONFIRMATION" if gate_pass else "HALT_IMMEDIATELY_RETURN_TO_PI",
    }
    (I2R_DIR / "I2r_RECALL_REPORT_ROUND2.json").write_text(json.dumps(recall_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ROUND 2 RECALL SUMMARY ===", flush=True)
    print(f"Total merged unique candidates: {len(final_deduped)} (R2 net new: +{len(final_deduped) - len(r1_rows)}, missing abs: {no_abs_count})", flush=True)
    print(f"Dev-10 Recall : {dev_hits}/{dev_n} ({dev_pct}%)", flush=True)
    print(f"Val-11 Recall : {val_hits}/{val_n} ({val_pct}%)  |  BINDING GATE (>=90%): {'PASS' if gate_pass else 'FAIL -> HALT!'}", flush=True)
    for v in val_details:
        print(f"  [{'HIT ' if v['hit'] else 'MISS'}] {v['id']} {v['name']} -> {v['matched_cand_id']} ({v['matched_source']})", flush=True)
    print(f"Buffer B1     : {buf_hits}/{buf_n} ({buf_pct}%) [NOT counted in gate]", flush=True)


if __name__ == "__main__":
    main()
