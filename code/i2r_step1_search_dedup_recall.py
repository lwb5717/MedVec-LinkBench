#!/usr/bin/env python3
"""Track I2r Step 1-3 & 7-8:
1. Verify SHA256 of locked Val set and locked supplemental search strings.
2. Execute the 3 locked supplemental queries on PubMed, arXiv, and OpenAlex (100% retrieval).
3. Merge with original I2_DEDUP_CANDIDATES.csv (read-only), enrich missing DOIs/abstracts
   via Crossref/OpenAlex/Semantic Scholar, and deduplicate by normalized title + DOI/arXiv.
4. Evaluate exact recall on Dev-10 and locked Val (11 core papers) and enforce binding >=90% gate.
"""
import csv
import hashlib
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
import requests

ORIG_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T1510Z_d2_nc_I2_v1")
I2R_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1")
LOCK_MANIFEST = I2R_DIR / "I2_LOCK_MANIFEST.json"

UA = "MedVecAudit-I2r/1.0 (mailto:research@example.edu)"
HDR = {"User-Agent": UA}

S_DIRECT = requests.Session()
S_DIRECT.trust_env = False
S_PROXY = requests.Session()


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


QUERIES = [
    {
        "id": "Q1_mri_defacing",
        "raw_string": '("face recognition" OR "defacing" OR "refacing") AND ("MRI" OR "neuroimaging") AND ("identification" OR "re-identification" OR "privacy")',
        "pubmed": '("face recognition"[Title/Abstract] OR "defacing"[Title/Abstract] OR "refacing"[Title/Abstract]) AND ("MRI"[Title/Abstract] OR "neuroimaging"[Title/Abstract]) AND ("identification"[Title/Abstract] OR "re-identification"[Title/Abstract] OR "privacy"[Title/Abstract]) AND ("2018/01/01"[Date - Publication] : "2026/12/31"[Date - Publication])',
        "arxiv": '(ti:"face recognition" OR abs:"face recognition" OR ti:defacing OR abs:defacing OR ti:refacing OR abs:refacing) AND (ti:MRI OR abs:MRI OR ti:neuroimaging OR abs:neuroimaging) AND (ti:identification OR abs:identification OR ti:"re-identification" OR abs:"re-identification" OR ti:privacy OR abs:privacy)',
        "openalex": '("face recognition" OR "defacing" OR "refacing") AND ("MRI" OR "neuroimaging") AND ("identification" OR "re-identification" OR "privacy")',
    },
    {
        "id": "Q2_fm_vlm_linkage",
        "raw_string": '("foundation model" OR "vision-language") AND ("re-identification" OR "linkage") AND ("medical" OR "radiology" OR "chest X-ray" OR "MRI")',
        "pubmed": '("foundation model"[Title/Abstract] OR "vision-language"[Title/Abstract]) AND ("re-identification"[Title/Abstract] OR "linkage"[Title/Abstract]) AND ("medical"[Title/Abstract] OR "radiology"[Title/Abstract] OR "chest X-ray"[Title/Abstract] OR "MRI"[Title/Abstract]) AND ("2018/01/01"[Date - Publication] : "2026/12/31"[Date - Publication])',
        "arxiv": '(ti:"foundation model" OR abs:"foundation model" OR ti:"vision-language" OR abs:"vision-language") AND (ti:"re-identification" OR abs:"re-identification" OR ti:linkage OR abs:linkage) AND (ti:medical OR abs:medical OR ti:radiology OR abs:radiology OR ti:"chest X-ray" OR abs:"chest X-ray" OR ti:MRI OR abs:MRI)',
        "openalex": '("foundation model" OR "vision-language") AND ("re-identification" OR "linkage") AND ("medical" OR "radiology" OR "chest X-ray" OR "MRI")',
    },
    {
        "id": "Q3_cxr_anon",
        "raw_string": '("anonymization" OR "de-identification") AND ("chest radiograph" OR "chest X-ray") AND ("re-identification" OR "patient")',
        "pubmed": '("anonymization"[Title/Abstract] OR "de-identification"[Title/Abstract]) AND ("chest radiograph"[Title/Abstract] OR "chest X-ray"[Title/Abstract]) AND ("re-identification"[Title/Abstract] OR "patient"[Title/Abstract]) AND ("2018/01/01"[Date - Publication] : "2026/12/31"[Date - Publication])',
        "arxiv": '(ti:anonymization OR abs:anonymization OR ti:"de-identification" OR abs:"de-identification") AND (ti:"chest radiograph" OR abs:"chest radiograph" OR ti:"chest X-ray" OR abs:"chest X-ray") AND (ti:"re-identification" OR abs:"re-identification" OR ti:patient OR abs:patient)',
        "openalex": '("anonymization" OR "de-identification") AND ("chest radiograph" OR "chest X-ray") AND ("re-identification" OR "patient")',
    },
]


def fetch_pubmed(q):
    r = S_DIRECT.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "pubmed", "retmode": "json", "retmax": 500, "term": q["pubmed"]},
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
                "source": f"Supp_PubMed_{q['id']}",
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
        time.sleep(0.5)
        r = S_PROXY.get(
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
                "source": f"Supp_arXiv_{q['id']}",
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


def fetch_openalex(q):
    records = []
    total = 0
    cursor = "*"
    flt = f"title_and_abstract.search:{q['openalex']},publication_year:2018-2026"
    while cursor:
        time.sleep(0.3)
        r = S_PROXY.get(
            "https://api.openalex.org/works",
            params={"filter": flt, "per-page": 200, "cursor": cursor},
            headers=HDR,
            timeout=30,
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
                # check ids or landing_page_url for arxiv
                lp = (pl.get("landing_page_url") or "").strip()
                if "arxiv.org" in lp:
                    doi = lp
                else:
                    doi = (w.get("id") or "").strip()
            abstract = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
            records.append({
                "source": f"Supp_OpenAlex_{q['id']}",
                "year": year,
                "first_author": fa,
                "title": title,
                "venue": venue,
                "venue_type": vtype,
                "doi_or_arxiv": doi,
                "abstract": abstract,
            })
        cursor = r["meta"].get("next_cursor")
        if len(records) >= total:
            break
    return total, records


def enrich_missing_doi_or_abstract(rec):
    """For records missing a proper DOI/arXiv or missing abstract, query OpenAlex then Crossref."""
    doi_norm = norm_doi_or_arxiv(rec["doi_or_arxiv"])
    has_real_id = doi_norm.startswith("doi:") or doi_norm.startswith("arxiv:")
    has_abs = bool((rec["abstract"] or "").strip())
    if has_real_id and has_abs:
        return rec, False

    enriched = False
    # 1. If we have a DOI, query OpenAlex by DOI for abstract
    if doi_norm.startswith("doi:") and not has_abs:
        try:
            time.sleep(0.15)
            r = S_PROXY.get(
                f"https://api.openalex.org/works/https://doi.org/{doi_norm[4:]}",
                headers=HDR,
                timeout=15,
            )
            if r.status_code == 200:
                w = r.json()
                ab = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                if ab:
                    rec["abstract"] = ab
                    enriched = True
                    has_abs = True
        except Exception:
            pass

    # 2. If still missing real DOI or abstract, search OpenAlex by exact title
    if (not has_real_id or not has_abs) and rec["title"]:
        try:
            time.sleep(0.15)
            r = S_PROXY.get(
                "https://api.openalex.org/works",
                params={"search": rec["title"], "per-page": 3},
                headers=HDR,
                timeout=15,
            )
            if r.status_code == 200:
                nt = norm_title(rec["title"])
                for w in r.json().get("results", []):
                    if norm_title(w.get("display_name") or "") == nt:
                        if not has_real_id and w.get("doi"):
                            rec["doi_or_arxiv"] = w["doi"]
                            has_real_id = True
                            enriched = True
                        if not has_abs:
                            ab = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                            if ab:
                                rec["abstract"] = ab
                                has_abs = True
                                enriched = True
                        break
        except Exception:
            pass

    # 3. Fallback Crossref by title/DOI
    if (not has_real_id or not has_abs) and rec["title"]:
        try:
            time.sleep(0.15)
            r = S_PROXY.get(
                "https://api.crossref.org/works",
                params={"query.title": rec["title"], "rows": 3},
                headers=HDR,
                timeout=15,
            )
            if r.status_code == 200:
                nt = norm_title(rec["title"])
                for it in r.json().get("message", {}).get("items", []):
                    t_list = it.get("title") or []
                    if t_list and norm_title(t_list[0]) == nt:
                        if not has_real_id and it.get("DOI"):
                            rec["doi_or_arxiv"] = "https://doi.org/" + it["DOI"]
                            has_real_id = True
                            enriched = True
                        if not has_abs and it.get("abstract"):
                            ab = re.sub(r"<[^>]+>", " ", it["abstract"])
                            ab = re.sub(r"\s+", " ", ab).strip()
                            if ab:
                                rec["abstract"] = ab
                                has_abs = True
                                enriched = True
                        break
        except Exception:
            pass
    return rec, enriched


DEV10 = [
    {"id": "D1", "name": "Packhauser 2023 PriCheXy-Net", "doi": "10.1007/978-3-031-43898-1_26", "arxiv": "", "title_kw": "prichexy"},
    {"id": "D2", "name": "LAPIS 2026", "doi": "", "arxiv": "2610.40722", "title_kw": "lapis"},
    {"id": "D3", "name": "Packhauser 2022 Sci Rep", "doi": "10.1038/s41598-022-19045-3", "arxiv": "", "title_kw": "deep learning-based patient re-identification is able to circumvent"},
    {"id": "D4", "name": "Schwarz 2019 NEJM", "doi": "10.1056/nejmc1908881", "arxiv": "", "title_kw": "identification of anonymous mri research participants with face-recognition"},
    {"id": "D5", "name": "Schwarz 2021 NeuroImage", "doi": "10.1016/j.neuroimage.2021.117845", "arxiv": "", "title_kw": "changing the face of neuroimaging research"},
    {"id": "D6", "name": "Fast Refacing MR Images 2023", "doi": "", "arxiv": "2305.16922", "title_kw": "fast refacing mr images"},
    {"id": "D7", "name": "Nebbia 2025 npj Digit Med", "doi": "10.1038/s41746-025-01801-0", "arxiv": "", "title_kw": "foundation models"},
    {"id": "D8", "name": "Bajar 2026", "doi": "", "arxiv": "2610.20494", "arxiv_alt": "", "title_kw": "bajar"},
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
    {"id": "V7", "name": "TransECG 2025", "doi": "", "arxiv": "2503.13495", "title_kw": "transeceg" if False else "transeCg".lower()},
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
    print("LOCK VERIFIED:", json.dumps(verified_hashes, indent=2))

    # 1. Load original 920 records (read-only)
    orig_rows = []
    with open(ORIG_DIR / "I2_DEDUP_CANDIDATES.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            orig_rows.append(dict(row))
    print(f"Loaded original corpus: {len(orig_rows)} records")

    # 2. Execute 3 locked supplemental queries across PubMed, arXiv, OpenAlex
    search_log = {
        "osf_doi": "https://doi.org/10.17605/OSF.IO/DUSXQ",
        "amended_run_id": "run_20261208T0205Z_d2_nc_I2r_v1",
        "executed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lock_sha256_verified": verified_hashes,
        "original_corpus_count": len(orig_rows),
        "supplemental_queries": [],
    }
    supp_rows = []
    for q in QUERIES:
        pm_tot, pm_recs = fetch_pubmed(q)
        ax_tot, ax_recs = fetch_arxiv(q)
        oa_tot, oa_recs = fetch_openalex(q)
        print(f"{q['id']}: PubMed={pm_tot} (got {len(pm_recs)}), arXiv={ax_tot} (got {len(ax_recs)}), OpenAlex={oa_tot} (got {len(oa_recs)})")
        search_log["supplemental_queries"].append({
            "query_id": q["id"],
            "raw_locked_string": q["raw_string"],
            "pubmed": {"query": q["pubmed"], "total_reported": pm_tot, "retrieved": len(pm_recs)},
            "arxiv": {"query": q["arxiv"], "total_reported": ax_tot, "retrieved_in_window": len(ax_recs)},
            "openalex": {"query": q["openalex"], "total_reported": oa_tot, "retrieved": len(oa_recs)},
        })
        supp_rows.extend(pm_recs)
        supp_rows.extend(ax_recs)
        supp_rows.extend(oa_recs)

    search_log["supplemental_raw_total"] = len(supp_rows)

    # 3. Merge + Enrich missing DOI/abstract + Deduplicate
    combined = []
    for r in orig_rows:
        r_copy = dict(r)
        r_copy["origin_batch"] = "original_920"
        combined.append(r_copy)
    for r in supp_rows:
        r_copy = dict(r)
        r_copy["cand_id"] = ""
        r_copy["origin_batch"] = "supplemental"
        combined.append(r_copy)

    # First pass dedup by normalized DOI/arXiv & normalized title
    seen_id = {}
    seen_title = {}
    deduped = []
    dup_count = 0
    for rec in combined:
        nid = norm_doi_or_arxiv(rec.get("doi_or_arxiv", ""))
        nt = norm_title(rec.get("title", ""))
        if not nt:
            continue
        existing_idx = None
        if (nid.startswith("doi:") or nid.startswith("arxiv:")) and nid in seen_id:
            existing_idx = seen_id[nid]
        elif nt in seen_title:
            existing_idx = seen_title[nt]

        if existing_idx is not None:
            dup_count += 1
            # Merge richer abstract/DOI if original lacked it
            ex = deduped[existing_idx]
            if not (ex.get("abstract") or "").strip() and (rec.get("abstract") or "").strip():
                ex["abstract"] = rec["abstract"]
            ex_nid = norm_doi_or_arxiv(ex.get("doi_or_arxiv", ""))
            if not (ex_nid.startswith("doi:") or ex_nid.startswith("arxiv:")) and (nid.startswith("doi:") or nid.startswith("arxiv:")):
                ex["doi_or_arxiv"] = rec["doi_or_arxiv"]
                seen_id[nid] = existing_idx
            # Append source tag
            if rec["source"] not in ex["source"]:
                ex["source"] = ex["source"] + ";" + rec["source"]
        else:
            idx = len(deduped)
            deduped.append(rec)
            if nid.startswith("doi:") or nid.startswith("arxiv:"):
                seen_id[nid] = idx
            seen_title[nt] = idx

    # Enrich records that still lack a real DOI/arXiv or lack an abstract
    enriched_count = 0
    for i, rec in enumerate(deduped):
        rec2, did = enrich_missing_doi_or_abstract(rec)
        if did:
            enriched_count += 1
        deduped[i] = rec2

    # Second pass dedup in case DOI enrichment uncovered duplicates
    seen_id2 = {}
    seen_title2 = {}
    final_deduped = []
    dup_count2 = 0
    for rec in deduped:
        nid = norm_doi_or_arxiv(rec.get("doi_or_arxiv", ""))
        nt = norm_title(rec.get("title", ""))
        existing_idx = None
        if (nid.startswith("doi:") or nid.startswith("arxiv:")) and nid in seen_id2:
            existing_idx = seen_id2[nid]
        elif nt in seen_title2:
            existing_idx = seen_title2[nt]
        if existing_idx is not None:
            dup_count2 += 1
            ex = final_deduped[existing_idx]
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

    # Assign cand_id (preserve C0001..C0920 for original, S0001.. for new)
    s_counter = 1
    no_abs_count = 0
    for rec in final_deduped:
        if not rec.get("cand_id"):
            rec["cand_id"] = f"S{s_counter:04d}"
            s_counter += 1
        if not (rec.get("abstract") or "").strip():
            no_abs_count += 1

    # Write merged I2_DEDUP_CANDIDATES.csv
    fieldnames = ["cand_id", "source", "origin_batch", "year", "first_author", "title", "venue", "venue_type", "doi_or_arxiv", "abstract"]
    out_csv = I2R_DIR / "I2_DEDUP_CANDIDATES.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in final_deduped:
            w.writerow({k: rec.get(k, "") for k in fieldnames})

    search_log["deduplication"] = {
        "combined_before_dedup": len(combined),
        "duplicates_removed_pass1": dup_count,
        "records_enriched_via_openalex_crossref": enriched_count,
        "duplicates_removed_pass2": dup_count2,
        "total_unique_after_merge": len(final_deduped),
        "net_new_records_added": len(final_deduped) - len(orig_rows),
        "remaining_missing_abstract_count": no_abs_count,
    }
    (I2R_DIR / "I2_SEARCH_LOG.json").write_text(json.dumps(search_log, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Evaluate Sentinel Recall on Dev-10 and Val-11 (+ Buffer B1)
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
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_size": len(final_deduped),
        "dev10": {"hits": dev_hits, "total": dev_n, "recall_pct": dev_pct, "details": dev_details},
        "val11_core": {"hits": val_hits, "total": val_n, "recall_pct": val_pct, "details": val_details},
        "buffer_non_empirical": {"hits": buf_hits, "total": buf_n, "recall_pct": buf_pct, "details": buf_details},
        "binding_gate_threshold_pct": 90.0,
        "BINDING_GATE_PASS": gate_pass,
        "action": "PROCEED_TO_DUAL_LLM_SCREENING" if gate_pass else "HALT_IMMEDIATELY_RETURN_TO_PI",
    }
    (I2R_DIR / "I2r_RECALL_REPORT.json").write_text(json.dumps(recall_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RECALL SUMMARY ===")
    print(f"Total merged unique candidates: {len(final_deduped)} (net new: +{len(final_deduped) - len(orig_rows)}, missing abs: {no_abs_count})")
    print(f"Dev-10 Recall : {dev_hits}/{dev_n} ({dev_pct}%)")
    for d in dev_details:
        print(f"  [{ 'HIT ' if d['hit'] else 'MISS' }] {d['id']} {d['name']} -> {d['matched_cand_id']} ({d['matched_source']})")
    print(f"Val-11 Recall : {val_hits}/{val_n} ({val_pct}%)  |  BINDING GATE (>=90%): {'PASS' if gate_pass else 'FAIL -> HALT!'}")
    for v in val_details:
        print(f"  [{ 'HIT ' if v['hit'] else 'MISS' }] {v['id']} {v['name']} -> {v['matched_cand_id']} ({v['matched_source']})")
    print(f"Buffer B1     : {buf_hits}/{buf_n} ({buf_pct}%) [NOT counted in gate]")


if __name__ == "__main__":
    main()
