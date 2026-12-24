# I2 Supplemental Search Strings (LOCKED) — Track I2r

> **Status**: **LOCKED 2026-12-08 (UTC)**. Designed **exclusively from `Dev-10`** (per `I2_AMENDED_PROTOCOL.md` §1.4). **Never derived from, nor adjusted against, the blind Validation Sentinel Set.**
> **Scope**: these supplemental queries are UNION-ed onto the original 920-record deduplicated corpus (`I2_DEDUP_CANDIDATES.csv`). Recall is evaluated on **both** `Dev-10` and the locked `Val` set; the **binding gate is Val recall ≥ 90%**.

---

## Locked Query Set (PubMed + arXiv + OpenAlex)

1. **MRI / neuroimaging de-facing & re-identification**
   `("face recognition" OR "defacing" OR "refacing") AND ("MRI" OR "neuroimaging") AND ("identification" OR "re-identification" OR "privacy")`

2. **Foundation-model / vision-language linkage**
   `("foundation model" OR "vision-language") AND ("re-identification" OR "linkage") AND ("medical" OR "radiology" OR "chest X-ray" OR "MRI")`

3. **Chest-radiograph anonymization / de-identification**
   `("anonymization" OR "de-identification") AND ("chest radiograph" OR "chest X-ray") AND ("re-identification" OR "patient")`

## Execution Notes (locked)

- Databases: **PubMed**, **arXiv** (title/abstract), **OpenAlex**. Same query applied per database where syntax permits; record raw per-database hit counts.
- Merge with `I2_DEDUP_CANDIDATES.csv`; deduplicate on normalized title + DOI (Crossref/OpenAlex/Semantic Scholar fallback for missing abstracts).
- **No keyword-rule screening** (see Deviation Log Defect #1). Missing-abstract records → `PASS_NO_ABSTRACT` → full-text screening.
- Do **NOT** edit, add, or drop any query based on observed recall. Any needed change = halt + log deviation + return to PI.
