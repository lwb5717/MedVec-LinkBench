# I2 Supplemental Search Strings — ROUND 2 (LOCKED) — Track I2r

> **Status**: **LOCKED 2026-12-08 (UTC)**. Authorized by PI (Option B) after the round-1 binding-gate FAIL: Dev-10 `10/10` (100.0%), blind Val-11 `7/11` (63.64%) `< 90%` — see `I2r_RECALL_REPORT.md`.
> **Deviation / justification (NOT Val-derived)**: round-1 queries (`I2_SUPPLEMENTAL_SEARCH_STRINGS_LOCKED.md`, protocol §1.4) covered three themes — MRI/neuro de-facing, FM/VLM linkage, and CXR anonymization — but left three modalities under-covered that are explicitly named among the **pre-specified candidate sources** in `I2_AMENDED_PROTOCOL.md` §1.3: **fundus / retinal** (source #2), **ECG / physiological-signal biometrics** (sources #3–#4), and **pathology whole-slide imaging** (source #5). This round completes §1.3 coverage. The three queries below are broad modality-coverage queries drawn from those sources; they were **NOT** derived from, nor keyword-targeted at, any individual Validation Sentinel Set record.
> **Scope**: these 3 queries are UNION-ed onto the round-1 locked set (6 total). Their hits are merged with the round-1 merged corpus and deduplicated. Recall is re-evaluated on **both** Dev-10 and Val-11; **binding gate remains Val recall ≥ 90%**.

---

## Locked Round-2 Query Set (PubMed + arXiv + OpenAlex)

4. **Fundus / retinal / ophthalmic de-identification**
   `("fundus" OR "retinal" OR "retina" OR "ophthalmology") AND ("de-identification" OR "anonymization" OR "privacy") AND ("re-identification" OR "patient" OR "identification")`

5. **ECG / physiological-signal biometric re-identification & privacy**
   `("ECG" OR "electrocardiogram" OR "electrocardiography" OR "photoplethysmography" OR "PPG") AND ("re-identification" OR "de-anonymization" OR "biometric" OR "privacy" OR "linkage")`

6. **Pathology whole-slide-image privacy**
   `("whole slide image" OR "whole-slide" OR "digital pathology" OR "histopathology") AND ("privacy" OR "re-identification" OR "de-identification" OR "anonymization")`

## Execution Notes (locked)

- Databases: **PubMed**, **arXiv** (title/abstract), **OpenAlex**. Same per-database syntax and raw hit-count logging as round 1.
- Merge with the round-1 merged corpus (1,074 records); deduplicate on normalized title + DOI (Crossref/OpenAlex/Semantic Scholar fallback for missing abstracts).
- **No keyword-rule screening**; missing-abstract records → `PASS_NO_ABSTRACT` → full-text screening.
- Do **NOT** edit, add, or drop any query in either round. Any needed change = halt + log deviation + return to PI.
