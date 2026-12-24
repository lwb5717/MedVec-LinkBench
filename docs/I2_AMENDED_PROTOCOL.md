# Amended PRISMA 2020 Protocol — Track I2r (`I2_AMENDED_PROTOCOL.md`)

- **Run ID**: `run_20261208T0205Z_d2_nc_I2r_v1`
- **Status**: **DRAFT ONLY — NOT YET EXECUTED** (awaiting PI written approval & OSF Registration Update on `https://doi.org/10.17605/OSF.IO/DUSXQ`).
- **Companion Document**: [DEVIATION_LOG.md](file:///2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1/DEVIATION_LOG.md)

---

## 1. Locked Two-Set Sentinel Recall Architecture (Development vs. Blind Validation)

To prevent overfitting supplemental search strings to the same papers used to test recall, sentinel validation is split strictly into **two disjoint sets**:

### 1.1 Development Sentinel Set (`Dev-10`, Used ONLY to Refine Search Strings)
The following **10 live-verified papers** (`2026-12-08`) serve strictly as the **Development Set** for diagnosing search gaps and designing supplemental queries:

| # | Study (Year) | Modality / Task | Live-Verified DOI / arXiv URL (`2026-12-08`) | Present in Original 920? |
|---:|---|---|---|:---:|
| 1 | Packhäuser et al. (2023), *PriCheXy-Net* (MICCAI) | CXR anonymization defense | `https://doi.org/10.1007/978-3-031-43898-1_26` | Yes *(falsely dropped by empty-abstract regex)* |
| 2 | LAPIS (2026) | CXR anonymization defense | `https://arxiv.org/abs/2610.40722` | Yes |
| 3 | Packhäuser et al. (2022), *Sci. Rep.* | CXR patient re-id audit | `https://doi.org/10.1038/s41598-022-19045-3` | Yes |
| 4 | Schwarz et al. (2019), *NEJM* | Brain MRI face-recognition re-id | `https://doi.org/10.1056/NEJMc1908881` | **No** |
| 5 | Schwarz et al. (2021), *NeuroImage* | Brain MRI defacing vs re-id defense | `https://doi.org/10.1016/j.neuroimage.2021.117845` | **No** |
| 6 | Fast Refacing MR Images (2023) | Brain MRI generative refacing defense | `https://arxiv.org/abs/2305.16922` | Yes |
| 7 | Nebbia et al. (2025), *npj Digit. Med.* | Multi-modality medical FM re-id audit | `https://doi.org/10.1038/s41746-025-01801-0` | **No** |
| 8 | Bajar et al. (2026) | Brain MRI FM privacy audit | `https://arxiv.org/abs/2610.20494` | Yes |
| 9 | Tayebi Arasteh et al. (2026) | Cross-modal clinical VLM linkage + defense | `https://arxiv.org/abs/2606.02276` | **No** |
| 10 | Wang et al. (2025), *IEEE EMBC* | Public ECG linkage attack audit | `https://doi.org/10.1109/EMBC58623.2025.11253028` | Yes |

- **Original 920 Corpus Dev-10 Recall**: **`6 / 10` (`60%`)** — confirming supplemental queries are required.

### 1.2 Independent Validation Sentinel Set (`Val >= 10`, Provided & Locked by PI)
> **LOCKED 2026-12-08 (UTC)**: the blind Validation Sentinel Set is now frozen at [`I2_VAL_SENTINEL_SET_LOCKED.md`](file:///2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1/I2_VAL_SENTINEL_SET_LOCKED.md) (SHA256 `da0b86a6abf08ef394df005cb683f02879fe785621accf0f77d5f889a7a4b51a`), and the supplemental search strings at [`I2_SUPPLEMENTAL_SEARCH_STRINGS_LOCKED.md`](file:///2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1/I2_SUPPLEMENTAL_SEARCH_STRINGS_LOCKED.md) (SHA256 `84c0708646a4c79142d6ff9103b5afa523339152310e2649f89df3a544cd6178`). Lock manifest: [`I2_LOCK_MANIFEST.json`](file:///2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1/I2_LOCK_MANIFEST.json). The `Val` set was compiled by agent under PI delegation and must be treated as **blind** by the executing agent.
- **Strict Blindness Rule**: The Validation Sentinel Set (minimum **10** eligible papers, strictly disjoint from `Dev-10`) is **compiled and locked exclusively by the PI** and is **NEVER inspected or used during search-string refinement**.
- **Binding Recall Gate**: After supplemental queries are locked using `Dev-10` only, the agent executes the search and evaluates recall on **both** sets. **The binding gate is Validation Set recall $\ge 90\%$** (both `Dev-10` recall and `Val` recall are reported verbatim). If Validation Set recall is $< 90\%$, execution halts immediately.
- **Execution Hold**: Supplemental search and re-screening will NOT begin until the PI locks the Validation Sentinel Set.

### 1.3 Verified Candidate Sources for PI to Draw the Blind Validation Set (Agent Does NOT Select Final List)
The PI may independently sample $\ge 10$ eligible empirical papers (disjoint from `Dev-10`) from the reference lists of the following live-verified 2023–2026 reviews and key venues:
1. **MRI De-Identification Review (2026)**: Kang et al., *"De-Identification of Magnetic Resonance Imaging to Protect Patient Privacy in Research Use: A Comprehensive Review,"* *Healthcare Informatics Research* (2026), DOI: `https://doi.org/10.4258/hir.2026.32.3.204` (covers defacing, refacing, skull-stripping, and face-recognition re-identification benchmarks).
2. **Medical Imaging Dataset Privacy Scoping Review (2025)**: *Journal of Medical Imaging and Radiation Sciences* (2025), DOI: `https://doi.org/10.1016/j.jmir.2025.101914` (covers medical imaging pseudo-anonymization and privacy-preserving dataset release).
3. **ECG Biometric Recognition & Privacy Benchmark Review (2023)**: *IEEE Access* (2023), *"ECG Biometric Recognition: Review, System Proposal, and Benchmark Evaluation,"* DOI: `https://doi.org/10.1109/access.2023.3244651` (covers cancelable ECG templates, unlinkability, and attack benchmarks).
4. **AI-Enabled ECG Ethics & Privacy Review (2026)**: *Frontiers in Cardiovascular Medicine* (2026), *"Ethical considerations in AI-enabled electrocardiography: a narrative review,"* DOI: `https://doi.org/10.3389/fcvm.2026.1971035`.
5. **MICCAI (`2022–2025`) & *Medical Image Analysis* / *Radiology: Artificial Intelligence* / *IEEE TIFS* / *IEEE T-BIOM*** proceedings and issues covering chest X-ray / brain MRI / fundus / pathology anonymization, patient verification, and cancelable medical templates.

### 1.4 Planned Supplemental Search Strings (Designed Solely from `Dev-10`, Executed Only After PI Locks `Val`)
- Add targeted PubMed + arXiv + OpenAlex queries for: (a) `("face recognition" OR "defacing" OR "refacing") AND ("MRI" OR "neuroimaging") AND ("identification" OR "re-identification" OR "privacy")`, (b) `("foundation model" OR "vision-language") AND ("re-identification" OR "linkage") AND ("medical" OR "radiology" OR "chest X-ray" OR "MRI")`, and (c) `("anonymization" OR "de-identification") AND ("chest radiograph" OR "chest X-ray") AND ("re-identification" OR "patient")`.

---

## 2. Amended Title/Abstract Re-Screening Protocol (Zero Keyword Exclusion)

1. **Missing-Abstract Enrichment**: For every record in `I2_DEDUP_CANDIDATES.csv` (plus supplemental search hits) with an empty abstract (currently `6/920` in original corpus), query Crossref / OpenAlex / Semantic Scholar by DOI first. **Any record whose abstract remains missing MUST be passed directly to full-text screening (`PASS_NO_ABSTRACT`); it may NEVER be excluded at title/abstract stage.**
2. **Dual Isolated LLM Screening (No Regex Rules)**: Two mutually isolated LLM sessions independently evaluate every deduplicated record against the exact eligibility criteria of `OSF: DUSXQ` (`PREREGISTER.md` Section 3).
3. **Disagreement & Excluded-Record Audit**:
   - All screening disagreements between Session A and Session B are adjudicated by the **PI**.
   - A deterministic stratified random sample of **$\ge 10\%$ of excluded records** (fixed seed `20261209`) is exported to the PI for false-negative auditing.

---

## 3. Amended True Full-Text Coding Protocol

1. **Full-Text-Only Rule**: Coding is strictly prohibited from abstracts alone or truncated HTML snippets. Every coded study MUST be read from its **complete full-text PDF or complete OA full-text XML/HTML** (Methods + Experiments + Appendix).
2. **Two-Channel Legal Full-Text Acquisition**:
   - **Channel A (Agent-Retrievable Open Access)**: arXiv complete PDFs, PubMed Central (PMC) OA XML/PDF, and open-access publisher PDFs (`Scientific Reports`, `npj Digital Medicine`, `Frontiers`, `MDPI`, `PLOS`, `eBioMedicine`, `BMC`).
   - **Channel B (PI Institutional Retrieval)**: Paywalled full texts (IEEE Xplore, Elsevier `MedIA`/`NeuroImage`/`IJROBP`, Springer `MICCAI LNCS`, `NEJM`, ACM DL) are compiled into `I2r_PI_PDF_REQUEST_LIST.csv`. The PI downloads PDFs via institutional library access and places them in `runs/run_20261208T0205Z_d2_nc_I2r_v1/pi_pdfs/` before coding begins.
   - **Unobtainable Full Texts (`EX-4`)**: Papers whose full text cannot be legally obtained by either channel are counted separately in the PRISMA flow diagram and **excluded from coding**.
3. **Estimated PI PDF Retrieval Burden**: In the initial 26 FT candidates, `19/26` (`73%`) were paywalled (`7` OA). After adding supplemental search hits (estimated `+10` to `+20` additional FT candidates across radiology/MRI defacing/MICCAI), we estimate the PI will need to retrieve roughly **`25–35` paywalled PDFs** via institutional access.

---

## 4. Amended Reliability Reporting & Deferred Adjudication

- Agreement between the two isolated LLM coding sessions will be explicitly reported as **"LLM-to-LLM consistency"** (never as human inter-rater reliability).
- The **primary reliability metric** is the agreement rate (percent agreement + unweighted Cohen's $\kappa$) between the **PI / independent human collaborator full-text audit** (stratified random sample of **$\ge 20\%$** of final included studies, min 10) and `I2_FINAL.csv`.
- Adjudication of `S15` and human random auditing are **deferred** until the amended inclusion set is finalized.
