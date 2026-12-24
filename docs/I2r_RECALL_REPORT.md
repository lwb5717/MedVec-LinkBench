# Track I2r Sentinel Recall Report — ROUND 2 BINDING GATE PASSED (`11/11 = 100.0%`)

- **Run ID**: `run_20261208T0205Z_d2_nc_I2r_v1`
- **OSF Preregistration**: `https://doi.org/10.17605/OSF.IO/DUSXQ`
- **Round 1 Evaluated (UTC)**: `2026-12-08T04:42:49Z` (`Dev-10 = 10/10`, `Val-11 = 7/11 = 63.64% < 90%` → HALT)
- **Round 2 Evaluated (UTC)**: `2026-12-08T11:53:16Z` (PI Option B authorization completing `I2_AMENDED_PROTOCOL.md` §1.3 modality coverage)
- **Lock SHA256 Verification (100% Match)**:
  - `I2_VAL_SENTINEL_SET_LOCKED.md`: `da0b86a6abf08ef394df005cb683f02879fe785621accf0f77d5f889a7a4b51a`
  - `I2_SUPPLEMENTAL_SEARCH_STRINGS_LOCKED.md` (Round 1, Q1–Q3): `84c0708646a4c79142d6ff9103b5afa523339152310e2649f89df3a544cd6178`
  - `I2_SUPPLEMENTAL_SEARCH_STRINGS_ROUND2_LOCKED.md` (Round 2, Q4–Q6): `665dee57c61d4e27f359e6858bef202eb785dca860b1e1136c1e2b8895fdc508`
- **Combined Deduplicated Corpus** (`I2_DEDUP_CANDIDATES_ROUND2.csv`): **`6,005` unique records** (`920` original + `154` net new Round 1 = `1,074` + `6,079` raw Round 2 → `+4,931` net new after deduplication and Semantic Scholar/Crossref enrichment; **`552`** records remain without abstract and must follow `PASS_NO_ABSTRACT`).

---

## 1. Binding Gate Verdict (Round 1 vs. Round 2)

| Sentinel Set | Round 1 (Original + Q1–Q3, `n=1,074`) | Round 2 (+ Q4–Q6, `n=6,005`) | Role | Outcome |
|---|---:|---:|---|---|
| **Dev-10** (`I2_AMENDED_PROTOCOL.md` §1.1) | 10 / 10 (100.00%) | **10 / 10 (100.00%)** | Development set | Diagnostic only |
| **Val-11 Core** (`I2_VAL_SENTINEL_SET_LOCKED.md`) | 7 / 11 (63.64%) — FAIL | **11 / 11 (100.00%)** | **Blind Validation Set (Binding Gate `≥ 90%`)** | **PASS → Awaiting PI Confirmation Before Re-Screening** |
| Buffer `B1` (non-empirical) | 1 / 1 (100.00%) | 1 / 1 (100.00%) | Excluded from gate | Informational only |

---

## 2. Per-Database Hit Counts (Round 1 + Round 2)

| Round / Query ID | PubMed (reported / retrieved) | arXiv (reported / in-window 2018–2026) | OpenAlex (reported / retrieved) |
|---|---:|---:|---:|
| R1 `Q1_mri_defacing` | 47 / 47 | 5 / 4 | 82 / 82 |
| R1 `Q2_fm_vlm_linkage` | 4 / 4 | 9 / 9 | 27 / 27 |
| R1 `Q3_cxr_anon` | 3 / 3 | 8 / 8 | 70 / 70 |
| **Round 1 Subtotal** (`I2_SEARCH_LOG.json`) | **54 / 54** | **22 / 21** | **179 / 179** |
| R2 `Q4_fundus_deid` | 113 / 112 | 24 / 23 | 687 / 687 |
| R2 `Q5_ecg_ppg_biometric` | 486 / 486 | 185 / 180 | 3,592 / 3,592 |
| R2 `Q6_pathology_wsi` | 147 / 147 | 69 / 69 | 783 / 783 |
| **Round 2 Subtotal** (`I2_SEARCH_LOG_ROUND2.json`) | **746 / 745** | **278 / 272** | **5,062 / 5,062** |

---

## 3. Dev-10 Per-Paper Recall After Round 2 (`10 / 10 = 100.00%`)

| ID | Study | DOI / arXiv | Status | Matched `cand_id` | Source(s) |
|---|---|---|---|---|---|
| D1 | Packhäuser 2023 *PriCheXy-Net* | `10.1007/978-3-031-43898-1_26` | **HIT** | `C0919` | `MICCAI_OpenAlex;Supp_arXiv_Q3;Supp_OpenAlex_Q3` |
| D2 | LAPIS 2026 | `arXiv:2610.40722` | **HIT** | `C0224` | `arXiv;Supp_arXiv_Q3;Supp_OpenAlex_Q3` |
| D3 | Packhäuser 2022 *Sci. Rep.* | `10.1038/s41598-022-19045-3` | **HIT** | `C0197` | `PubMed;Supp_arXiv_Q3;Supp_OpenAlex_Q3` |
| D4 | Schwarz 2019 *NEJM* | `10.1056/nejmc1908881` | **HIT** | `S0037` | `Supp_PubMed_Q1;Supp_OpenAlex_Q1` |
| D5 | Schwarz 2021 *NeuroImage* | `10.1016/j.neuroimage.2021.117845` | **HIT** | `S0032` | `Supp_PubMed_Q1` |
| D6 | Fast Refacing MR Images 2023 | `arXiv:2305.16922` | **HIT** | `C0298` | `arXiv;Supp_PubMed_Q1;Supp_arXiv_Q1;Supp_OpenAlex_Q1` |
| D7 | Nebbia 2025 *npj Digit. Med.* | `10.1038/s41746-025-01801-0` | **HIT** | `C0070` | `PubMed` |
| D8 | Bajar 2026 | `arXiv:2610.20494` | **HIT** | `C0225` | `arXiv;Supp_arXiv_Q2;Supp_OpenAlex_Q2` |
| D9 | Tayebi Arasteh 2026 | `arXiv:2606.02276` | **HIT** | `S0081` | `Supp_arXiv_Q2;Supp_OpenAlex_Q2` |
| D10 | Wang 2025 *IEEE EMBC* | `10.1109/embc58623.2025.11253028` | **HIT** | `C0099` | `PubMed;SuppR2_PubMed_Q5;SuppR2_OpenAlex_Q5` |

---

## 4. Blind Val-11 Core Per-Paper Recall After Round 2 (`11 / 11 = 100.00%` — PASS)

| ID | Study | DOI / arXiv | Round 1 | Round 2 | Matched `cand_id` | Source(s) |
|---|---|---|---|---|---|---|
| V1 | Schwarz 2023 *NeuroImage* | `10.1016/j.neuroimage.2023.120199` | HIT | **HIT** | `S0022` | `Supp_PubMed_Q1;Supp_OpenAlex_Q1` |
| V2 | Macpherson 2023 *Radiology: AI* | `10.1148/ryai.230019` | HIT | **HIT** | `C0172` | `PubMed` |
| V3 | Tian 2025 *ICCV* | `arXiv:2507.21703` | HIT | **HIT** | `C0267` | `arXiv;Supp_arXiv_Q2;Supp_OpenAlex_Q2` |
| V4 | Ghaffary & Moghaddam 2025 *IMAVIS* | `10.1016/j.imavis.2025.105849` | MISS | **HIT** | `R2_0118` | `SuppR2_OpenAlex_Q4_fundus_deid` |
| V5 | Macierzanka 2025 *Eur Heart J Digit Health* | `10.1093/ehjdh/ztaf011` | MISS | **HIT** | `R2_0831` | `SuppR2_PubMed_Q5;SuppR2_OpenAlex_Q5` |
| V6 | Zhu 2026 *IEEE CHASE* | `10.1109/chase69719.2026.00030` | MISS | **HIT** | `R2_1285` | `SuppR2_OpenAlex_Q5_ecg_ppg_biometric` |
| V7 | TransECG 2025 | `arXiv:2503.13495` | HIT | **HIT** | `C0275` | `arXiv;SuppR2_arXiv_Q5` |
| V8 | Aguelal & Palmieri 2025 *IEEE CBMS* | `10.1109/cbms65348.2025.00095` | HIT | **HIT** | `C0343` | `IEEE_OpenAlex;SuppR2_OpenAlex_Q5` |
| V9 | Tian 2025 *MaMI* (*CVPR*) | `arXiv:2503.08173` | HIT | **HIT** | `C0274` | `arXiv;Supp_arXiv_Q2;Supp_OpenAlex_Q2` |
| V10 | Engelmann 2026 *npj Digit. Med.* | `10.1038/s41746-026-02440-9` | HIT | **HIT** | `C0082` | `PubMed;Supp_PubMed_Q2;Supp_OpenAlex_Q2` |
| V11 | Holub 2023 *Nat. Commun.* | `10.1038/s41467-023-37991-y` | MISS | **HIT** | `R2_4277` | `SuppR2_PubMed_Q6;SuppR2_OpenAlex_Q6` |

*(Buffer `B1` Santos 2026 `10.1038/s41746-026-02533-5`: HIT `1/1`, explicitly NOT counted toward the binding empirical gate.)*

---

## 5. Practical Note for PI Confirmation Before Re-Screening
- The merged deduplicated corpus is **`6,005` unique candidates** (of which **`552`** have missing abstracts and per red line must go `PASS_NO_ABSTRACT` directly to full-text screening).
- Per Step 5, execution is **paused here** awaiting PI confirmation before launching dual independent LLM title/abstract screening on all `6,005` candidates.
