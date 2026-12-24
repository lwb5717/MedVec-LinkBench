# MedVec-LinkBench (v2.0)

Official benchmark, attack/defense evaluation suite, scoping-audit records, governance-policy table, and figure-reproduction codebase for:

> **Identity linkability and privacy evaluation pitfalls in medical foundation model embeddings**  
> *(Submitted to npj Digital Medicine)*

---

## Pre-Registrations (OSF)

All confirmatory hypotheses, data splits, frozen model pairs, and verbatim pass/fail gates were publicly locked prior to evaluating sealed holdout cohorts:

- **Confirmatory linkage & post-hoc defense audit**: [https://doi.org/10.17605/OSF.IO/C2TSH](https://doi.org/10.17605/OSF.IO/C2TSH)
- **Cross-cart 12-lead ECG temporal-separation audit ($N=40{,}000$)**: [https://doi.org/10.17605/OSF.IO/V37WB](https://doi.org/10.17605/OSF.IO/V37WB)
- **PRISMA-ScR systematic scoping audit ($6{,}005 \to 1{,}520 \to m=303$)**: [https://doi.org/10.17605/OSF.IO/DUSXQ](https://doi.org/10.17605/OSF.IO/DUSXQ)

---

## Repository Structure

```text
MedVec-LinkBench/
├── README.md
├── LICENSE                         # MIT License + ODbL v1.0 attribution notice
├── DATA_ACCESS.md                  # Official repositories & licenses for all 5 public cohorts
├── ENVIRONMENT.json                # Locked Python / PyTorch / library versions
├── requirements_locked.txt         # Pinned Python dependencies
├── SHA256SUMS.txt                  # Checksums for all released artifacts
├── assets/
│   └── panelA_med_illustration.jpg # Editorial medical artwork for Fig. 1a
├── code/                           # Confirmatory, temporal, defense, scoping & governance scripts
│   ├── sealed_guard.py             # Cryptographic holdout guard (S0)
│   ├── sealed_guard_s1.py          # Temporal holdout guard (S1)
│   ├── c3_1_grape_3tier.py         # GRAPE longitudinal fundus direct replication
│   ├── c3_2a_nih_sealed_prep_and_extract.py
│   ├── c3_2b_nih_sealed_c3.py      # Sealed NIH ChestX-ray14 confirmatory audit
│   ├── c3_3a_mimic_ecg_prep_and_extract.py
│   ├── c3_3b_mimic_ecg_c3.py       # Cross-cart MIMIC-IV-ECG confirmatory audit
│   ├── c4_confirmatory_defense.py  # Post-hoc defense audit (H-C4-1/2/3)
│   ├── run_bridge_curve_and_sens.py# H-C4-1 paired-bridge curve (N=25..full) + analytic Gaussian eps
│   ├── i1c_prime_run_40k.py        # 40,000-patient cross-cart ECG temporal audit (>3 yr)
│   ├── i2r_*.py & i2_adjudication.py # PRISMA-ScR scoping search, dual-LLM screening & adjudication
│   ├── i3b_build_dua_table_and_summary.py # 19-policy / 32-dataset verbatim DUA audit
│   ├── f1_independent_repro.py     # Scratch NumPy/SciPy implementation verification (11/11)
│   └── f2_sealed_and_leakage_audit.py # Forensic zero-overlap & zero-sealed-read audit
├── scripts/
│   └── reproduce_all_figures.py    # 1-command reproduction of all 6 publication figures (1:1 A4)
├── frozen_results/                 # Aggregate JSONs & coding CSVs (zero raw data / zero patient IDs)
├── figures/                        # Publication vector PDFs + PNGs (Figs. 1-6) + Graphical Abstract
├── tables/                         # LaTeX tables (Tables 1-3 & Supplementary Tables S1-S9)
└── docs/                           # Pre-registration receipts, deviation log, protocols & reporting summary
```

---

## Quickstart: Reproduce All 6 Manuscript Figures

No raw clinical data or GPU is required to verify every aggregate metric and regenerate all 6 publication figures (`figures/fig1`–`fig6`) from `frozen_results/`:

```bash
pip install numpy matplotlib pillow
python3 scripts/reproduce_all_figures.py
```

Verify file integrity against frozen checksums:

```bash
sha256sum -c SHA256SUMS.txt
```

---

## Key Headline Findings (Aggregate Summary)

| Pillar | Primary Finding | Source Artifact |
|---|---|---|
| **Modality- & acquisition-conditional linkability** | Cross-cart MIMIC-IV-ECG: normalized signal statistics (`0.9363`) surpass cross-model aligners (`0.8090`, $+12.73$~pp mean; $\Delta_{\mathrm{NI}}=+10.86$~pp; Rank-1 `0.268` vs `0.013`). Longitudinal GRAPE fundus: no FM beats ImageNet ResNet10t (`p=0.235`). Same-view sealed NIH CXR: joint AUC gate fails (`1/2` pairs, trivial ceiling `0.931`) despite $3.7\times$ Rank-1 (`0.674` vs `0.182`). | `frozen_results/C3_*.json` |
| **Longitudinal persistence ($N=40{,}000$)** | Cross-cart ECG linkability persists well above chance beyond 3 years (`0.923` trivial; `0.799` cross-model). | `frozen_results/I1c_PRIME_FINAL_RESULTS.json` |
| **Post-hoc defense pitfalls** | Static-key BioHash & IoM-URP appear near chance (`~0.50`) zero-shot yet collapse by `+15` to `+26` pp from just `N=25–50` paired cross-key records (up to `+47` pp at full FIT) with zero key compromise. Linear erasers fail within `<=2` pp diagnostic loss; isotropic Gaussian noise (`sigma<=0.4`) yields vacuous analytic `eps>=33`; quantized bottleneck fails gate. | `frozen_results/C4_*.json`, `BRIDGE_CURVE_AND_SENS_SUMMARY.json` |
| **Field evaluation & DUA governance** | PRISMA-ScR audit (`6,005 -> 1,520 -> m=303`): `34.6%` (`9/26`) medical imaging vs `78.0%` (`184/236`) biosignals report quantitative identity metrics. Verbatim DUA audit (`19` policies, `16` verbatim): `8/16` ban re-ID, `0/16` distinguish internal defensive audits. | `frozen_results/I2_FULLTEXT_*.json`, `I3_DUA_TABLE.csv` |

---

## Ethics & Non-Redistribution Notice

- **Zero raw clinical data, zero patient identifiers, and zero model weights** are redistributed in this repository. All original datasets must be downloaded directly from their official repositories under their respective licenses (see `DATA_ACCESS.md`).
- In strict compliance with data-use governance, the cryptographically sealed CheXpert holdout ($N=24{,}352$ patients) remains untouched (zero reads) pending written Research Use Agreement clarification from Stanford AIMI.
- Code is released under the **MIT License**, with **ODbL v1.0 Share-Alike** attribution for MIMIC-IV-ECG derivative index scripts (see `LICENSE`).
