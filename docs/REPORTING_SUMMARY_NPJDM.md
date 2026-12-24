# Nature Portfolio Reporting Summary — *npj Digital Medicine* (`v4`)

> Completed for manuscript *"Identity linkability and privacy evaluation pitfalls in medical foundation model embeddings"* (prepared per official *npj Digital Medicine* Life Sciences / Computational Reporting Summary fields).

---

## 1. Statistics & Software

- **Statistical tests used**: Patient-cluster paired bootstrap ($B=2{,}000$ resamples) for all confirmatory ROC-AUC, Rank-1, and diagnostic macro-AUC comparisons; Holm--Bonferroni family-wise error correction ($\alpha=0.05$) within each pre-registered hypothesis family; one-sided paired non-inferiority test for H-C3-2 ($\Delta_{\mathrm{NI}}\ge -2.0$~pp on 3-seed score-averaged ensemble AUCs); two-sided paired tests for all other confirmatory comparisons; exact Wilson 95\% confidence intervals for proportions in the scoping and data-governance audits; OLS (primary) and Deming (secondary) regression for the pre-registered four-bin temporal audit; Platt calibration and $C_{\mathrm{llr}}$ for open-set likelihood-ratio evaluation; exact analytic Gaussian mechanism calibration (Balle & Wang, ICML 2018) at $\Delta_2=2.0, \delta=10^{-5}$.
- **Software & versions**: Python 3.10, PyTorch, `timm`, HuggingFace `transformers`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `matplotlib`. All stochastic neural attackers and defenses used three locked seeds (`20261206`, `20261207`, `20261208`); splits used fixed seed `20261210`; scoping audit exclusion sampling used fixed seed `20261209` and full-text stratified sampling used seed `20261208`.
- **LLM usage disclosure**: Two isolated Gemini Flash tier sessions performed semantic title/abstract screening of $6{,}005$ deduplicated records (structured JSON schema, zero keyword/regex rules, Session B independently shuffled) and an isolated instance performed blind reliability re-coding of $60$ stratified records. All $153$ screening disagreements and $297$ retrieved full-text PDFs were verified by a human reviewer. No LLM was used to generate experimental data or credited as an author.

## 2. Data & Pre-Registration

- **Datasets analyzed (all publicly released, previously de-identified)**:
  1. NIH ChestX-ray14 (`https://nihcc.app.box.com/v/ChestXray-NIHCC`): Exploratory AP$\leftrightarrow$PA ($N=7{,}123$, TEST $1{,}426$); Confirmatory sealed same-view holdout ($N=6{,}179$, FIT $3{,}707$ / CAL $1{,}236$ / TEST $1{,}236$).
  2. MIMIC-IV-ECG v1.0 (`https://doi.org/10.13026/4nqg-sb35`, ODbL v1.0): Confirmatory strictly cross-cart cohort ($N=10{,}000$, FIT $6{,}000$ / CAL $2{,}000$ / TEST $2{,}000$; $40{,}000$ files SHA256-verified) + separate temporal-separation sealed cohort ($N=40{,}000$, $10{,}000$ per bin across T1--T4; $160{,}000$ files SHA256-verified).
  3. GRAPE Longitudinal Fundus (`https://doi.org/10.6084/m9.figshare.c.6406319.v1`, CC0 1.0): $N=144$ patients, $263$ eyes, $631$ images across 3 cameras.
  4. PTB-XL v1.0.3 (`https://doi.org/10.13026/x4td-x982`, CC BY 4.0): Exploratory multi-visit ECG ($N=2{,}111$, TEST $422$) + FIT source for zero-shot cross-institution transfer.
  5. ODIR-5K (`https://odir2019.grand-challenge.org/`): Exploratory bilateral fundus ($N=3{,}034$).
  6. Sealed CheXpert holdout ($N=24{,}352$ patients): Cryptographically sealed (`SEALED_HOLDOUT_MANIFEST.json`, SHA256 `57f43fc705ea...`) and held untouched (0 reads verified across $1{,}143$ post-registration files) pending written Research Use Agreement clarification from Stanford AIMI.
- **Public OSF Pre-Registrations**:
  - Confirmatory linkage & defense audit: `https://doi.org/10.17605/OSF.IO/C2TSH`
  - 40K cross-cart ECG temporal-separation audit: `https://doi.org/10.17605/OSF.IO/V37WB`
  - PRISMA-guided systematic scoping audit: `https://doi.org/10.17605/OSF.IO/DUSXQ`

## 3. Sample Size, Data Exclusions, Replication & Blinding

- **Sample size**: Determined by exhaustive inclusion of all eligible untouched multi-visit subjects in NIH ChestX-ray14 ($N=6{,}179$) and GRAPE ($N=144$), plus deterministic stratified draws of $N=10{,}000$ (confirmatory) and $N=40{,}000$ (temporal) strictly cross-cart subjects from $71{,}200$ eligible MIMIC-IV-ECG subjects; power analyses for the 40K temporal cohort were pre-registered in OSF `V37WB`.
- **Data exclusions**: All exclusion criteria were pre-registered prior to confirmatory execution: (i) patients touched in exploratory work were excluded prior to cryptographic sealing; (ii) credentialed cohorts with explicit non-linkage or LLM-API clauses (MIMIC-CXR, PadChest) were intentionally excluded; (iii) multi-visit near-duplicate filtering on NIH used FIT-derived $\tau_{\mathrm{nd,99}}=0.9727$ ($0.9\%$ flagged); (iv) in the scoping audit, $4$ unobtainable full texts (`EX-4`) were excluded from the evaluable denominator $m=303$ and reported separately.
- **Replication**: Independent computational implementation verification re-implemented $11$ key exploratory and confirmatory metrics from scratch in pure NumPy/SciPy/scikit-learn ($11/11$ matched within $\pm 0.01$ AUC; $10/11$ within $2.25\times 10^{-6}$). Pre-registered GRAPE implementation deviations (`ResNet10t` `pretrained=False->True`, `RETFound` CLS->patch-token pooling) are disclosed with pre-fix archive SHA256 (`d45d1d9a...83c0`) and reframed as a direct replication.
- **Blinding & Leakage Control**: Confirmatory NIH and CheXpert patients were cryptographically sealed prior to OSF registration and enforced by `sealed_guard.py` / `sealed_guard_s1.py`. Forensic audit verified zero FIT/CAL/TEST patient overlap across $45{,}349$ patients and zero sealed-ID leakage across $909$ pre-registration and $1{,}143$ post-registration files.

## 4. Reporting Guidelines & Ethics

- **Reporting checklist**: PRISMA-ScR 22-item checklist mapped verbatim to manuscript and supplement locations in Supplementary Table S8 (`supplement_npjdm.pdf`).
- **Ethics oversight**: Secondary, aggregate-only defensive privacy audit exclusively on already-released pseudo-anonymous identifiers across five publicly available, previously de-identified cohorts (NIH ChestX-ray14, MIMIC-IV-ECG v1.0, GRAPE, PTB-XL v1.0.3, ODIR-5K) collected under original institutional ethics approval. Exempt from additional institutional ethics review with informed consent waived per the Declaration of Helsinki and national human-research ethics regulations (Measures for Ethical Review of Life Science and Medical Research Involving Humans, 2023, Article 32, Item 1). Zero human contact, zero real-world identity recovery, zero external PII linkage, and zero individual image redistribution.
