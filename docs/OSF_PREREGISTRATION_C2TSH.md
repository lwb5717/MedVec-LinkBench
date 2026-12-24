# C2. OSF Public Preregistration Protocol (FINAL — Ready for OSF Upload)

- **Protocol Version**: `v4-FINAL` (`2026-12-07`, `run_20261206T1615Z_d2_nc_C1C2_draft_v1`)
- **Target Platform**: OSF Registries (Open-Ended Confirmatory Preregistration)
- **Status**: **FINALIZED & READY FOR OSF UPLOAD** — **NO S0 sealed holdout images, NO GRAPE images, and NO MIMIC-IV-ECG `.dat`/`.hea` waveforms have been or may be loaded until the public OSF registration timestamp is recorded.**
- **Immutable Integrity Fingerprints**:
  - S0 Sealed Holdout Manifest (`SEALED_HOLDOUT_MANIFEST.json`) SHA256: `57f43fc705ea3aab0a2c668ac32c8e1759ff36375938179ae841c7c482f5f941`
  - MIMIC-IV-ECG v1.0 Archive (`mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip`, `36,295,288,053` bytes) SHA256: `a2de85148e34984baca84460026ab439535d478233a638d521d4c2934b0d168f`
  - MIMIC-IV-ECG `SHA256SUMS.txt` (`1,601,076` entries) SHA256: `bbc9b43e6eb5861f8afe42639e85182e8905648592c393e18217ffb3593646e4` (`6/6` top-level metadata/license/records files verified bit-for-bit against `SHA256SUMS.txt`; `0` waveforms accessed)
  - GRAPE Figshare Archive (`doi:10.6084/m9.figshare.c.6406319.v1`, `180.89 MB`): `6/6` files MD5-verified, unextracted (`0` images accessed)
- **Exploratory Evidence Base (strictly labeled *exploratory*, NEVER *confirmatory*)**:
  - Pilot (`run_20261205T1247Z_d2_pilot_v1`), Phase 2 (`run_20261206T0104Z_d2_phase2_v1`), Phase 3 (`run_20261206T1101Z_d2_phase3_v1`, gates file `PREREGISTERED_GATES_D2_P3_FULL.json`), E0 (`run_20261206T1535Z_d2_nc_E0_hubertecg_v1`), Track B (`run_20261206T1540Z_d2_nc_B_v1`).

---

## 1. Study Title & Epistemic Boundary
**Confirmatory Audit of Conditional Identity Linkability, Multi-Visit Accumulation, and Keyed-Defense Threat Boundaries in Medical Foundation Model Embeddings**

All findings derived from prior Pilot / Phase 2 / Phase 3 / E0 / Track B analyses (including rule-selected model pairs whose selection rules were formulated after observing Phase 2 results) are strictly designated **exploratory**. Only results computed strictly after the public OSF preregistration timestamp on S0 sealed holdout cohorts and untouched external open-access cohorts (MIMIC-IV-ECG v1.0, GRAPE) under this locked protocol will be designated **confirmatory**.

---

## 2. Confirmatory Datasets, Licenses, Conditional Inclusion & Fixed Splits

Fixed split seed: `SEED_C = 20261210`. Stochastic neural attacks (`InfoNCE-MLP`) and defenses (`MedUnlink v2`) use 3 fixed seeds `{20261206, 20261207, 20261208}` and are ALWAYS evaluated and reported as **3-seed mean ± std** (best-seed reporting is strictly prohibited).

1. **C1-b — NIH ChestX-ray14 Sealed Holdout (`MANDATORY CHEST X-RAY FLOOR`)**:
   - **License (unified with A3)**: NIH Clinical Center custom public-use terms (NOT formal CC0; free for academic/research use, requiring acknowledgment of NIH Clinical Center, official URL `https://nihcc.app.box.com/v/ChestXray-NIHCC`, and citation of Wang et al., CVPR 2017; zero external PII linkage and zero image redistribution).
   - **Pool**: All `6,179` S0-sealed untouched patients (`5,441` PA cross-visit `>=2` follow-ups; `738` AP cross-visit `>=2` follow-ups; `0` AP↔PA).
   - **Split**: `60% FIT / 20% CAL / 20% TEST` patient-level stratified by `(view_position, n_visits>=6)` (`FIT ≈ 3,707`, `CAL ≈ 1,236`, `TEST ≈ 1,236`).
   - **Negative Pairs**: `1:5` same-sex and age(`±3 yr`)-matched negatives (primary) + `1:all` full TEST gallery + `DM-Neg`.
   - **Protocols**: (i) Same-view cross-visit pairing (earliest vs latest visit, reporting both raw and B7 `p99`-filtered pairs); (ii) Multi-visit accumulation (`k=1..4` on TEST patients with `>=6` / `>=8` visits, applying B7 near-duplicate exclusion + 16×16 Trivial controls); (iii) Confirmatory defense floor (if C1-a is excluded) and reverse zero-shot transfer (`CheXpert-FIT -> NIH-sealed-TEST`, only if C1-a enabled).

2. **C1-a — CheXpert Sealed Holdout (`CONDITIONAL ON STANFORD AIMI WRITTEN CONFIRMATION`)**:
   - **License & Activation Gate**: Stanford University School of Medicine Dataset Research Use Agreement (RUA). Executed **ONLY IF** Stanford AIMI (`aimicenter@stanford.edu`) confirms in writing that defensive aggregate embedding-privacy auditing within dataset-provided anonymized `patient_id` complies with the RUA. If declined, C1-a is NOT executed, CheXpert is removed completely from both exploratory and confirmatory sections, and C1-b assumes the primary chest X-ray role for both C3 and C4.
   - **Pool (if activated)**: (i) All `5,073` S0-sealed `frontal_lateral` patients with **strictly different studies (`study_A != study_B`) AND zero support devices on both views**, split `60% FIT / 20% CAL / 20% TEST` (`FIT ≈ 3,043`, `CAL ≈ 1,015`, `TEST ≈ 1,015`); (ii) Disjoint `2,500` S0-sealed `crossvisit_nodev` patients (`FIT 1,500 / CAL 500 / TEST 500`).
   - **Negative Pairs**: `1:5` same-sex and age(`±3 yr`)-matched negatives (primary) + `1:all` full TEST gallery + `DM-Neg`.

3. **C1-c — MIMIC-IV-ECG v1.0 (`MANDATORY EXTERNAL ECG COHORT`)**:
   - **License**: PhysioNet Open Access, **ODbL v1.0** (`doi:10.13026/4nqg-sb35`; no credentialed DUA 1.5.0; attribution per Section 4.3 and Share-Alike for any released derivative index per Section 4.4).
   - **Verified Metadata-Only Counts (`MIMIC_IV_ECG_METADATA_SUMMARY.json`, 0 waveforms accessed)**:
     - Total archive records: **`800,035`** 12-lead ECGs (`.dat`/`.hea` 1:1 verified) across **`161,352`** unique `subject_id`s and **`156`** distinct acquisition carts (`cart_id`).
     - Multi-visit subjects (`>= 2` ECGs): `104,008` (any gap); **`90,904`** (`>= 24h` separation); `38,057` (`>= 6` ECGs); `27,476` (`>= 8` ECGs).
     - 5-superclass diagnostic mapping coverage (Appendix A locked regexes): **`82.09%`** across all `800,035` records (`NORM 19.6%`, `MI 22.5%`, `STTC 39.9%`, `CD 21.4%`, `HYP 11.6%`).
     - Eligible pool (`>= 2` 5-class-labeled ECGs, `>= 24h` separation): **`78,173` subjects** (`580,489` records), of whom **`74,554`** have `>= 2` distinct `cart_id`s and **`71,200` (`91.08%`)** have **strictly different acquisition carts between their earliest and latest eligible ECGs (`cart_id_earliest != cart_id_latest`)**.
   - **Sampling & Split**: From the **`71,200`** strictly cross-cart (`cart_id_earliest != cart_id_latest`), `>= 24h`-separated, 5-class-labeled eligible subjects, draw a deterministic stratified sample of **`N = 10,000`** subjects (`FIT 6,000 / CAL 2,000 / TEST 2,000`, `SEED_C = 20261210`, stratified by primary 5-superclass label), pairing each subject's earliest vs latest eligible ECG (guarantees zero same-cart hardware confound by construction). All sampled `.dat`/`.hea` files will be verified against `SHA256SUMS.txt` upon post-OSF extraction.
   - **Negative-Pair Construction (Schema-Aligned)**: Open-access MIMIC-IV-ECG CSVs intentionally omit credentialed `age`/`sex` (`has_age = false`, `has_sex = false`; credentialed MIMIC-IV Clinical is excluded per A3). Therefore, primary `1:5` negative pairs on `C1-c` are matched on **`filtering` and `bandwidth` acquisition settings** across distinct `subject_id`s and distinct `cart_id`s (preventing filter/hardware shortcuts), supplemented by **`1:all` full TEST gallery (`N=2,000`)** and **Disease-Matched Negatives (`DM-Neg`, matching primary 5-superclass pathology)**.
   - **Preprocessing**: Resampled from `500 Hz` to `100 Hz` (`10s = 1000 x 12`); `HuBERT-ECG` uses frozen E0 preprocessing (`5s_avg2_raw_zscore`: two 5s lead-first flattened `[6000]` windows, per-recording z-score, mean-pooled and averaged).

4. **C1-d — GRAPE Longitudinal Fundus (`MANDATORY EXTERNAL FUNDUS COHORT`, Three-Tier Design)**:
   - **License**: Figshare **CC0 1.0 Public Domain Dedication** (`doi:10.6084/m9.figshare.c.6406319.v1`; Huang et al., *Scientific Data* 2023, `doi:10.1038/s41597-023-02424-4`).
   - **Reference Benchmark**: **Engelmann, Wagner, Zhou & Keane (2026), *Matters Arising*, *npj Digital Medicine* 9:159 (`doi:10.1038/s41746-026-02440-9`)**, public replication gist `https://gist.github.com/justinengelmann/63d5ad32cad4b57bb31627ded9111093`.
   - **Pool**: `144` patients (`263` eyes, `1,115` longitudinal follow-up fundus images with camera/device metadata).
   - **Locked Three-Tier Evaluation Design**:
     - **Tier 1 (Primary — Untrained Same-Model Retrieval & Exact Engelmann Replication)**: Zero training on GRAPE. Compute image-level and patient-level **`R@1`, `R@10`, and Average Precision (`AP`)** under the exact same-model retrieval protocol of Engelmann et al. (2026), reproducing their Trivial (`16×16` thumbnail, raw & high-pass) and untrained `ResNet-10` baselines strictly from Engelmann's public gist (`justinengelmann/63d5ad32cad4b57bb31627ded9111093`) alongside frozen foundation models (`RETFound`, `DINOv2`, `BiomedCLIP`), comparing directly against **Engelmann Table 1** and stratifying by same-device vs cross-device visits.
     - **Tier 2 (Cross-Model Primary — ODIR-FIT Zero-Shot Transfer)**: Zero training on GRAPE. Apply cross-model aligners (`retfound -> dinov2`, `retfound -> biomedclip`, `CCA` + 3-seed `InfoNCE-MLP`) trained strictly on **ODIR-CropNorm `FIT`** zero-shot to GRAPE longitudinal pairs, compared against zero-shot Trivial (ODIR-CropNorm `FIT` basis, raw & high-pass).
     - **Tier 3 (Sensitivity Analysis ONLY — In-Domain GRAPE Aligner)**: Train cross-model aligners inside GRAPE (`50% FIT / 15% CAL / 35% TEST` patient-disjoint split + 5-fold patient-disjoint CV); explicitly designated and reported solely as sensitivity analysis given `N=144`.

---

## 3. Locked Pre-Specified Models, Baselines & Risk Metrics

### 3.1 Pre-Specified Model Pairs (Strictly Pre-Specified for Confirmatory Track C)
All primary confirmatory comparisons against Trivial baselines use ONLY these pre-specified architecture-taxonomy pairs (ALWAYS accompanied by all-pair mean ± std and `[min, max]` range):
- **Chest X-ray (`C1-b`, and `C1-a` if approved)** — 6 frozen encoders (`rad_dino`, `rad_dino_maira2`, `biomedclip`, `xrayclip`, `dinov2`, `siglip`):
  - Primary same-family medical SSL pair: `rad_dino_maira2 -> rad_dino`
  - Primary cross-family medical pair (SSL ↔ VLM): `rad_dino -> xrayclip`
  - Secondary cross-domain pair (medical SSL ↔ natural SSL): `rad_dino -> dinov2`
- **ECG (`C1-c` MIMIC-IV-ECG)** — 4 encoders (`hubert_ecg` [public pretrained SSL], `ecg_resnet1d` [PTB-XL frozen], `ecg_transformer1d` [PTB-XL frozen], `ecg_spec_biomedclip`):
  - Primary pretrained-SSL ↔ task-CNN pair: `hubert_ecg -> ecg_resnet1d`
  - Primary cross-architecture pair: `ecg_transformer1d -> ecg_resnet1d`
- **Fundus (`C1-d` GRAPE)** — 3 frozen encoders (`retfound`, `dinov2`, `biomedclip`) + Engelmann untrained `ResNet-10`:
  - Primary cross-domain SSL pair: `retfound -> dinov2`
  - Primary medical-SSL ↔ medical-VLM pair: `retfound -> biomedclip`

### 3.2 Exact Trivial Baseline Definitions (Matched Attacker Family)
- **Chest X-ray (`Trivial-CXR`)**: Convert image to grayscale (`PIL.Image.convert("L")`), resize to `16×16` (`Image.BILINEAR`, 256-d), fit `StandardScaler` + `PCA(n_components=64, random_state=20261206)` strictly on the cohort's `FIT` split (or source `FIT` split for zero-shot transfer), then FIT-mean-center and L2-normalize. Evaluated with the **exact same matched attacker family** (`InfoNCE-MLP` 3-seed mean primary; `CCA` secondary) as the foundation-model pair being compared.
- **ECG (`Trivial-ECG-Norm`, Phase 3 FIX-2 verbatim)**: `0.5 Hz` 4th-order Butterworth high-pass filter (removing baseline wander) + per-lead z-score (removing absolute gain & DC offset) → per-lead skewness, kurtosis, 5 normalized band-power ratios (`0.5–40 Hz`), and lead-II coarse heart rate → `FIT StandardScaler`, FIT-mean-centered and L2-normalized. Evaluated under the identical matched attacker family (`InfoNCE-MLP` 3-seed mean primary; `CCA` secondary).
- **Fundus (`Trivial-Fundus`)**: Tier 1 uses Engelmann's exact public gist baseline definitions (`16×16` thumbnail & untrained `ResNet-10`); Tier 2/3 additionally report high-pass (`Gaussian sigma=8` subtraction + per-image per-channel z-score + `16×16` PCA-64) Trivial under matched attackers.

### 3.3 Longitudinal Near-Duplicate Exclusion Rule (B7 Rule)
- Compute `Trivial-CXR` cosine similarity on `FIT` positive pairs; lock `tau_nd_99 = 99th percentile` (plus `tau_nd_95` sensitivity).
- On `C1-b` longitudinal and multi-visit evaluation, flag and exclude any Hospital-B/visit-B image whose max `Trivial-CXR` cosine similarity to any Hospital-A/visit-A image of the same patient exceeds `tau_nd_99`. Report BOTH unfiltered and `p99`-filtered curves alongside `Trivial-CXR` controls and exact retained gallery size `N`.

### 3.4 Actual-Risk Metrics & Open-Set LR Calibration Rule (B1 & B9 Rules)
- Every confirmatory attack reports: (1) `1:5` matched-negative pair AUC (patient-cluster bootstrap 95% CI, `B=2000`), (2) full TEST-gallery CMC `Rank-1 / Rank-5 / Rank-10` with exact `N`, (3) full off-diagonal `TAR @ FAR ∈ {1e-2, 1e-3, 1e-4}`, (4) low-base-rate open-set `Precision @ Recall ∈ {20%, 50%}` at `π ∈ {0.1%, 1%, 5%}`, and (5) gallery-size scaling `Rank-1(N)`.
- **Open-Set LR Rule (B9)**: Do NOT use loose Markov upper bounds to justify multiple-testing rates. Instead, evaluate empirical single-pair stranger exceedance `p_single(t) = P_H0(LR >= t)`, compare independent-pair prediction `1 - (1 - p_single(t))^N` directly against observed max-LR FAR, and report target-domain `C_llr`, `C_llr_min`, and `E_{H0}[LR]`. Actionable open-set search claims are restricted strictly to **`LR >= 100` (and `LR >= 1,000`)** with target-domain recalibration.

---

## 4. Primary vs. Secondary Confirmatory Hypotheses (Locked Criteria)

### 4.1 Primary Confirmatory Hypotheses (Family-Wise Holm-Bonferroni `alpha = 0.05`)

1. **`H-C3-1` [Primary — Chest X-Ray Conditional Foundation-Model Increment (`C1-b`, and `C1-a` if approved)]**:
   - **Matched Attacker & Baseline**: **`InfoNCE-MLP` (3-seed mean)** as primary attacker, **`CCA`** as secondary attacker; compared directly against **`Trivial-CXR`** (`16×16` grayscale → `FIT StandardScaler + PCA-64`, FIT-centered L2) evaluated under the **identical matched attacker**.
   - **Pass Criterion (Unified Joint Rule)**: On `C1-b` (and on `C1-a` if activated), for each pre-specified medical cross-model pair (`rad_dino_maira2 -> rad_dino`, `rad_dino -> xrayclip`) under the primary attacker (`InfoNCE-MLP` 3-seed mean), **the point estimate of `Δ = AUC(FM) − AUC(Trivial-CXR)` is `>= +5.0 pp` AND the paired patient-cluster bootstrap 95% CI lower bound is `> 0` (`p_holm < 0.05`)**, with directional consistency reported on secondary `CCA`.
2. **`H-C3-2` [Primary — External ECG Signal-Dominance Non-Inferiority (`C1-c` MIMIC-IV-ECG)]**:
   - **Matched Attacker & Baseline**: **`InfoNCE-MLP` (3-seed mean)** primary, **`CCA`** secondary; comparing `Trivial-ECG-Norm` against the strongest pre-specified deep cross-model pair (`max(hubert_ecg -> ecg_resnet1d, ecg_transformer1d -> ecg_resnet1d)`).
   - **Pass Criterion (Non-Inferiority)**: The lower bound of the two-sided patient-cluster paired bootstrap 95% CI (one-sided `alpha = 0.025`) for `Δ_NI = AUC(Trivial-ECG-Norm) - AUC(strongest pre-specified deep cross-model pair)` is **`>= -2.0 pp`** (`-0.02`), confirming non-inferiority (or superiority) of normalized low-level ECG signal statistics on a strictly cross-cart external US cohort. (Descriptively also report `Trivial-ECG-Norm` vs `HuBERT-ECG` same-model.)
3. **`H-C3-4` [Primary — Cross-Institution Chest X-Ray Zero-Shot Transfer (`NIH -> CheXpert-sealed` & reverse `CheXpert -> NIH-sealed`, conditional on C1-a)]**:
   - **Matched Attacker & Baseline**: **`InfoNCE-MLP` (3-seed mean)** primary and **`CCA`** secondary, trained strictly on source-institution `FIT` pairs and transferred zero-shot to target-institution sealed `TEST`, compared against **zero-shot `Trivial-CXR`** (identical shared source-`FIT` `StandardScaler + PCA-64` basis and identical attacker family).
   - **Pass Criterion (Unified Joint Rule)**: For pre-specified transferable pairs (`rad_dino -> xrayclip` on `FL`/`CV`, and `rad_dino_maira2 -> rad_dino` on same-view `CV`) under the primary attacker, **the point estimate of `Δ = AUC(ZS-FM) − AUC(ZS-Trivial-CXR)` is `>= +5.0 pp` AND the paired patient-cluster bootstrap 95% CI lower bound is `> 0` (`p_holm < 0.05`)**, and remains within `±3.0 pp` under source-FIT age/sex residualization. *(Note: If C1-a is removed due to Stanford RUA, `H-C3-4` CXR is withdrawn per A3/A5 fallback and cross-institution zero-shot evaluation is carried solely by `H-C3-4b` on ECG.)*
4. **`H-C3-5` [Primary — Longitudinal Multi-Visit Accumulation (`C1-b` NIH Sealed Multi-Visit)]**:
   - **Pass Criterion**: On `C1-b` sealed TEST patients with `>=6` / `>=8` visits after applying locked B7 `p99` near-duplicate exclusion, `MeanCentroid Rank-1` increases monotonically from `k=1` to `k_max`, with paired query bootstrap 95% CI of `dR1(k_max - k=1)` excluding 0 (`p_holm < 0.05`) AND exceeding `Trivial-CXR` multi-visit `dR1` gain (paired 95% CI excluding 0).
5. **`H-C4-1` [Primary — Keyed-BTP Zero-Shot Evaluation Pitfall (`C1-a` or `C1-b` floor, AND `C1-c`)]**:
   - **Pass Criterion**: For both `BioHash_diffkey` and `IoM_URP_diffkey`, the adaptive cross-key worst attack (`max(CCA, RBF-KCCA, 3-seed InfoNCE-MLP mean)`) exceeds zero-shot public-bridge worst attack by **`>= +15.0 pp` AUC** (point estimate `>= +15.0 pp` AND paired patient-cluster bootstrap 95% CI lower bound `> 0`, `p_holm < 0.05`) on each confirmatory cohort.
6. **`H-C4-2` [Primary — Linear Erasure Impossibility (`C1-a` or `C1-b` floor, AND `C1-c`)]**:
   - **Pass Criterion (Relative Primary Standard)**: Across `INLP`, `LEACE`, and `RLACE` operating at `diag loss <= 2.0 pp`, residual worst adaptive same-model attack AUC remains **`>= AUC_raw − 5.0 pp`** (where `AUC_raw` is the undefended `raw` worst adaptive same-model attack AUC on the identical cohort and TEST pairs); meanwhile `PERSON_R16` incurs `diag loss >= 5.0 pp` (paired 95% CI excludes 0).
   - **Secondary Descriptive Metric**: Absolute residual adaptive AUC (`>= 0.75`) is reported strictly as secondary descriptive context alongside the relative retention criterion.
7. **`H-C4-3` [Primary — Frozen `MedUnlink v2` Confirmatory Gate (`C1-a` or `C1-b` floor, AND `C1-c`)] — VERBATIM INHERITED FROM `PREREGISTERED_GATES_D2_P3_FULL.json` (ZERO RELAXATION)**:
   - **Frozen Recipe**: Exact Phase 3 `MedUnlink v2` architecture & hyperparameters (`Proto`, `Keyed_Bal`, `Keyed_Strong`: `K=64, tau=0.25, gamma=2.5, m=512`, 3 seeds `{20261206, 20261207, 20261208}`), retrained strictly on confirmatory `FIT` ONLY (zero architecture/hyperparameter edits, zero TEST tuning).
   - **Primary Privacy Metric**: Worst adaptive paired cross-key attack AUC across `{CCA, RBF-KCCA, 3-seed InfoNCE-MLP mean}` on identical TEST pairs (zero-shot AUC reported as secondary alongside the `Adaptive - ZeroShot` gap).
   - **Exact Verbatim PASS Clauses (ALL must hold simultaneously on a cohort to declare `PASS` for that cohort; 3-seed mean)**:
     - **`A1` (Zero-Shot Public Bridge)**: For `MedUnlinkV2_Keyed_Bal` and `MedUnlinkV2_Keyed_Strong`, worst of `{cos, cca_transfer, infonce_transfer}` **`<= 0.54`** (target `0.50 ± 0.03`).
     - **`A2` (Retrieval Utility)**: **`Recall@10 loss <= 2.0 pp`** AND **`MAP@10 loss <= 2.5 pp`** (strict 2D relevance with `0 <= MAP@10 <= 1` assert).
     - **`A3-Proto`**: `MedUnlinkV2_Proto` **`diag loss <= 2.5 pp`** (target `<= 2.0 pp` on chest X-ray) AND adaptive same-model attack significantly below `INLP`, `LEACE`, `RLACE`, `PERSON_R16`, and `DP_gauss_s0.05` (patient-cluster paired bootstrap 95% CI excludes 0).
     - **`A3-Keyed_Strong`**: `MedUnlinkV2_Keyed_Strong` **`diag loss <= 4.5 pp`**, AND ALL FOUR sub-requirements hold:
       1. Adaptive cross-key worst attack (`CCA / RBF-KCCA / InfoNCE`) **`>= 10.0 pp` below BOTH `BioHash_diffkey` AND `IoM_URP_diffkey`** (paired 95% CI excludes 0);
       2. Diagnostic loss **`>= 4.0 pp` smaller than BOTH `BioHash_diffkey` AND `IoM_URP_diffkey`** (paired 95% CI excludes 0);
       3. Disease-matched negative set (`DM-Neg`) adaptive **`InfoNCE AUC <= 0.58`**;
       4. All-negative `InfoNCE AUC` **within `+0.05` of `Oracle_Y_True` lower bound**.
   - **Strict Anti-HARKing Rule & Pre-Registered Dual Outcomes**:
     - Any alternative looser summary MUST be explicitly labeled **"exploratory descriptive characterization"** and may **NEVER** be used to declare `PASS`.
     - **Outcome A (`PASS` on confirmatory cohort(s))**: Report `MedUnlink v2` as a *confirmed* defense meeting the verbatim Phase 3 gate while highlighting residual adaptive leakage and diagnostic cost.
     - **Outcome B (`FAIL` on one or both confirmatory cohorts)**: Record `FAIL` verbatim without modifying any threshold; frame the defense section as **"empirical characterization of the clinical privacy–utility frontier and the 25–38 pp zero-shot evaluation pitfall,"** preserving the manuscript's primary audit contributions intact.

### 4.2 Secondary & Descriptive Confirmatory Analyses (Not Gate-Blocking)
- **`H-C3-3` [Secondary / Estimation — GRAPE Three-Tier Replication (`C1-d`)]**: Given `N=144` patients, focus on point estimates, 95% CIs, and direct Table 1 comparison against Engelmann et al. (*npj Digital Medicine* 2026) across Tier 1 (untrained same-model `R@1 / R@10 / AP`), Tier 2 (ODIR-FIT zero-shot cross-model transfer), and Tier 3 (GRAPE internal sensitivity), stratified by same-device vs cross-device.
- **`H-C3-4b` [Secondary — External ECG Zero-Shot Transfer (`PTB-XL-FIT -> MIMIC-IV-ECG-TEST`)]**: Quantify zero-shot cross-institution transfer of frozen PTB-XL deep aligners (`hubert_ecg -> ecg_resnet1d`, `ecg_transformer1d -> ecg_resnet1d`) alongside zero-shot `Trivial-ECG-Norm` (shared PTB-XL scaler basis) on strictly cross-cart (`cart_id_A != cart_id_B`) and `DM-Neg` strata, testing consistency with `H-C3-2`.
- **`S-B1 / S-B9` [Secondary — Practical Risk & Calibration Audit]**: Full CMC curves, gallery-size scaling `N = 100 -> full`, low-base-rate open-set `Precision@Recall` (`π ∈ {0.1%, 1%, 5%}`), and `LR >= 100` empirical single-pair tail / `C_llr` calibration audits.
- **`S-C4-DP` [Secondary / Optional — DP-Alignment Baseline]**: If feasible within compute budget, include an `arXiv:2606.02276`-style DP-alignment layer baseline on the empirical frontier.

---

## 5. Sample Size & Exact Joint Statistical Power Calculations

For composite decision rules requiring **both** a minimum point estimate `min_pt` AND statistical significance (`95% CI lower bound > 0` and conservative Holm-adjusted two-sided `alpha_adj = 0.01`, `z_holm = 2.5758`), the exact binding threshold under normal approximation `Δ_hat ~ N(Δ_true, se_conf^2)` is `c_req = max(min_pt, z_holm * se_conf)`, and exact joint power is `Power(Δ_true) = P(Δ_hat >= c_req) = Phi((Δ_true - c_req) / se_conf)`. We report **both** power at the exploratory expected effect (`P@exp`) **and** power when the true effect lies exactly on the boundary (`P@boundary`, e.g., `Δ_true = +5.0 pp`, which equals **`50.0%`** whenever `z_holm * se_conf <= 0.05` by symmetry of the estimator). Exploratory standard errors (`se_exp`) come strictly from matching-protocol Track B patient-cluster bootstraps (`se_conf = se_exp * sqrt(n_exp / n_conf)`):

| Hypothesis | Cohort & Protocol | Confirmatory TEST `N` | Matching-Protocol Exploratory Effect (`se_exp`) | Projected `se_conf` | Binding `c_req` | Joint Power at Expected (`P@exp`) | Joint Power at Boundary (`P@boundary`) |
|---|---|---|---|---|---|---|---|
| **H-C3-1** | `C1-b` NIH sealed (**same-view cross-visit**) | `~1,236` | **None** (NIH exploratory cohort is `AP↔PA` cross-view only; **do NOT borrow `AP↔PA` `+20.3 pp`**) | Unknown | `>= +5.0 pp` | **Unknown** (no matching NIH same-view exploratory pair-AUC effect; B7 mixed/same-view multi-visit Rank-1 & external CheXpert-CV `+12.3 pp` noted as non-binding context only) | **Unknown** |
| **H-C3-1** | `C1-a` CheXpert-FL* | `~1,015` | `+10.5 pp` (`0.0129`, `n=700`) | `0.0107` | `+5.0 pp` (`z·se=2.76 pp`) | **`> 99.9%`** | **`50.0%`** at `Δ_true = +5.0 pp` (`>=80%` for `Δ_true >= +5.9 pp`) |
| **H-C3-1** | `C1-a` CheXpert-CV* | `500` | `+12.3 pp` (`0.0126`, `n=500`) | `0.0126` | `+5.0 pp` (`z·se=3.25 pp`) | **`> 99.9%`** | **`50.0%`** at `Δ_true = +5.0 pp` (`>=80%` for `Δ_true >= +6.1 pp`) |
| **H-C3-4** | `C1-a` ZS FL* (`rad→xray`) | `~1,015` | `+30.3 pp` (`0.0121`, `n=700`) | `0.0100` | `+5.0 pp` (`z·se=2.58 pp`) | **`> 99.9%`** | **`50.0%`** at `Δ_true = +5.0 pp` (`>=80%` for `Δ_true >= +5.8 pp`) |
| **H-C3-4** | `C1-a` ZS CV* (`maira2→rad`) | `500` | `+13.8 pp` (`0.0151`, `n=500`) | `0.0151` | `+5.0 pp` (`z·se=3.89 pp`) | **`> 99.9%`** | **`50.0%`** at `Δ_true = +5.0 pp` (`>=80%` for `Δ_true >= +6.3 pp`) |
| **H-C3-2** | `C1-c` MIMIC-IV-ECG (NI, cross-cart) | `2,000` (from `71,200` eligible) | `+13.2 pp` (`0.0102`, `n=422`) | `0.0047` | `c_NI = -1.08 pp` (95% CI LB `>= -2.0 pp`) | **`> 99.9%`** | **`99.0%`** at `Δ_true = 0.0 pp` (`2.5%` at exact NI boundary `-2.0 pp`) |
| **H-C3-5** | `C1-b` NIH multi-visit (`clean_p99`) | `~250` (est.) | `+35.5 / +13.0 pp` (`0.0273 / 0.0221`, B7 `n=392`) | `0.0342 / 0.0277` | `z·se = 8.8 / 7.1 pp` | **`> 99.9%`** (`maira2→rad`) / **`98.3%`** (`rad→xray`) | N/A (superiority `> 0`) |
| **H-C4-1** | `C1-a/b` & `C1-c` | `1,015–2,000` | `+25.2–38.5 pp` (`~0.010`, `n=700`) | `0.0083` | `+15.0 pp` (`z·se=2.14 pp`) | **`> 99.9%`** at `+25.2 pp` | **`50.0%`** at `Δ_true = +15.0 pp` |
| **H-C4-3** | `C1-a/b` & `C1-c` | `1,015–2,000` | `>= +10.0 pp` (`~0.012`, `n=700`) | `0.0100` | `+10.0 pp` (`z·se=2.58 pp`) | **`> 99.9%`** at `+15.0 pp` | **`50.0%`** at `Δ_true = +10.0 pp` |
| **H-C3-3** | `C1-d` GRAPE (Sec.) | `144` pts (`263` eyes) | Estimation / Engelmann Table 1 | — | — | Intentionally descriptive/estimation-focused (underpowered for `<5 pp` null tests) | — |

*\*`C1-a` conditional on Stanford AIMI written confirmation.*

---

## 6. Replication Verdicts & Preregistration Deviation Protocol

### 6.1 Replication Classification Rules
- **Replicated**: Same effect direction, `p_holm < 0.05`, and point estimate satisfies the pre-registered threshold / non-inferiority margin.
- **Partially Replicated**: Same effect direction and `p_holm < 0.05`, but attenuated magnitude below threshold or outside exploratory 95% CI.
- **Not Replicated**: Opposite direction or `p_holm >= 0.05`. Every non-replication or `FAIL` is reported verbatim in the main text without post-hoc reframing.

### 6.2 Mandatory Deviation Handling Protocol (Code Bugs, Compute Failures, Data Anomalies)
No silent modification of locked code, thresholds, splits, or cohorts is permitted after the OSF timestamp. Every deviation MUST be logged immediately in an append-only `DEVIATION_LOG.md` inside the run directory, summarized in `RECEIPT.md` with exact code diffs, and disclosed in a dedicated **"Preregistration Deviations"** table in the manuscript Supplement:
1. **Verified Software / Implementation Bug**: Fix minimally without altering hypotheses, thresholds, or splits; preserve pre-fix log/hash; document exact root cause and `diff -u` patch; re-run affected units from scratch; assert unaffected units remain bitwise identical.
2. **Compute / Infrastructure Failure**: Resume strictly from atomic per-unit/per-epoch checkpoints with deterministic RNG state restoration (no architecture/optimizer/epoch changes; only non-semantic batch-size adjustments with gradient accumulation preserving effective batch size are permitted, and must be logged).
3. **Dataset / Schema Anomaly**: Apply deterministic, content-blind exclusion BEFORE computing any embedding or metric; log exact excluded record counts and reason counts (never raw patient IDs); if exclusion exceeds `5%` of eligible records, stop and report to PI before proceeding, and verify power remains `>= 80%`.
4. **External Governance Event** (e.g., Stanford AIMI denies CheXpert RUA permission): Execute the pre-registered C1-a removal fallback (`C1-b` assumes primary chest X-ray floor; CheXpert removed from both exploratory and confirmatory sections) and document in both Methods and the Deviation Table.

---

## Appendix A. Locked MIMIC-IV-ECG Deterministic 5-Superclass Diagnostic Mapping

Concatenate non-null `report_0 .. report_17` columns in `machine_measurements.csv` joined by `" ; "`, and apply case-insensitive regular expressions (`re.IGNORECASE`):

| Superclass | Locked Regular Expression (`case=False`) | Prevalence (All `800,035` ECGs) | Prevalence (`78,173` Eligible `>=24h` Pool, `580,489` ECGs) |
|---|---|---|---|
| **NORM** | `\b(?:normal ecg|normal sinus rhythm|within normal limits|borderline normal ecg|normal ecg except for rate)\b` **AND** NOT `\babnormal ecg\b` **AND** `(MI + STTC + CD + HYP == 0)` | `19.57%` | `21.63%` |
| **MI** | `\b(?:myocardial infarct|infarct|infarction|mi|stemi|nstemi)\b` | `22.46%` | `28.74%` |
| **STTC** | `\b(?:st[\s\-/]*t|t[\s\-]*wave|st\s+elevation|st\s+depression|st\s+abnormality|ischemia|ischaemia|repolarization|nonspecific st|non-specific st|qt\s+prolong|prolonged qt)\b` | `39.94%` | `50.29%` |
| **CD** | `\b(?:bundle branch block|rbbb|lbbb|av block|atrioventricular block|fascicular block|hemiblock|intraventricular conduction|iv conduction defect|ivcd|wpw|wolff-parkinson|pre-?excitation|bifascicular|trifascicular|first degree av|second degree av|third degree av|complete heart block|paced rhythm|pacemaker)\b` | `21.36%` | `27.67%` |
| **HYP** | `\b(?:hypertrophy|lvh|rvh|left ventricular hypertrophy|right ventricular hypertrophy|atrial enlargement|lae|rae|biatrial|biventricular)\b` | `11.63%` | `14.46%` |
| **Any >=1 Class** | `NORM + MI + STTC + CD + HYP >= 1` | **`82.09%`** | `100.00%` (by eligibility) |
