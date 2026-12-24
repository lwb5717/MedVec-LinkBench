# C3/C4 Confirmatory Run Receipt

- **Run ID**: `run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1`
- **Finalized UTC**: `2026-12-07T03:24:54Z`
- **Public OSF Preregistration DOI**: `https://doi.org/10.17605/OSF.IO/C2TSH` (`https://osf.io/c2tsh`)
- **S0 Sealed Manifest SHA256**: `57f43fc705ea3aab0a2c668ac32c8e1759ff36375938179ae841c7c482f5f941` (`INTACT`)
- **C1-a CheXpert Sealed Holdout Status**: `100% SEALED & UNTOUCHED (0 files)`

## Primary Confirmatory Verdicts (Zero HARKing)

- **H-C3-1 (`C1-b` NIH Sealed)**: `FAIL` (Partially Replicated)
- **H-C3-2 (`C1-c` MIMIC-IV-ECG Non-Inferiority)**: `PASS` (Δ_NI = `+10.86` pp, 95% CI `[9.94, 11.82]`)
- **H-C3-4 (CXR Zero-Shot)**: `HELD_PENDING_STANFORD_AIMI`
- **H-C3-5 (`C1-b` NIH Multi-Visit `clean_p99`)**: `FAIL`
- **H-C4-1 (Keyed-BTP Zero-Shot Pitfall)**: `C1-b=PASS`, `C1-c=PASS`
- **H-C4-2 (Linear Erasure Impossibility, Relative Primary)**: `C1-b=PASS`, `C1-c=PASS`
- **H-C4-3 (Frozen `MedUnlink v2` Verbatim Phase 3 Gate)**: `C1-b=FAIL` (`Outcome_B_EMPIRICAL_FRONTIER_ONLY`), `C1-c=FAIL` (`Outcome_B_EMPIRICAL_FRONTIER_ONLY`)

## Output Files
- `SUMMARY.json`
- `results/c1d_grape/C3_GRAPE_3TIER_RESULTS.json`
- `results/c1b_nih_sealed/C3_NIH_SEALED_RESULTS.json`
- `results/c1c_mimic_ecg/C3_MIMIC_ECG_RESULTS.json`
- `results/c4_nih_sealed/C4_SUMMARY_nih_sealed.json`
- `results/c4_mimic_ecg/C4_SUMMARY_mimic_ecg.json`
- `results/c4_mimic_ecg/C4_SECONDARY_hubert_ecg.json`
