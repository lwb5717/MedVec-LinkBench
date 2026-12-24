#!/usr/bin/env python3
"""Track I1-c' Prep: Metadata-Only Remaining S1 Cross-Cart Time-Gap Stratification + Monte Carlo Power Analysis.

HARD RULES:
- Calls BOTH sealed_guard (S0) and verifies S1 manifest integrity.
- Reads ONLY SEALED_HOLDOUT_MANIFEST_S1.json and metadata CSVs (record_list.csv, machine_measurements.csv).
- ZERO waveforms accessed (waveforms_accessed = 0).
- ZERO raw patient IDs printed to stdout.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

S0_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1")
I1_OLD = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T1510Z_d2_nc_I1_v1")
S1_DIR = I1_OLD / "s1_seal"
C1C_MAN = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1/results/c1c_mimic_ecg/mimic_ecg_manifest.jsonl")
META_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261206T1615Z_d2_nc_C1C2_draft_v1/mimic_meta_only")
OUT_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I1r_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(S0_DIR))
sys.path.insert(0, str(S1_DIR))
import sealed_guard
import sealed_guard_s1

sys.path.insert(0, "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1/code")
from c3_3a_mimic_ecg_prep_and_extract import PATTERNS, SUPER


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def run_power_analysis(bin_counts: dict, n_sim: int = 2000, seed: int = 20261208):
    """Monte Carlo power analysis for I1-c' 4-way decision rule across 4 time-gap bins x 2 pairs (8 cells).

    Design (PI-revised 2026-12-08):
    - N_bin = min(10000, min_bin_count) = 10,000 subjects/bin -> FIT 6,000 / CAL 2,000 / TEST 2,000 per bin (40,000 total).
    - Pre-check gate: if range(logit(AUC_Triv)) < 0.30 across the 4 bins -> "INSUFFICIENT_RANGE".
    - Evaluate true_beta in {0.3, 0.5, 1.0}.
    """
    n_bin_cap = min(10000, min(bin_counts.values()))
    n_test_bin = int(round(0.20 * n_bin_cap))
    # Empirical AUC SE scales as 1/sqrt(N_test): at N_test=2000, C1-c SE_Triv ~ 0.0038, SE_FM ~ 0.0055
    se_triv_auc = 0.0038 * math.sqrt(2000.0 / n_test_bin)
    se_fm_auc = 0.0055 * math.sqrt(2000.0 / n_test_bin)

    scenarios = {
        "moderate_decay_0.945_to_0.865": [0.945, 0.925, 0.900, 0.865],
        "conservative_narrow_0.940_to_0.895": [0.940, 0.928, 0.913, 0.895],
    }
    rng = np.random.default_rng(seed)
    power_out = {
        "design_n_per_bin_total": n_bin_cap,
        "design_n_per_bin_fit": int(round(0.60 * n_bin_cap)),
        "design_n_per_bin_cal": int(round(0.20 * n_bin_cap)),
        "design_n_per_bin_test": n_test_bin,
        "design_total_4bins": 4 * n_bin_cap,
        "range_gate_min_logit_triv_range": 0.30,
        "calibrated_se_triv_auc": round(se_triv_auc, 5),
        "calibrated_se_fm_auc": round(se_fm_auc, 5),
        "n_simulations": n_sim,
        "scenarios": {},
    }

    for sc_name, triv_aucs in scenarios.items():
        x_true_4 = np.array([logit(a) for a in triv_aucs])
        true_range = float(np.max(x_true_4) - np.min(x_true_4))
        se_x_4 = np.array([se_triv_auc / (a * (1.0 - a)) for a in triv_aucs])
        sc_res = {"true_logit_triv_range": round(true_range, 4)}
        for true_beta in (0.3, 0.5, 1.0):
            alpha_true = 1.418 - true_beta * x_true_4[1]
            y_true_4 = alpha_true + true_beta * x_true_4
            fm_aucs_4 = 1.0 / (1.0 + np.exp(-y_true_4))
            se_y_4 = np.array([se_fm_auc / (a * (1.0 - a)) for a in fm_aucs_4])

            cnt_insuff = 0
            cnt_robust = 0
            cnt_lockstep = 0
            cnt_uncertain = 0
            b_hats = []
            for _ in range(n_sim):
                x_obs_4 = x_true_4 + rng.normal(0.0, se_x_4)
                if float(np.max(x_obs_4) - np.min(x_obs_4)) < 0.30:
                    cnt_insuff += 1
                    continue
                x_obs = np.repeat(x_obs_4, 2)
                y_obs = np.repeat(y_true_4, 2) + rng.normal(0.0, np.repeat(se_y_4, 2))
                X = np.column_stack([np.ones(8), x_obs])
                b_vec, _, _, _ = np.linalg.lstsq(X, y_obs, rcond=None)
                b_hat = float(b_vec[1])
                b_hats.append(b_hat)
                resid = y_obs - X @ b_vec
                s2 = float(np.sum(resid ** 2)) / 6.0
                sxx = float(np.sum((x_obs - np.mean(x_obs)) ** 2))
                se_b_ols = math.sqrt(max(s2, 1e-8) / max(sxx, 1e-8))
                se_b_prop = math.sqrt(float(np.mean(se_y_4 ** 2) / 2.0 + (b_hat ** 2) * np.mean(se_x_4 ** 2)) / max(sxx / 2.0, 1e-8))
                se_b = max(se_b_ols, se_b_prop)
                ci_lo = b_hat - 1.96 * se_b
                ci_hi = b_hat + 1.96 * se_b
                if b_hat <= 0.5 and ci_hi < 1.0:
                    cnt_robust += 1
                elif ci_lo <= 1.0 <= ci_hi:
                    cnt_lockstep += 1
                else:
                    cnt_uncertain += 1
            correct_cnt = cnt_robust if true_beta in (0.3, 0.5) else cnt_lockstep
            sc_res[f"true_beta_{true_beta}"] = {
                "mean_beta_hat": round(float(np.mean(b_hats)), 4) if b_hats else None,
                "sd_beta_hat": round(float(np.std(b_hats)), 4) if b_hats else None,
                "p_verdict_insufficient_range": round(cnt_insuff / n_sim, 4),
                "p_verdict_FM_more_robust": round(cnt_robust / n_sim, 4),
                "p_verdict_lockstep_with_trivial": round(cnt_lockstep / n_sim, 4),
                "p_verdict_uncertain": round(cnt_uncertain / n_sim, 4),
                "correct_decision_prob": round(correct_cnt / n_sim, 4),
            }
        power_out["scenarios"][sc_name] = sc_res
    return power_out


def main():
    # Verify S0 intact (dummy check on empty list)
    assert sealed_guard.get_sealed_count("chexpert") == 24352
    assert sealed_guard_s1.get_sealed_count_s1() == 68173

    man_s1 = json.loads((S1_DIR / "SEALED_HOLDOUT_MANIFEST_S1.json").read_text(encoding="utf-8"))
    s1_cross_all = {int(r["patient_id_int"]) for r in man_s1["datasets"]["mimic_iv_ecg_s1"]["patients"] if r["regime"] == "cross_cart"}
    s1_same_all = {int(r["patient_id_int"]) for r in man_s1["datasets"]["mimic_iv_ecg_s1"]["patients"] if r["regime"] == "same_cart"}

    # Exclude all subjects used in C1-c AND all subjects used in I1-b (s1_cross_cart & s1_same_cart)
    used_c1c = {int(json.loads(l)["patient_id"]) for l in open(C1C_MAN)}
    used_i1b_cross = {int(json.loads(l)["patient_id"]) for l in open(I1_OLD / "i1b_prospective" / "s1_cross_cart" / "manifest.jsonl")}
    used_i1b_same = {int(json.loads(l)["patient_id"]) for l in open(I1_OLD / "i1b_prospective" / "s1_same_cart" / "manifest.jsonl")}

    remaining_cross = s1_cross_all - used_c1c - used_i1b_cross - used_i1b_same
    assert len(remaining_cross) == 61200 - 6973, f"Expected 54227, got {len(remaining_cross)}"

    # Read ONLY metadata CSVs (waveforms_accessed = 0)
    waveforms_accessed = 0
    rec = pd.read_csv(META_DIR / "record_list.csv", usecols=["subject_id", "study_id", "ecg_time"])
    mm = pd.read_csv(META_DIR / "machine_measurements.csv", low_memory=False)
    report_cols = [c for c in mm.columns if c.startswith("report_")]
    joined = mm[report_cols].fillna("").agg(" ; ".join, axis=1)
    lbl = pd.DataFrame({
        "subject_id": mm["subject_id"].values,
        "study_id": mm["study_id"].values,
        "cart_id": mm["cart_id"].fillna(-1).astype(np.int64).values,
    })
    for cls, pat in PATTERNS.items():
        lbl[cls] = joined.str.contains(pat, case=False, regex=True).astype(np.int8)
    has_abn = joined.str.contains(r"\babnormal ecg\b", case=False, regex=True)
    lbl["NORM"] = ((lbl["NORM"] == 1) & (~has_abn) & (lbl[["MI", "STTC", "CD", "HYP"]].sum(axis=1) == 0)).astype(np.int8)
    lbl["any_5"] = (lbl[SUPER].sum(axis=1) > 0).astype(np.int8)

    rec["ecg_dt"] = pd.to_datetime(rec["ecg_time"], errors="coerce")
    m = rec.merge(lbl, on=["subject_id", "study_id"], how="left")
    mv = m[(m["any_5"] == 1) & (m["subject_id"].isin(remaining_cross))].sort_values(["subject_id", "ecg_dt", "study_id"])
    first_r = mv.groupby("subject_id", sort=True).first()
    last_r = mv.groupby("subject_id", sort=True).last()
    gap_days = (last_r["ecg_dt"] - first_r["ecg_dt"]).dt.total_seconds() / 86400.0

    # Strict 4 locked time-gap bins
    bins = {
        "T1_lt1m_1d_to_30d": int(((gap_days >= 1.0) & (gap_days < 30.0)).sum()),
        "T2_1m_12m_30d_to_365d": int(((gap_days >= 30.0) & (gap_days < 365.0)).sum()),
        "T3_1y_3y_365d_to_1095d": int(((gap_days >= 365.0) & (gap_days < 1095.0)).sum()),
        "T4_gt3y_ge_1095d": int((gap_days >= 1095.0).sum()),
    }
    assert sum(bins.values()) == len(remaining_cross), f"Sum mismatch: {sum(bins.values())} vs {len(remaining_cross)}"
    assert waveforms_accessed == 0

    power = run_power_analysis(bins)

    out = {
        "run_id": "run_20261208T0205Z_d2_nc_I1r_v1",
        "waveforms_accessed": 0,
        "s0_chexpert_sealed_intact": 24352,
        "s1_total_sealed": 68173,
        "s1_cross_cart_initial": len(s1_cross_all),
        "i1b_used_cross_cart": len(used_i1b_cross),
        "s1_remaining_untouched_cross_cart": len(remaining_cross),
        "zero_overlap_with_c1c_and_i1b_verified": True,
        "time_gap_bin_counts": bins,
        "gap_days_quantiles": {
            "p10": round(float(np.percentile(gap_days, 10)), 1),
            "p25": round(float(np.percentile(gap_days, 25)), 1),
            "p50_median": round(float(np.percentile(gap_days, 50)), 1),
            "p75": round(float(np.percentile(gap_days, 75)), 1),
            "p90": round(float(np.percentile(gap_days, 90)), 1),
            "max": round(float(np.max(gap_days)), 1),
        },
        "power_analysis": power,
    }
    (OUT_DIR / "I1c_PRIME_METADATA_AND_POWER.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
