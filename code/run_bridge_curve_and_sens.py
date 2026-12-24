#!/usr/bin/env python3
"""Revision Option A Targeted Sensitivity Audits:
1. H-C4-1 Paired-Bridge Sample-Size Learning Curve (N_bridge = 25, 50, 100, 250, 500, 1000, full)
   on C1-b NIH sealed (rad_dino) and C1-c MIMIC-IV-ECG (ecg_resnet1d, hubert_ecg) for
   BioHash_diffkey & IoM_URP_diffkey (CCA + InfoNCE-MLP; 3 subsample seeds), using exact C4 code.
2. Analytic Gaussian mechanism epsilon for sigma in {0.05, 0.1, 0.2, 0.4} (Delta_2=2, delta=1e-5).
"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import norm

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
OUT_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261217T1245Z_d2_nc_revA_bridge_curve_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, os.path.join(RUN_C, "code"))
sys.path.insert(0, os.path.join(P2_RUN, "code"))

import c4_confirmatory_defense as C4
import p2_4_attacks as D4

C4._LOG_PATH = str(OUT_DIR / "bridge_curve.log")
D4.log = lambda m: None

SUBSAMPLE_SEEDS = (20261206, 20261207, 20261208)
N_GRID = [25, 50, 100, 250, 500, 1000, "full"]


def analytic_gaussian_epsilon(sigma: float, sensitivity: float = 2.0, delta: float = 1e-5) -> float:
    def delta_of_eps(eps):
        a = sensitivity / (2.0 * sigma)
        b = eps * sigma / sensitivity
        t1 = float(norm.cdf(a - b))
        log_t2 = eps + float(norm.logcdf(-a - b))
        t2 = math.exp(log_t2) if log_t2 > -700 else 0.0
        return t1 - t2

    lo, hi = 1e-6, 1.0
    while delta_of_eps(hi) > delta and hi < 1e7:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if delta_of_eps(mid) > delta:
            lo = mid
        else:
            hi = mid
    return float(hi)


def eval_bridge_curve_for_cohort(cohort: str, model_override=None):
    cd = C4.CohortData(cohort, model_override=model_override)
    X0 = cd.embs[cd.model]
    tag = f"{cohort}__{cd.model}"
    t1_all, t2_all = cd.t1, cd.t2
    i1c, i2c, yc = cd.i1c, cd.i2c, cd.yc
    i1, i2, yt = cd.i1, cd.i2, cd.yt
    print(f"\n=== H-C4-1 bridge curve: {tag} (FIT pos={len(t1_all)}, TEST pairs={len(yt)}) ===", flush=True)

    bhA, bhB = C4.biohash(X0, C4.KEY_A), C4.biohash(X0, C4.KEY_B)
    imA, imB = C4.iom_urp(X0, C4.KEY_A), C4.iom_urp(X0, C4.KEY_B)

    defenses = [
        ("BioHash_diffkey", bhA, bhB),
        ("IoM_URP_diffkey", imA, imB),
    ]

    cohort_out = {
        "cohort": cohort,
        "model": cd.model,
        "n_fit_pos_full": int(len(t1_all)),
        "n_test_pairs": int(len(yt)),
        "defenses": {},
    }

    for dname, ZA, ZB in defenses:
        c4_json_dir = "c4_nih_sealed" if cohort == "nih_sealed" else "c4_mimic_ecg"
        c4_ref_path = Path(RUN_C) / "results" / c4_json_dir / f"{cohort}__{cd.model}__{dname}.json"
        c4_ref = json.loads(c4_ref_path.read_text())
        zs_worst = float(c4_ref["summary"]["zeroshot_worst"])
        full_ref_worst = float(c4_ref["summary"]["xk_all_worst"])

        d_results = {
            "zeroshot_worst_auc_ref": round(zs_worst, 5),
            "c4_full_adaptive_worst_ref": round(full_ref_worst, 5),
            "curve": [],
        }

        for n_val in N_GRID:
            n_use = len(t1_all) if n_val == "full" else min(int(n_val), len(t1_all))
            seeds_to_run = (SUBSAMPLE_SEEDS[0],) if n_val == "full" else SUBSAMPLE_SEEDS
            cca_aucs, inf_aucs, worst_aucs = [], [], []

            for sd in seeds_to_run:
                rng = np.random.default_rng(sd)
                if n_val == "full":
                    t1_sub, t2_sub = t1_all, t2_all
                else:
                    sel = rng.choice(len(t1_all), size=n_use, replace=False)
                    t1_sub, t2_sub = t1_all[sel], t2_all[sel]

                # 1. CCA (select lambda on CAL, exact C4 protocol)
                best_cal, best_te = -1.0, 0.5
                kdim = max(2, min(128, n_use - 2, ZA.shape[1], ZB.shape[1]))
                for lam in (1e-3, 1e-2, 1e-1, 1.0):
                    try:
                        mx, my, A, B = D4.cca_fit(ZA[t1_sub], ZB[t2_sub], lam, kdim)
                        sc_c = np.sum(C4.gn_rows((ZA[i1c] - mx) @ A) * C4.gn_rows((ZB[i2c] - my) @ B), 1)
                        ac = float(D4.auc_plain(yc, sc_c))
                        if ac > best_cal:
                            best_cal = ac
                            sc_t = np.sum(C4.gn_rows((ZA[i1] - mx) @ A) * C4.gn_rows((ZB[i2] - my) @ B), 1)
                            best_te = float(D4.auc_plain(yt, sc_t))
                    except Exception:
                        pass
                cca_aucs.append(best_te)

                # 2. InfoNCE-MLP (exact C4 protocol)
                try:
                    pA, pB, _ = D4._mlp_train(ZA[t1_sub], ZB[t2_sub], ZA.shape[1], ZB.shape[1], sd, False)
                    ste = np.sum(pA(ZA, i1) * pB(ZB, i2), 1)
                    inf_aucs.append(float(D4.auc_plain(yt, ste)))
                except Exception:
                    inf_aucs.append(float("nan"))

                valid = [v for v in (cca_aucs[-1], inf_aucs[-1]) if not np.isnan(v)]
                worst_aucs.append(max(valid))

            row = {
                "n_bridge_label": str(n_val),
                "n_bridge": int(n_use),
                "n_draws": len(seeds_to_run),
                "cca_mean": round(float(np.nanmean(cca_aucs)), 5),
                "cca_std": round(float(np.nanstd(cca_aucs)), 5),
                "infonce_mean": round(float(np.nanmean(inf_aucs)), 5),
                "infonce_std": round(float(np.nanstd(inf_aucs)), 5),
                "worst_mean": round(float(np.mean(worst_aucs)), 5),
                "worst_std": round(float(np.std(worst_aucs)), 5),
                "rebound_vs_zs_pp": round(100.0 * (float(np.mean(worst_aucs)) - zs_worst), 2),
            }
            d_results["curve"].append(row)
            print(
                f"  {dname:16s} N={str(n_val):>4s} ({n_use:4d}): "
                f"CCA={row['cca_mean']:.4f} InfoNCE={row['infonce_mean']:.4f} | "
                f"Worst={row['worst_mean']:.4f} (+{row['rebound_vs_zs_pp']:.2f} pp vs ZS {zs_worst:.4f})",
                flush=True,
            )

        cohort_out["defenses"][dname] = d_results
        (OUT_DIR / f"bridge_curve_{tag}.json").write_text(json.dumps(cohort_out, indent=2), encoding="utf-8")

    return cohort_out


def main():
    t0 = time.time()
    gauss_eps = {str(sig): round(analytic_gaussian_epsilon(sig, sensitivity=2.0, delta=1e-5), 2) for sig in (0.05, 0.1, 0.2, 0.4)}
    print("=== Analytic Gaussian Mechanism eps (Delta_2=2.0, delta=1e-5) ===", gauss_eps, flush=True)

    all_res = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "analytic_gaussian_eps_delta1e5_L2sens2": gauss_eps,
        "bridge_curves": {},
    }
    for cohort, model_ov in [("nih_sealed", None), ("mimic_ecg", None), ("mimic_ecg", "hubert_ecg")]:
        res = eval_bridge_curve_for_cohort(cohort, model_override=model_ov)
        key = f"{cohort}__{res['model']}"
        all_res["bridge_curves"][key] = res

    all_res["runtime_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "BRIDGE_CURVE_AND_SENS_SUMMARY.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nDONE in {all_res['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()
