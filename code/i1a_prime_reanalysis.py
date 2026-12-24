#!/usr/bin/env python3
"""Track I1-a': Exploratory Re-Analysis Directly Fitting logit(AUC_FM) ~ logit(AUC_Triv).

Eliminates Oldham's mathematical coupling from I1-a.
Computes:
  - Unweighted OLS beta & cohort-cluster bootstrap 95% CI (B=2000)
  - Deming (errors-in-variables) regression using empirical logit-scale SEs from frozen JSONs
  - Leave-One-Cohort-Out (LOCO) CV MAE/RMSE vs intercept-only null
  - Modality-stratified fits (CXR, Fundus, ECG)
  - CheXpert-excluded & CCA sensitivities
Reads ONLY frozen disk outputs; zero new attacks computed.
"""
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

I1_OLD = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T1510Z_d2_nc_I1_v1")
FROZEN = Path("/2020900074/MAP/EvidenceFP/release/MedVec-LinkBench-v1.0/frozen_results")
OUT_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I1r_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def logit(p: float) -> float:
    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(z)))


def deming_slope(x: np.ndarray, y: np.ndarray, lam: float = 1.0):
    """Exact closed-form Deming regression slope & intercept for error variance ratio lam = var(ey)/var(ex)."""
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx, dy = x - xm, y - ym
    sxx = float(np.mean(dx * dx))
    syy = float(np.mean(dy * dy))
    sxy = float(np.mean(dx * dy))
    if abs(sxy) < 1e-12:
        return 0.0, ym
    disc = (syy - lam * sxx) ** 2 + 4.0 * lam * (sxy ** 2)
    beta = ((syy - lam * sxx) + math.sqrt(disc)) / (2.0 * sxy)
    alpha = ym - beta * xm
    return float(beta), float(alpha)


def run_unit_tests():
    # Exact noiseless line y = 0.5 + 0.8 * x -> both OLS and Deming must recover 0.8
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = 0.5 + 0.8 * x
    b, a = deming_slope(x, y, lam=1.0)
    assert abs(b - 0.8) < 1e-10 and abs(a - 0.5) < 1e-10
    # Independent noise check: OLS slope ~0
    b2, _ = deming_slope(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]), lam=1.0)
    assert abs(b2) < 1e-10


def estimate_cell_se_auc(row, b8, cnih, cmim):
    """Extract empirical AUC standard error (from bootstrap 95% CI width / 3.92 or 3-seed s.d., fallback 0.008)."""
    coh = row["cohort"]
    atk = row["attacker"]
    se_triv, se_fm = 0.008, 0.008  # conservative default if not directly logged
    try:
        if coh in ("NIH_AP_PA", "CheXpert_FL", "CheXpert_CV", "ODIR_Raw", "ODIR_CropNorm", "PTBXL_ECG"):
            kmap = {"NIH_AP_PA": "nih", "CheXpert_FL": "chexpert", "CheXpert_CV": "chexpert_cv",
                    "ODIR_Raw": "odir_raw", "ODIR_CropNorm": "odir_cropnorm", "PTBXL_ECG": "ptbxl"}
            t = b8[kmap[coh]]["trivial_p2"]
            if atk == "CCA" and "cca" in t and "ci95" in t["cca"]:
                se_triv = (t["cca"]["ci95"][1] - t["cca"]["ci95"][0]) / 3.92
            elif atk == "InfoNCE_3seed_mean" and "infonce_mlp" in t:
                se_triv = max(float(t["infonce_mlp"].get("auc_std", 0.004)), 0.004)
            mA, mB = row["model_pair"].split("->")
            for p in b8[kmap[coh]]["prespecified_pairs"]:
                if p["model_A"] == mA and p["model_B"] == mB:
                    m = p["metrics"]
                    if atk == "CCA" and "ci95" in m.get("cca", {}):
                        se_fm = (m["cca"]["ci95"][1] - m["cca"]["ci95"][0]) / 3.92
                    elif atk == "InfoNCE_3seed_mean" and "infonce_mlp" in m:
                        se_fm = max(float(m["infonce_mlp"].get("auc_std", 0.004)), 0.004)
        elif coh == "C1b_NIH_Sealed_SV":
            pk = row["model_pair"].replace("->", "_to_")
            if atk == "InfoNCE_3seed_mean":
                se_fm = max(float(cnih["H_C3_1"][pk]["primary_infonce_3seed"]["auc_std"]), 0.003)
                se_triv = 0.004
            else:
                ci_t = cnih["H_C3_1"][pk]["secondary_cca"]["paired_boot_vs_trivial"]["auc_b_ci95"]
                ci_f = cnih["H_C3_1"][pk]["secondary_cca"]["b1"]["auc_1to5_ci95"]
                se_triv = (ci_t[1] - ci_t[0]) / 3.92
                se_fm = (ci_f[1] - ci_f[0]) / 3.92
        elif coh == "C1c_MIMIC_ECG_XCart":
            pk = row["model_pair"].replace("->", "_to_")
            if atk == "InfoNCE_3seed_mean":
                se_fm = max(float(cmim["prespecified_pairs"][pk]["primary_infonce_3seed"]["auc_std"]), 0.003)
                se_triv = 0.003
            else:
                ci_t = cmim["B1_actual_risk"]["trivial_signal_norm__cca"]["auc_1to5_ci95"]
                ci_f = cmim["prespecified_pairs"][pk]["secondary_cca"]["b1"]["auc_1to5_ci95"]
                se_triv = (ci_t[1] - ci_t[0]) / 3.92
                se_fm = (ci_f[1] - ci_f[0]) / 3.92
        elif coh == "C1c_MIMIC_ECG_ZS":
            pk = "ptbxl2mimic__" + row["model_pair"].replace("->", "_to_")
            tz = cmim["H_C3_4b_zeroshot_ptbxl2mimic"]["ptbxl2mimic__trivial_signal_norm_to_trivial_signal_norm"]
            fz = cmim["H_C3_4b_zeroshot_ptbxl2mimic"][pk]
            if atk == "InfoNCE_3seed_mean":
                se_triv = max(float(tz["infonce_3seed_auc_std"]), 0.003)
                se_fm = max(float(fz["infonce_3seed_auc_std"]), 0.003)
            else:
                se_triv = (tz["cca_b1"]["auc_1to5_ci95"][1] - tz["cca_b1"]["auc_1to5_ci95"][0]) / 3.92
                se_fm = (fz["cca_b1"]["auc_1to5_ci95"][1] - fz["cca_b1"]["auc_1to5_ci95"][0]) / 3.92
    except Exception:
        pass
    # Delta-method SE on logit scale: SE_logit = SE_auc / (auc * (1 - auc))
    at, af = float(row["auc_triv"]), float(row["auc_fm"])
    se_lt = se_triv / max(at * (1.0 - at), 1e-4)
    se_lf = se_fm / max(af * (1.0 - af), 1e-4)
    return se_lt, se_lf


def fit_pool(sub_rows, b8, cnih, cmim, n_boot=2000, seed=20261208):
    n = len(sub_rows)
    cohorts = sorted({r["cohort"] for r in sub_rows})
    n_cohorts = len(cohorts)
    x = np.array([float(r["logit_triv"]) for r in sub_rows], dtype=float)
    y = np.array([float(r["logit_fm"]) for r in sub_rows], dtype=float)
    auc_f = np.array([float(r["auc_fm"]) for r in sub_rows], dtype=float)

    se_pairs = [estimate_cell_se_auc(r, b8, cnih, cmim) for r in sub_rows]
    var_x = float(np.mean([p[0] ** 2 for p in se_pairs]))
    var_y = float(np.mean([p[1] ** 2 for p in se_pairs]))
    lam_emp = var_y / max(var_x, 1e-8)

    # OLS
    X = np.column_stack([np.ones(n), x])
    beta_ols_vec, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    a_ols, b_ols = float(beta_ols_vec[0]), float(beta_ols_vec[1])
    yhat = X @ beta_ols_vec
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_ols = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    r_p, p_p = pearsonr(x, y) if (n >= 3 and np.std(x) > 1e-8 and np.std(y) > 1e-8) else (0.0, 1.0)
    rho_s, p_s = spearmanr(x, y) if (n >= 3 and np.std(x) > 1e-8 and np.std(y) > 1e-8) else (0.0, 1.0)

    # Deming (empirical lambda & orthogonal lambda=1)
    b_dem, a_dem = deming_slope(x, y, lam=lam_emp)
    b_dem1, a_dem1 = deming_slope(x, y, lam=1.0)

    # Cohort-cluster bootstrap
    rng = np.random.default_rng(seed)
    by_coh = {c: [i for i, r in enumerate(sub_rows) if r["cohort"] == c] for c in cohorts}
    b_ols_boot, b_dem_boot, b_dem1_boot = [], [], []
    if n_cohorts >= 3:
        for _ in range(n_boot):
            drawn = rng.choice(cohorts, size=n_cohorts, replace=True)
            idx = np.array([i for c in drawn for i in by_coh[c]], dtype=int)
            xb, yb = x[idx], y[idx]
            if np.std(xb) < 1e-8:
                continue
            Xb = np.column_stack([np.ones(len(idx)), xb])
            bb, _, _, _ = np.linalg.lstsq(Xb, yb, rcond=None)
            b_ols_boot.append(float(bb[1]))
            bd, _ = deming_slope(xb, yb, lam=lam_emp)
            bd1, _ = deming_slope(xb, yb, lam=1.0)
            b_dem_boot.append(bd)
            b_dem1_boot.append(bd1)

    def ci95(arr):
        if len(arr) < 20:
            return [None, None]
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    # LOCO CV (only if >=3 cohorts)
    loco_info = None
    if n_cohorts >= 3:
        preds, nulls = np.zeros(n), np.zeros(n)
        for c in cohorts:
            te = np.array([i for i, r in enumerate(sub_rows) if r["cohort"] == c], dtype=int)
            tr = np.array([i for i, r in enumerate(sub_rows) if r["cohort"] != c], dtype=int)
            Xtr = np.column_stack([np.ones(len(tr)), x[tr]])
            btr, _, _, _ = np.linalg.lstsq(Xtr, y[tr], rcond=None)
            preds[te] = np.column_stack([np.ones(len(te)), x[te]]) @ btr
            nulls[te] = float(np.mean(y[tr]))
        auc_pred = np.array([sigmoid(v) for v in preds])
        auc_null = np.array([sigmoid(v) for v in nulls])
        loco_info = {
            "mae_logit_fm": round(float(np.mean(np.abs(preds - y))), 4),
            "rmse_logit_fm": round(float(np.sqrt(np.mean((preds - y) ** 2))), 4),
            "null_mae_logit_fm": round(float(np.mean(np.abs(nulls - y))), 4),
            "null_rmse_logit_fm": round(float(np.sqrt(np.mean((nulls - y) ** 2))), 4),
            "improves_over_constant_fm_null": bool(np.sqrt(np.mean((preds - y) ** 2)) < np.sqrt(np.mean((nulls - y) ** 2))),
            "mae_auc_fm": round(float(np.mean(np.abs(auc_pred - auc_f))), 4),
            "null_mae_auc_fm": round(float(np.mean(np.abs(auc_null - auc_f))), 4),
        }

    return {
        "n_cells": n,
        "n_cohorts": n_cohorts,
        "cohorts": cohorts,
        "n_exploratory": sum(1 for r in sub_rows if r["epistemic_status"] == "exploratory"),
        "n_confirmatory": sum(1 for r in sub_rows if r["epistemic_status"] == "confirmatory"),
        "ols": {
            "alpha": round(a_ols, 4),
            "beta": round(b_ols, 4),
            "beta_cluster_ci95": ci95(b_ols_boot),
            "r2": round(r2_ols, 4),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": round(float(p_p), 5),
            "spearman_rho": round(float(rho_s), 4),
            "spearman_p": round(float(p_s), 5),
        },
        "deming_empirical_lambda": {
            "lambda_var_y_over_var_x": round(lam_emp, 4),
            "mean_se_logit_triv": round(math.sqrt(var_x), 4),
            "mean_se_logit_fm": round(math.sqrt(var_y), 4),
            "alpha": round(a_dem, 4),
            "beta": round(b_dem, 4),
            "beta_cluster_ci95": ci95(b_dem_boot),
        },
        "deming_orthogonal_lambda1": {
            "alpha": round(a_dem1, 4),
            "beta": round(b_dem1, 4),
            "beta_cluster_ci95": ci95(b_dem1_boot),
        },
        "loco_cv": loco_info,
    }


def make_figure(inf_rows, cca_rows, fit_inf, fit_cca):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    fig.subplots_adjust(wspace=0.28)
    cols = {"CXR": "#0072B2", "Fundus": "#009E73", "ECG": "#D55E00"}
    marks = {"exploratory": "o", "confirmatory": "D"}

    for ax, rows, fit, title in [
        (axes[0], inf_rows, fit_inf, f"a. Primary InfoNCE (n={len(inf_rows)}): logit(FM) ~ logit(Triv)"),
        (axes[1], cca_rows, fit_cca, f"b. Secondary CCA (n={len(cca_rows)}): logit(FM) ~ logit(Triv)"),
    ]:
        for r in rows:
            ax.scatter(float(r["logit_triv"]), float(r["logit_fm"]), color=cols[r["modality"]],
                       marker=marks[r["epistemic_status"]], s=52, edgecolor="black", lw=0.6, alpha=0.9, zorder=4)
        xs = np.linspace(min(float(r["logit_triv"]) for r in rows) - 0.15,
                         max(float(r["logit_triv"]) for r in rows) + 0.15, 100)
        o = fit["ols"]
        d = fit["deming_empirical_lambda"]
        ax.plot(xs, o["alpha"] + o["beta"] * xs, color="#222222", lw=1.6,
                label=f"OLS β={o['beta']:.3f} (CI {o['beta_cluster_ci95']})")
        ax.plot(xs, d["alpha"] + d["beta"] * xs, color="#CC79A7", ls="-.", lw=1.4,
                label=f"Deming β={d['beta']:.3f} (λ={d['lambda_var_y_over_var_x']:.2f})")
        ax.plot(xs, xs, color="#888888", ls=":", lw=1.1, label="Identity (β=1, FM=Triv)")
        ax.set_xlabel("logit(AUC_Triv)")
        ax.set_ylabel("logit(AUC_FM)")
        ax.set_title(title)
        ax.legend(fontsize=7.0, loc="upper left", frameon=True)
        ax.grid(alpha=0.25, ls="--")

    for mod, c in cols.items():
        axes[1].scatter([], [], color=c, marker="o", s=38, edgecolor="black", lw=0.5, label=mod)
    axes[1].legend(fontsize=6.8, loc="lower right", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_I1a_prime_logit_fm_vs_triv.pdf", dpi=300)
    fig.savefig(OUT_DIR / "fig_I1a_prime_logit_fm_vs_triv.png", dpi=220)
    plt.close(fig)


def main():
    run_unit_tests()
    all_rows = list(csv.DictReader(open(I1_OLD / "I1_CELLS.csv", encoding="utf-8")))
    b8 = json.loads((FROZEN / "B8_prespecified_pairs.json").read_text())
    cnih = json.loads((FROZEN / "C3_NIH_SEALED_RESULTS.json").read_text())
    cmim = json.loads((FROZEN / "C3_MIMIC_ECG_RESULTS.json").read_text())

    inf_all = [r for r in all_rows if r["pool"] == "primary_pairwise_auc" and r["attacker"] == "InfoNCE_3seed_mean"]
    inf_nochex = [r for r in inf_all if int(r["is_chexpert"]) == 0]
    cca_all = [r for r in all_rows if r["pool"] == "primary_pairwise_auc" and r["attacker"] == "CCA"]
    cca_nochex = [r for r in cca_all if int(r["is_chexpert"]) == 0]

    out = {
        "run_id": "run_20261208T0205Z_d2_nc_I1r_v1",
        "epistemic_status": "EXPLORATORY_REANALYSIS_DECOUPLED",
        "model": "logit(AUC_FM) = alpha + beta * logit(AUC_Triv)",
        "primary_infonce_all": fit_pool(inf_all, b8, cnih, cmim),
        "primary_infonce_nochex": fit_pool(inf_nochex, b8, cnih, cmim),
        "secondary_cca_all": fit_pool(cca_all, b8, cnih, cmim),
        "secondary_cca_nochex": fit_pool(cca_nochex, b8, cnih, cmim),
        "by_modality_infonce": {
            mod: fit_pool([r for r in inf_all if r["modality"] == mod], b8, cnih, cmim)
            for mod in ("CXR", "Fundus", "ECG")
        },
        "by_modality_cca": {
            mod: fit_pool([r for r in cca_all if r["modality"] == mod], b8, cnih, cmim)
            for mod in ("CXR", "Fundus", "ECG")
        },
    }
    (OUT_DIR / "I1a_PRIME_FIT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    make_figure(inf_all, cca_all, out["primary_infonce_all"], out["secondary_cca_all"])

    print("=== I1-a' DECOUPLED RE-ANALYSIS COMPLETE ===")
    for k in ("primary_infonce_all", "primary_infonce_nochex", "secondary_cca_all", "secondary_cca_nochex"):
        d = out[k]
        print(f"  {k:24s} (n={d['n_cells']:2d}, coh={d['n_cohorts']:2d}): "
              f"OLS β={d['ols']['beta']:+.4f} CI={d['ols']['beta_cluster_ci95']} R2={d['ols']['r2']:.4f} | "
              f"Deming β={d['deming_empirical_lambda']['beta']:+.4f} CI={d['deming_empirical_lambda']['beta_cluster_ci95']} | "
              f"LOCO RMSE={d['loco_cv']['rmse_logit_fm']} vs null={d['loco_cv']['null_rmse_logit_fm']}")
    print("By modality (InfoNCE):")
    for mod, d in out["by_modality_infonce"].items():
        print(f"  {mod:8s} (n={d['n_cells']:2d}, coh={d['n_cohorts']:2d}): OLS β={d['ols']['beta']:+.4f} CI={d['ols']['beta_cluster_ci95']} R2={d['ols']['r2']:.4f} | Deming β={d['deming_empirical_lambda']['beta']:+.4f}")
    print("By modality (CCA):")
    for mod, d in out["by_modality_cca"].items():
        print(f"  {mod:8s} (n={d['n_cells']:2d}, coh={d['n_cohorts']:2d}): OLS β={d['ols']['beta']:+.4f} CI={d['ols']['beta_cluster_ci95']} R2={d['ols']['r2']:.4f} | Deming β={d['deming_empirical_lambda']['beta']:+.4f}")


if __name__ == "__main__":
    main()
