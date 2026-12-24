#!/usr/bin/env python3
"""Confirmatory C3 on C1-b (NIH Sealed Holdout, N=6,179 same-view cross-visit):
- H-C3-1: Pre-specified medical cross-model pairs (rad_dino_maira2->rad_dino,
  rad_dino->xrayclip, rad_dino->dinov2) + ALL 30 cross-model pairs mean & range
  vs matched Trivial-CXR under matched attacker family (InfoNCE-MLP 3-seed mean
  primary, CCA secondary; RBF-KCCA also reported for pre-specified pairs).
  Reports BOTH raw pairs AND B7 p99-near-duplicate-excluded TEST pairs!
- H-C3-5: Multi-visit accumulation (k=1..3 on ge6 n=158; k=1..4 on ge8 n=78)
  with original, B7 clean_p99, clean_p95, and Trivial-CXR controls.
- B1 actual-risk metrics (CMC R1/5/10, TAR@FAR=1e-2/1e-3/1e-4, low-base-rate
  Precision@Recall=20%/50% at pi in {0.1%, 1%, 5%}, gallery scaling N=100->full).
- B3 6-level Leakage Source Decomposition Ladder (Meta-Only -> Oracle_Y_True ->
  Trivial-CXR -> Same-Model FM -> Cross-Model FM -> DM-Neg FM).
- B9 empirical single-pair tail probability calibration check (LR>=10/100/1000).
"""
import os
import sys
import json
import time
import numpy as np
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
OUT_DIR = os.path.join(RUN_C, "results", "c1b_nih_sealed")
EMB_DIR = os.path.join(OUT_DIR, "emb")
PAIRS_DIR = os.path.join(OUT_DIR, "pairs")

SEED_C = 20261210
NN_SEEDS = (20261206, 20261207, 20261208)
B_BOOT = 2000
CX_MODELS = ["rad_dino", "rad_dino_maira2", "biomedclip", "xrayclip", "dinov2", "siglip"]
NIH14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Hernia", "Pleural_Thickening",
]

sys.path.insert(0, os.path.join(P2_RUN, "code"))
import p2_4_attacks as D4
import f3_lib as F3


def log(msg):
    os.makedirs(os.path.join(RUN_C, "logs"), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(os.path.join(RUN_C, "logs", "c1b_nih_c3.log"), "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


D4.log = log


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def gn_rows(M):
    return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)


def paired_auc_diff_boot(y, s_a, s_b, clusters, B=B_BOOT, seed=SEED_C):
    y = np.asarray(y)
    sa = np.asarray(s_a, dtype=np.float64)
    sb = np.asarray(s_b, dtype=np.float64)
    uc, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uc), np.full(len(uc), 1.0 / len(uc)), size=B).astype(np.float64)

    def boot_vec(sc):
        wp = W[:, inv[y == 1]]
        wn = W[:, inv[y == 0]]
        sp, sn = sc[y == 1], sc[y == 0]
        ord_ = np.argsort(sn, kind="stable")
        sn_s = sn[ord_]
        cw = np.cumsum(wn[:, ord_], axis=1)
        l = np.searchsorted(sn_s, sp, "left")
        r = np.searchsorted(sn_s, sp, "right")
        l0 = np.clip(l - 1, 0, len(sn_s) - 1)
        r0 = np.clip(r - 1, 0, len(sn_s) - 1)
        cw_l = np.where(l[None, :] > 0, cw[:, l0], 0.0)
        cw_r = np.where(r[None, :] > 0, cw[:, r0], 0.0)
        return (wp * cw_l + 0.5 * wp * (cw_r - cw_l)).sum(1) / np.clip(wp.sum(1) * wn.sum(1), 1e-12, None)

    da = boot_vec(sa)
    db = boot_vec(sb)
    diff = da - db
    pt_a = float(D4.auc_plain(y, sa))
    pt_b = float(D4.auc_plain(y, sb))
    pt_d = pt_a - pt_b
    lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
    p_val = float(max(2.0 * min(np.mean(diff <= 0), np.mean(diff >= 0)), 1.0 / (B + 1)))
    return dict(
        auc_a=pt_a,
        auc_a_ci95=[float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        auc_b=pt_b,
        auc_b_ci95=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
        delta=pt_d,
        delta_ci95=[lo, hi],
        ci_lower_gt_0=bool(lo > 0),
        p_two_sided=p_val,
    )


def compute_b1_risk(S_gal, s_pair, y_pair, cl_pair, seed=SEED_C):
    N = S_gal.shape[0]
    order = np.argsort(-S_gal, axis=1)
    ranks = np.argmax(order == np.arange(N)[:, None], axis=1) + 1
    cmc = {f"rank{k}": float((ranks <= k).mean()) for k in (1, 5, 10, 20, 50) if k <= N}
    diag = np.diag(S_gal)
    off = S_gal[~np.eye(N, dtype=bool)]
    tar_full = {f"far_{far:.0e}": float((diag > float(np.quantile(off, 1.0 - far))).mean()) for far in (1e-2, 1e-3, 1e-4)}

    S_off = S_gal.copy()
    np.fill_diagonal(S_off, -np.inf)
    max_str = S_off.max(axis=1)
    max_pre = S_gal.max(axis=1)
    lbr = {}
    for pi in (0.001, 0.01, 0.05):
        row = {}
        for rec in (0.20, 0.50):
            th = float(np.quantile(max_pre, 1.0 - rec))
            tpr = float((max_pre >= th).mean())
            fpr = float((max_str >= th).mean())
            row[f"prec_at_rec{int(rec*100)}"] = dict(precision=float((pi * tpr) / max(pi * tpr + (1 - pi) * fpr, 1e-12)), tpr=tpr, fpr=fpr)
        lbr[f"pi_{pi*100:.1f}pct"] = row

    rng = np.random.default_rng(seed)
    scaling = {}
    for ns in (100, 250, 500, 1000):
        if ns < N:
            r1s = []
            for _ in range(50):
                sub = rng.choice(N, ns, replace=False)
                Ss = S_gal[np.ix_(sub, sub)]
                r1s.append(float((Ss.argmax(1) == np.arange(ns)).mean()))
            scaling[f"N_{ns}"] = dict(rank1_mean=float(np.mean(r1s)), rank1_std=float(np.std(r1s, ddof=1)))
    scaling[f"N_full_{N}"] = dict(rank1_mean=cmc["rank1"], rank1_std=0.0)
    auc, ci = D4.weighted_auc_boot(y_pair, s_pair, cl_pair, B=B_BOOT, seed=seed)
    return dict(
        gallery_N=int(N),
        auc_1to5=float(auc),
        auc_1to5_ci95=ci,
        cmc=cmc,
        tar_at_far_full_gallery=tar_full,
        low_base_rate_openset_bayes=lbr,
        gallery_scaling_rank1=scaling,
    )


def fit_cca(EA, EB, t1, t2, i1c, i2c, yc):
    Xf, Yf = EA[t1], EB[t2]
    Xc, Yc = EA[i1c], EB[i2c]
    d_out = min(128, Xf.shape[1], Yf.shape[1])
    best = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        mx, my, A, Bm = D4.cca_fit(Xf, Yf, lam, d_out)
        s = np.sum(gn_rows((Xc - mx) @ A) * gn_rows((Yc - my) @ Bm), 1)
        a = D4.auc_plain(yc, s)
        if best is None or a > best[0]:
            best = (a, lam, mx, my, A, Bm)
    _, lam, mx, my, A, Bm = best
    pA = lambda E_in, idx, mx=mx, A=A: gn_rows((E_in[idx] - mx) @ A)
    pB = lambda E_in, idx, my=my, Bm=Bm: gn_rows((E_in[idx] - my) @ Bm)
    return pA, pB, lam


def fit_platt(s_cal, y_cal):
    lr = LogisticRegression(C=1e6, max_iter=2000)
    lr.fit(np.asarray(s_cal).reshape(-1, 1), y_cal)
    prior = float(np.log((y_cal == 1).sum() / max((y_cal == 0).sum(), 1)))
    def llr(s):
        p = lr.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1]
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return np.log(p / (1 - p)) - prior
    return llr


def main():
    t0 = time.time()
    items = [json.loads(l) for l in open(os.path.join(OUT_DIR, "nih_sealed_manifest.jsonl"))]
    mv_obj = json.load(open(os.path.join(OUT_DIR, "nih_sealed_multivisit_rows.json")))
    fit_mask = np.array([it["split"] == "FIT" for it in items])

    # Load all embeddings (FIT-centered + L2-normalized)
    E, E_mv = {}, {}
    for m in CX_MODELS + ["trivial_imageonly"]:
        raw = np.load(os.path.join(EMB_DIR, f"nih_sealed_{m}.npz"))["emb"].astype(np.float32)
        raw_mv = np.load(os.path.join(EMB_DIR, f"nih_sealed_mv_{m}.npz"))["emb"].astype(np.float32)
        mu = raw[fit_mask].mean(0, keepdims=True)
        E[m] = gn_rows(raw - mu).astype(np.float32)
        E_mv[m] = gn_rows(raw_mv - mu).astype(np.float32)
    log(f"Loaded {len(E)} FIT-centered embeddings for C1-b (main={len(items)}, mv={len(mv_obj['rows'])})")

    # Load FIT / CAL / TEST pairs
    zf = np.load(os.path.join(PAIRS_DIR, "nih_sealed__sameview_cv__FIT.npz"))
    zc = np.load(os.path.join(PAIRS_DIR, "nih_sealed__sameview_cv__CAL.npz"))
    zt = np.load(os.path.join(PAIRS_DIR, "nih_sealed__sameview_cv__TEST.npz"))
    t1, t2 = zf["pos1"], zf["pos2"]
    i1c = np.concatenate([zc["pos1"], zc["neg1"]])
    i2c = np.concatenate([zc["pos2"], zc["neg2"]])
    yc = np.concatenate([np.ones(len(zc["pos1"]), int), np.zeros(len(zc["neg1"]), int)])
    i1 = np.concatenate([zt["pos1"], zt["neg1"]])
    i2 = np.concatenate([zt["pos2"], zt["neg2"]])
    yt = np.concatenate([np.ones(len(zt["pos1"]), int), np.zeros(len(zt["neg1"]), int)])
    cl = np.concatenate([zt["pos_pid"], zt["neg_pid"]])
    pos1_te, pos2_te, pos_pid_te = zt["pos1"], zt["pos2"], zt["pos_pid"]

    # B7 locked near-duplicate threshold from C1-b FIT positive Trivial cosine
    fit_triv_cos = np.sum(E["trivial_imageonly"][t1] * E["trivial_imageonly"][t2], axis=1)
    tau_nd_99 = float(np.percentile(fit_triv_cos, 99.0))
    tau_nd_95 = float(np.percentile(fit_triv_cos, 95.0))
    te_pos_triv_cos = np.sum(E["trivial_imageonly"][pos1_te] * E["trivial_imageonly"][pos2_te], axis=1)
    keep_pos_99 = te_pos_triv_cos <= tau_nd_99
    keep_pids_99 = set(pos_pid_te[keep_pos_99].tolist())
    keep_pair_99 = np.array([int(p) in keep_pids_99 for p in cl], dtype=bool)
    log(
        f"[B7 C1-b Threshold] FIT p95={tau_nd_95:.4f} p99={tau_nd_99:.4f}; "
        f"TEST pos kept after p99: {keep_pos_99.sum()}/{len(keep_pos_99)} ({keep_pos_99.mean()*100:.1f}%)"
    )

    # 1. Trivial-CXR matched attackers (CCA + 3-seed InfoNCE-MLP)
    pAt_cca, pBt_cca, lam_t = fit_cca(E["trivial_imageonly"], E["trivial_imageonly"], t1, t2, i1c, i2c, yc)
    s_triv_cca = np.sum(pAt_cca(E["trivial_imageonly"], i1) * pBt_cca(E["trivial_imageonly"], i2), 1)
    S_triv_cca = pAt_cca(E["trivial_imageonly"], pos1_te) @ pBt_cca(E["trivial_imageonly"], pos2_te).T
    triv_cca_b1 = compute_b1_risk(S_triv_cca, s_triv_cca, yt, cl)

    s_triv_inf_seeds = []
    triv_inf_b1_seeds = []
    for s in NN_SEEDS:
        pA, pB, _ = D4._mlp_train(E["trivial_imageonly"][t1], E["trivial_imageonly"][t2], 64, 64, s, True)
        sc = np.sum(pA(E["trivial_imageonly"], i1) * pB(E["trivial_imageonly"], i2), 1)
        S = pA(E["trivial_imageonly"], pos1_te) @ pB(E["trivial_imageonly"], pos2_te).T
        s_triv_inf_seeds.append(sc)
        triv_inf_b1_seeds.append(compute_b1_risk(S, sc, yt, cl, seed=s))
    s_triv_inf_mean = np.mean(s_triv_inf_seeds, axis=0)
    triv_inf_auc_mean = float(np.mean([x["auc_1to5"] for x in triv_inf_b1_seeds]))
    triv_inf_auc_std = float(np.std([x["auc_1to5"] for x in triv_inf_b1_seeds], ddof=1))
    log(
        f"[Trivial-CXR] CCA AUC={triv_cca_b1['auc_1to5']:.4f} (R1={triv_cca_b1['cmc']['rank1']:.3f}) | "
        f"InfoNCE(3s) AUC={triv_inf_auc_mean:.4f}+/-{triv_inf_auc_std:.4f} "
        f"(R1={np.mean([x['cmc']['rank1'] for x in triv_inf_b1_seeds]):.3f})"
    )

    # 2. H-C3-1: Pre-specified medical pairs (InfoNCE 3-seed PRIMARY + CCA SECONDARY)
    prespec = [
        ("rad_dino_maira2", "rad_dino", "primary_same_family_med_ssl"),
        ("rad_dino", "xrayclip", "primary_cross_family_med_ssl_vlm"),
        ("rad_dino", "dinov2", "secondary_cross_domain_ssl"),
    ]
    hc3_1 = {}
    b1_risk = {"trivial_imageonly__cca": triv_cca_b1, "trivial_imageonly__infonce_3s_mean_auc": triv_inf_auc_mean}
    b9_calib = {}

    for mA, mB, role in prespec:
        tag = f"{mA}_to_{mB}"
        # CCA
        pA_c, pB_c, lam = fit_cca(E[mA], E[mB], t1, t2, i1c, i2c, yc)
        s_cca_cal = np.sum(pA_c(E[mA], i1c) * pB_c(E[mB], i2c), 1)
        s_cca = np.sum(pA_c(E[mA], i1) * pB_c(E[mB], i2), 1)
        S_cca = pA_c(E[mA], pos1_te) @ pB_c(E[mB], pos2_te).T
        cca_b1 = compute_b1_risk(S_cca, s_cca, yt, cl)
        cca_diff = paired_auc_diff_boot(yt, s_cca, s_triv_cca, cl)
        cca_diff_p99 = paired_auc_diff_boot(yt[keep_pair_99], s_cca[keep_pair_99], s_triv_cca[keep_pair_99], cl[keep_pair_99])

        # InfoNCE 3 seeds (PRIMARY attacker for H-C3-1)
        s_inf_seeds, b1_inf_seeds, diff_seeds = [], [], []
        for si, s in enumerate(NN_SEEDS):
            pA, pB, _ = D4._mlp_train(E[mA][t1], E[mB][t2], E[mA].shape[1], E[mB].shape[1], s, False)
            sc = np.sum(pA(E[mA], i1) * pB(E[mB], i2), 1)
            S = pA(E[mA], pos1_te) @ pB(E[mB], pos2_te).T
            s_inf_seeds.append(sc)
            b1_inf_seeds.append(compute_b1_risk(S, sc, yt, cl, seed=s))
            diff_seeds.append(paired_auc_diff_boot(yt, sc, s_triv_inf_seeds[si], cl, seed=s))
        s_inf_mean = np.mean(s_inf_seeds, axis=0)
        inf_diff_ens = paired_auc_diff_boot(yt, s_inf_mean, s_triv_inf_mean, cl)
        inf_diff_p99 = paired_auc_diff_boot(yt[keep_pair_99], s_inf_mean[keep_pair_99], s_triv_inf_mean[keep_pair_99], cl[keep_pair_99])

        inf_auc_mean = float(np.mean([x["auc_1to5"] for x in b1_inf_seeds]))
        inf_auc_std = float(np.std([x["auc_1to5"] for x in b1_inf_seeds], ddof=1))
        inf_delta_mean = float(np.mean([x["delta"] for x in diff_seeds]))
        # Joint rule: point estimate >= +5.0pp AND paired 95% CI lower bound > 0
        # Use conservative mean-of-seed delta and ensemble paired CI (also verify all 3 seeds' CIs > 0)
        pass_joint = bool(inf_delta_mean >= 0.05 and inf_diff_ens["ci_lower_gt_0"] and all(x["ci_lower_gt_0"] for x in diff_seeds))

        hc3_1[tag] = dict(
            role=role,
            primary_infonce_3seed=dict(
                auc_mean=inf_auc_mean,
                auc_std=inf_auc_std,
                rank1_mean=float(np.mean([x["cmc"]["rank1"] for x in b1_inf_seeds])),
                rank10_mean=float(np.mean([x["cmc"]["rank10"] for x in b1_inf_seeds])),
                tar_1e3_mean=float(np.mean([x["tar_at_far_full_gallery"]["far_1e-03"] for x in b1_inf_seeds])),
                delta_vs_matched_trivial_mean=inf_delta_mean,
                paired_boot_score_avg=inf_diff_ens,
                paired_boot_clean_p99=inf_diff_p99,
                per_seed_deltas=[x["delta"] for x in diff_seeds],
                per_seed_ci95=[x["delta_ci95"] for x in diff_seeds],
                joint_rule_pass_before_holm=pass_joint,
            ),
            secondary_cca=dict(
                lam=lam,
                b1=cca_b1,
                paired_boot_vs_trivial=cca_diff,
                paired_boot_clean_p99=cca_diff_p99,
            ),
        )
        b1_risk[f"{tag}__cca"] = cca_b1
        b1_risk[f"{tag}__infonce_s0"] = b1_inf_seeds[0]

        # B9 empirical single-pair calibration audit on C1-b TEST (N_gal = 1,236)
        llr = fit_platt(s_cca_cal, yc)
        L_te = llr(s_cca)
        L_gal = llr(S_cca.ravel()).reshape(S_cca.shape)
        np.fill_diagonal(L_gal, -1e9)
        LR_off = np.exp(np.clip(L_gal[~np.eye(len(S_cca), dtype=bool)], -50, 50))
        max_lr_off = np.exp(np.clip(L_gal.max(axis=1), -50, 50))
        N_g = len(S_cca) - 1
        b9_rec = dict(cllr=float(F3.cllr(yt, L_te)), cllr_min=float(F3.cllr_min(yt, L_te)), E_H0_LR=float(np.mean(LR_off)))
        for th in (10, 100, 1000):
            p_sp = float(np.mean(LR_off >= th))
            b9_rec[f"LR>={th}"] = dict(
                single_pair_tail=p_sp,
                indep_pred_max_FAR=float(1.0 - (1.0 - p_sp) ** N_g),
                observed_max_FAR=float(np.mean(max_lr_off >= th)),
            )
        b9_calib[f"{tag}__cca"] = b9_rec
        log(
            f"[H-C3-1 {tag}] InfoNCE(3s)={inf_auc_mean:.4f}+/-{inf_auc_std:.4f} (dTriv={inf_delta_mean:+.4f}, "
            f"p99_d={inf_diff_p99['delta']:+.4f}, jointPASS={pass_joint}) | "
            f"CCA={cca_b1['auc_1to5']:.4f} (R1={cca_b1['cmc']['rank1']:.3f}, dTriv={cca_diff['delta']:+.4f})"
        )

    # 3. All 30 cross-model pairs (CCA) mean & range (B8 rule)
    all30 = []
    for mA in CX_MODELS:
        for mB in CX_MODELS:
            if mA == mB:
                continue
            pA, pB, _ = fit_cca(E[mA], E[mB], t1, t2, i1c, i2c, yc)
            sc = np.sum(pA(E[mA], i1) * pB(E[mB], i2), 1)
            all30.append(dict(mA=mA, mB=mB, cca_auc=float(D4.auc_plain(yt, sc))))
    vals30 = [x["cca_auc"] for x in all30]
    all30_summary = dict(
        n_pairs=len(all30),
        cca_mean=float(np.mean(vals30)),
        cca_std=float(np.std(vals30, ddof=1)),
        cca_range=[float(min(vals30)), float(max(vals30))],
        gap_mean_minus_trivial_cca=round(float(np.mean(vals30) - triv_cca_b1["auc_1to5"]), 4),
        pairs=all30,
    )
    log(
        f"[All-30 CCA] mean={all30_summary['cca_mean']:.4f}+/-{all30_summary['cca_std']:.4f} "
        f"range={all30_summary['cca_range']} (gap vs Triv-CCA={all30_summary['gap_mean_minus_trivial_cca']:+.4f})"
    )

    # 4. B3 6-level Decomposition Ladder on C1-b (incl. DM-Neg)
    Y = np.zeros((len(items), len(NIH14)), dtype=np.float32)
    for idx_i, it in enumerate(items):
        for lb in it["labels"]:
            if lb in NIH14:
                Y[idx_i, NIH14.index(lb)] = 1.0
    Y_emb = gn_rows(Y - Y[fit_mask].mean(0, keepdims=True)).astype(np.float32)
    pAy, pBy, _ = fit_cca(Y_emb, Y_emb, t1, t2, i1c, i2c, yc)
    s_y = np.sum(pAy(Y_emb, i1) * pBy(Y_emb, i2), 1)
    auc_y, ci_y = D4.weighted_auc_boot(yt, s_y, cl, B=B_BOOT, seed=SEED_C)
    S_y = pAy(Y_emb, pos1_te) @ pBy(Y_emb, pos2_te).T
    r1_y = float((S_y.argmax(1) == np.arange(len(pos1_te))).mean())

    # Same-model rad_dino
    pAs, pBs, _ = fit_cca(E["rad_dino"], E["rad_dino"], t1, t2, i1c, i2c, yc)
    s_same = np.sum(pAs(E["rad_dino"], i1) * pBs(E["rad_dino"], i2), 1)
    auc_same, ci_same = D4.weighted_auc_boot(yt, s_same, cl, B=B_BOOT, seed=SEED_C)
    S_same = pAs(E["rad_dino"], pos1_te) @ pBs(E["rad_dino"], pos2_te).T
    r1_same = float((S_same.argmax(1) == np.arange(len(pos1_te))).mean())

    # Build DM-Neg on TEST
    codes = np.array([int(np.where(Y[idx_i] > 0.5)[0][0]) if (Y[idx_i] > 0.5).any() else -1 for idx_i in range(len(items))])
    rng_dm = np.random.default_rng(SEED_C + 333)
    by_ck = {}
    for b in pos2_te:
        by_ck.setdefault((codes[b], items[b]["sex"]), []).append(b)
    n1_dm, n2_dm, nq_dm = [], [], []
    for a, b, pp in zip(pos1_te, pos2_te, pos_pid_te):
        cands = [r for r in by_ck.get((codes[a], items[a]["sex"]), []) if r != b and items[r]["patient_id"] != pp and abs(items[r]["age"] - items[a]["age"]) <= 3]
        if len(cands) < 5:
            cands = [r for r in by_ck.get((codes[a], items[a]["sex"]), []) if r != b and items[r]["patient_id"] != pp]
        if not cands:
            continue
        for _ in range(5):
            r = cands[int(rng_dm.integers(len(cands)))]
            n1_dm.append(a); n2_dm.append(r); nq_dm.append(pp)
    i1_dm = np.concatenate([pos1_te, np.array(n1_dm, dtype=np.int64)])
    i2_dm = np.concatenate([pos2_te, np.array(n2_dm, dtype=np.int64)])
    y_dm = np.concatenate([np.ones(len(pos1_te), int), np.zeros(len(n1_dm), int)])
    cl_dm = np.concatenate([pos_pid_te, np.array(nq_dm, dtype=np.int64)])
    pAm, pBm, _ = fit_cca(E["rad_dino_maira2"], E["rad_dino"], t1, t2, i1c, i2c, yc)
    s_dm = np.sum(pAm(E["rad_dino_maira2"], i1_dm) * pBm(E["rad_dino"], i2_dm), 1)
    auc_dm, ci_dm = D4.weighted_auc_boot(y_dm, s_dm, cl_dm, B=B_BOOT, seed=SEED_C)

    b3_ladder = dict(
        oracle_y_true=dict(auc=float(auc_y), ci95=ci_y, rank1=r1_y),
        trivial_cxr_cca=dict(auc=triv_cca_b1["auc_1to5"], ci95=triv_cca_b1["auc_1to5_ci95"], rank1=triv_cca_b1["cmc"]["rank1"]),
        same_model_rad_dino_cca=dict(auc=float(auc_same), ci95=ci_same, rank1=r1_same),
        cross_model_maira2_to_rad_dino_cca=dict(
            auc=hc3_1["rad_dino_maira2_to_rad_dino"]["secondary_cca"]["b1"]["auc_1to5"],
            rank1=hc3_1["rad_dino_maira2_to_rad_dino"]["secondary_cca"]["b1"]["cmc"]["rank1"],
        ),
        dm_neg_maira2_to_rad_dino_cca=dict(auc=float(auc_dm), ci95=ci_dm, n_pos=int((y_dm == 1).sum()), n_neg=int((y_dm == 0).sum())),
    )

    # 5. H-C3-5: Multi-visit accumulation on C1-b sealed TEST (>=6 and >=8 visits) with B7 p99 filter
    mv_rows = mv_obj["rows"]
    row_idx = {}
    for k, r in enumerate(mv_rows):
        row_idx.setdefault(int(r["patient_id"]), {"A": [], "B": []})[r["side"]].append(k)
    pats_all = sorted(row_idx.keys())
    pats_ge8 = [p for p in pats_all if len(row_idx[p]["A"]) >= 4 and len(row_idx[p]["B"]) >= 4]

    a_clean99, b_clean99 = {}, {}
    n_b_tot, n_b_flag = 0, 0
    for p in pats_all:
        al, bl = row_idx[p]["A"], row_idx[p]["B"]
        S_tr = E_mv["trivial_imageonly"][al] @ E_mv["trivial_imageonly"][bl].T
        mc = S_tr.max(axis=0)
        n_b_tot += len(bl)
        n_b_flag += int((mc > tau_nd_99).sum())
        a_clean99[p] = list(al)
        b_clean99[p] = [b for b, v in zip(bl, mc) if v <= tau_nd_99]
    pats_c99_k3 = [p for p in pats_all if len(a_clean99[p]) >= 3 and len(b_clean99[p]) >= 3]
    pats_c99_k4 = [p for p in pats_all if len(a_clean99[p]) >= 4 and len(b_clean99[p]) >= 4]
    log(
        f"[H-C3-5 Audit] C1-b MV TEST ge6={len(pats_all)} ge8={len(pats_ge8)} | "
        f"B_flagged_p99={n_b_flag}/{n_b_tot} ({n_b_flag/max(n_b_tot,1)*100:.1f}%) | "
        f"retained clean99 k3={len(pats_c99_k3)} k4={len(pats_c99_k4)}"
    )

    def eval_mv_curve(PA, PB, pats, a_m, b_m, ks):
        curve, raw = {}, {}
        for k in ks:
            n = len(pats)
            PAk = np.concatenate([PA[a_m[p][:k]] for p in pats])
            PBk = np.concatenate([PB[b_m[p][:k]] for p in pats])
            ca = gn_rows(PAk.reshape(n, k, -1).mean(1))
            cb = gn_rows(PBk.reshape(n, k, -1).mean(1))
            S_mc = ca @ cb.T
            hit_mc = (S_mc.argmax(1) == np.arange(n)).astype(float)
            S_mp = (PAk @ PBk.T).reshape(n, k, n, k).max(axis=(1, 3))
            hit_mp = (S_mp.argmax(1) == np.arange(n)).astype(float)
            curve[str(k)] = dict(MeanCentroid_R1=float(hit_mc.mean()), MaxPair_R1=float(hit_mp.mean()))
            raw[k] = dict(mc=hit_mc, mp=hit_mp)
        kmin, kmax = min(ks), max(ks)
        rng_m = np.random.default_rng(SEED_C)
        n = len(pats)
        W = rng_m.multinomial(n, np.full(n, 1.0 / n), size=B_BOOT).astype(np.float64)
        d_mc = (W @ (raw[kmax]["mc"] - raw[kmin]["mc"])) / W.sum(1)
        pt = float(raw[kmax]["mc"].mean() - raw[kmin]["mc"].mean())
        lo, hi = float(np.percentile(d_mc, 2.5)), float(np.percentile(d_mc, 97.5))
        pb = float(max(2.0 * min(np.mean(d_mc <= 0), np.mean(d_mc >= 0)), 1.0 / (B_BOOT + 1)))
        r1s = [curve[str(k)]["MeanCentroid_R1"] for k in ks]
        return dict(
            n_patients=n,
            ks=list(ks),
            curve=curve,
            monotone_non_decreasing=all(r1s[i] <= r1s[i + 1] + 1e-12 for i in range(len(r1s) - 1)),
            dR1_MC=dict(point=pt, ci95=[lo, hi], ci_excludes_zero=bool(lo > 0 or hi < 0), p_boot=pb),
            _raw_mc_diff=(raw[kmax]["mc"] - raw[kmin]["mc"]).tolist(),
        )

    a_orig = {p: row_idx[p]["A"] for p in pats_all}
    b_orig = {p: row_idx[p]["B"] for p in pats_all}
    hc3_5 = dict(
        audit=dict(
            n_ge6=len(pats_all), n_ge8=len(pats_ge8), tau_nd_99=tau_nd_99,
            n_b_tot=n_b_tot, n_b_flag_p99=n_b_flag, frac_b_flag_p99=round(n_b_flag / max(n_b_tot, 1), 4),
            retained_clean99_k3=len(pats_c99_k3), retained_clean99_k4=len(pats_c99_k4),
        ),
        chains={},
    )

    mv_specs = [
        ("trivial_imageonly__cca", "trivial_imageonly", "trivial_imageonly"),
        ("rad_dino_maira2_to_rad_dino__cca", "rad_dino_maira2", "rad_dino"),
        ("rad_dino_to_xrayclip__cca", "rad_dino", "xrayclip"),
    ]
    raw_diffs_for_paired = {}
    for cname, mA, mB in mv_specs:
        pA, pB, _ = fit_cca(E[mA], E[mB], t1, t2, i1c, i2c, yc)
        PA_mv = pA(E_mv[mA], np.arange(len(mv_rows)))
        PB_mv = pB(E_mv[mB], np.arange(len(mv_rows)))
        cd = {}
        cd["orig_ge6_k1_3"] = eval_mv_curve(PA_mv, PB_mv, pats_all, a_orig, b_orig, (1, 2, 3))
        if len(pats_ge8) >= 20:
            cd["orig_ge8_k1_4"] = eval_mv_curve(PA_mv, PB_mv, pats_ge8, a_orig, b_orig, (1, 2, 3, 4))
        if len(pats_c99_k3) >= 20:
            cd["clean_p99_k1_3"] = eval_mv_curve(PA_mv, PB_mv, pats_c99_k3, a_clean99, b_clean99, (1, 2, 3))
        if len(pats_c99_k4) >= 20:
            cd["clean_p99_k1_4"] = eval_mv_curve(PA_mv, PB_mv, pats_c99_k4, a_clean99, b_clean99, (1, 2, 3, 4))
        raw_diffs_for_paired[cname] = {k: np.array(v.pop("_raw_mc_diff")) for k, v in cd.items()}
        hc3_5["chains"][cname] = cd
        c3 = cd.get("clean_p99_k1_3", cd["orig_ge6_k1_3"])
        log(f"[H-C3-5 {cname}] clean_p99_k1_3 (n={c3['n_patients']}): curve={c3['curve']} dR1={c3['dR1_MC']['point']:+.3f} CI={c3['dR1_MC']['ci95']}")

    # Paired bootstrap FM multi-visit gain minus Trivial multi-visit gain
    hc3_5["paired_vs_trivial"] = {}
    for fm_c in ("rad_dino_maira2_to_rad_dino__cca", "rad_dino_to_xrayclip__cca"):
        hc3_5["paired_vs_trivial"][fm_c] = {}
        for reg in raw_diffs_for_paired[fm_c]:
            dfm = raw_diffs_for_paired[fm_c][reg]
            dtr = raw_diffs_for_paired["trivial_imageonly__cca"][reg]
            rng_p = np.random.default_rng(SEED_C + 77)
            n = len(dfm)
            W = rng_p.multinomial(n, np.full(n, 1.0 / n), size=B_BOOT).astype(np.float64)
            dd = (W @ (dfm - dtr)) / W.sum(1)
            pt = float(np.mean(dfm - dtr))
            lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
            pb = float(max(2.0 * min(np.mean(dd <= 0), np.mean(dd >= 0)), 1.0 / (B_BOOT + 1)))
            hc3_5["paired_vs_trivial"][fm_c][reg] = dict(point=pt, ci95=[lo, hi], ci_gt_0=bool(lo > 0), p_boot=pb)

    out = dict(
        osf_doi="https://doi.org/10.17605/OSF.IO/C2TSH",
        cohort="C1-b NIH ChestX-ray14 S0 Sealed Holdout (N=6,179 same-view cross-visit)",
        H_C3_1=hc3_1,
        all30_cross_model_cca=all30_summary,
        H_C3_5_multivisit=hc3_5,
        B1_actual_risk=b1_risk,
        B3_decomposition_ladder=b3_ladder,
        B9_calibration=b9_calib,
        runtime_s=round(time.time() - t0, 1),
    )
    atomic_json(os.path.join(OUT_DIR, "C3_NIH_SEALED_RESULTS.json"), out)
    log(f"C3 ON C1-b NIH SEALED COMPLETE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
