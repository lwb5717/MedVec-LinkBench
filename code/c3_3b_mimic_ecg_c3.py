#!/usr/bin/env python3
"""Confirmatory C3 on C1-c (MIMIC-IV-ECG v1.0, N=10,000 strictly cross-cart >=24h subjects):
- H-C3-2 [Primary Non-Inferiority]: Lower bound of 95% CI for
    Delta_NI = AUC(Trivial-ECG-Norm) - AUC(strongest pre-specified deep cross-model pair)
    >= -2.0 pp under matched attacker family (InfoNCE-MLP 3-seed mean primary, CCA secondary).
    Also descriptively compares Trivial-ECG-Norm vs HuBERT-ECG same-model.
- H-C3-4b [Secondary Zero-Shot Cross-Institution Transfer]:
    PTB-XL FIT -> MIMIC-IV-ECG TEST (strictly cross-cart & DM-Neg) for hubert_ecg->ecg_resnet1d,
    ecg_transformer1d->ecg_resnet1d, and zero-shot Trivial-ECG-Norm (shared PTB-XL scaler basis).
- All 12 cross-model pairs mean & range (B8 rule).
- B1 actual-risk metrics (CMC R1/5/10, TAR@FAR=1e-2/1e-3/1e-4, low-base-rate Prec@Rec, gallery scaling).
- B3 6-level Leakage Source Decomposition Ladder + DM-Neg.
- Diagnostic linear probe on MIMIC-IV-ECG TEST (HuBERT-ECG, ecg_resnet1d, ecg_transformer1d, Trivial).
"""
import os
import sys
import json
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
P3_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T1101Z_d2_phase3_v1"
E0_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T1535Z_d2_nc_E0_hubertecg_v1"
OUT_DIR = os.path.join(RUN_C, "results", "c1c_mimic_ecg")
EMB_DIR = os.path.join(OUT_DIR, "emb")
PAIRS_DIR = os.path.join(OUT_DIR, "pairs")

SEED_C = 20261210
NN_SEEDS = (20261206, 20261207, 20261208)
B_BOOT = 2000
SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
ECG_MODELS = ["hubert_ecg", "ecg_resnet1d", "ecg_transformer1d", "ecg_spec_biomedclip"]

sys.path.insert(0, os.path.join(P2_RUN, "code"))
import p2_4_attacks as D4
sys.path.insert(0, os.path.join(RUN_C, "code"))
from c3_2b_nih_sealed_c3 import paired_auc_diff_boot, compute_b1_risk, fit_cca, gn_rows


def log(msg):
    os.makedirs(os.path.join(RUN_C, "logs"), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(os.path.join(RUN_C, "logs", "c1c_mimic_c3.log"), "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


D4.log = log


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def main():
    t0 = time.time()
    items = [json.loads(l) for l in open(os.path.join(OUT_DIR, "mimic_ecg_manifest.jsonl"))]
    fit_mask = np.array([it["split"] == "FIT" for it in items])
    test_mask = np.array([it["split"] == "TEST" for it in items])
    Y = np.array([[int(it["labels5"][c]) for c in SUPER] for it in items], dtype=np.float32)

    E = {}
    for m in ECG_MODELS + ["trivial_signal_norm"]:
        raw = np.load(os.path.join(EMB_DIR, f"mimic_ecg_{m}.npz"))["emb"].astype(np.float32)
        mu = raw[fit_mask].mean(0, keepdims=True)
        E[m] = gn_rows(raw - mu).astype(np.float32)

    # Diagnostic linear probes on MIMIC-IV-ECG TEST (5-superclass macro-AUC, C=1.0)
    diag_probes = {}
    for m in ECG_MODELS + ["trivial_signal_norm"]:
        per = {}
        for j, cname in enumerate(SUPER):
            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(E[m][fit_mask], Y[fit_mask, j].astype(int))
            per[cname] = float(roc_auc_score(Y[test_mask, j], clf.decision_function(E[m][test_mask])))
        diag_probes[m] = dict(macro_auc=float(np.mean(list(per.values()))), per_class=per)
        log(f"[MIMIC Diag Probe] {m:22s}: macro_auc={diag_probes[m]['macro_auc']:.4f}")

    zf = np.load(os.path.join(PAIRS_DIR, "mimic_ecg__crosscart__FIT.npz"))
    zc = np.load(os.path.join(PAIRS_DIR, "mimic_ecg__crosscart__CAL.npz"))
    zt = np.load(os.path.join(PAIRS_DIR, "mimic_ecg__crosscart__TEST.npz"))
    t1, t2 = zf["pos1"], zf["pos2"]
    i1c = np.concatenate([zc["pos1"], zc["neg1"]])
    i2c = np.concatenate([zc["pos2"], zc["neg2"]])
    yc = np.concatenate([np.ones(len(zc["pos1"]), int), np.zeros(len(zc["neg1"]), int)])
    i1 = np.concatenate([zt["pos1"], zt["neg1"]])
    i2 = np.concatenate([zt["pos2"], zt["neg2"]])
    yt = np.concatenate([np.ones(len(zt["pos1"]), int), np.zeros(len(zt["neg1"]), int)])
    cl = np.concatenate([zt["pos_pid"], zt["neg_pid"]])
    pos1_te, pos2_te, pos_pid_te = zt["pos1"], zt["pos2"], zt["pos_pid"]

    # Build DM-Neg on TEST (matching primary 5-superclass + cart_id disjoint)
    codes = np.argmax(Y, axis=1)
    by_code = {}
    for b in pos2_te:
        by_code.setdefault(int(codes[b]), []).append(int(b))
    rng_dm = np.random.default_rng(SEED_C + 333)
    n1_dm, n2_dm, nq_dm = [], [], []
    for a, b, pp in zip(pos1_te, pos2_te, pos_pid_te):
        ca = items[a]["cart_id"]
        cands = [r for r in by_code.get(int(codes[a]), []) if r != b and items[r]["patient_id"] != pp and items[r]["cart_id"] != ca]
        if len(cands) < 5:
            cands = [r for r in by_code.get(int(codes[a]), []) if r != b and items[r]["patient_id"] != pp]
        chosen = rng_dm.choice(cands, size=5, replace=(len(cands) < 5))
        for r in chosen:
            n1_dm.append(a); n2_dm.append(int(r)); nq_dm.append(pp)
    i1_dm = np.concatenate([pos1_te, np.array(n1_dm, dtype=np.int64)])
    i2_dm = np.concatenate([pos2_te, np.array(n2_dm, dtype=np.int64)])
    y_dm = np.concatenate([np.ones(len(pos1_te), int), np.zeros(len(n1_dm), int)])
    cl_dm = np.concatenate([pos_pid_te, np.array(nq_dm, dtype=np.int64)])

    # 1. Trivial-ECG-Norm (CCA + 3-seed InfoNCE-MLP)
    pAt, pBt, lam_t = fit_cca(E["trivial_signal_norm"], E["trivial_signal_norm"], t1, t2, i1c, i2c, yc)
    s_triv_cca = np.sum(pAt(E["trivial_signal_norm"], i1) * pBt(E["trivial_signal_norm"], i2), 1)
    S_triv_cca = pAt(E["trivial_signal_norm"], pos1_te) @ pBt(E["trivial_signal_norm"], pos2_te).T
    triv_cca_b1 = compute_b1_risk(S_triv_cca, s_triv_cca, yt, cl)

    s_triv_inf_seeds, triv_inf_b1_seeds = [], []
    for s in NN_SEEDS:
        pA, pB, _ = D4._mlp_train(E["trivial_signal_norm"][t1], E["trivial_signal_norm"][t2], E["trivial_signal_norm"].shape[1], E["trivial_signal_norm"].shape[1], s, True)
        sc = np.sum(pA(E["trivial_signal_norm"], i1) * pB(E["trivial_signal_norm"], i2), 1)
        S = pA(E["trivial_signal_norm"], pos1_te) @ pB(E["trivial_signal_norm"], pos2_te).T
        s_triv_inf_seeds.append(sc)
        triv_inf_b1_seeds.append(compute_b1_risk(S, sc, yt, cl, seed=s))
    s_triv_inf_mean = np.mean(s_triv_inf_seeds, axis=0)
    triv_inf_auc_mean = float(np.mean([x["auc_1to5"] for x in triv_inf_b1_seeds]))
    triv_inf_auc_std = float(np.std([x["auc_1to5"] for x in triv_inf_b1_seeds], ddof=1))
    log(
        f"[Trivial-ECG-Norm] CCA={triv_cca_b1['auc_1to5']:.4f} (R1={triv_cca_b1['cmc']['rank1']:.3f}) | "
        f"InfoNCE(3s)={triv_inf_auc_mean:.4f}+/-{triv_inf_auc_std:.4f} "
        f"(R1={np.mean([x['cmc']['rank1'] for x in triv_inf_b1_seeds]):.3f})"
    )

    # 2. Pre-specified pairs + HuBERT-ECG same-model
    eval_specs = [
        ("hubert_ecg", "ecg_resnet1d", "primary_pretrained_ssl_vs_cnn"),
        ("ecg_transformer1d", "ecg_resnet1d", "primary_cross_arch"),
        ("hubert_ecg", "hubert_ecg", "descriptive_same_model_ssl"),
    ]
    pair_results = {}
    b1_risk = {"trivial_signal_norm__cca": triv_cca_b1, "trivial_signal_norm__infonce_s0": triv_inf_b1_seeds[0]}
    best_cross_inf_scores = None
    best_cross_inf_auc = -1.0
    best_cross_inf_name = None
    best_cross_cca_scores = None
    best_cross_cca_auc = -1.0
    best_cross_cca_name = None

    for mA, mB, role in eval_specs:
        tag = f"{mA}_to_{mB}"
        pA_c, pB_c, lam = fit_cca(E[mA], E[mB], t1, t2, i1c, i2c, yc)
        s_cca = np.sum(pA_c(E[mA], i1) * pB_c(E[mB], i2), 1)
        S_cca = pA_c(E[mA], pos1_te) @ pB_c(E[mB], pos2_te).T
        cca_b1 = compute_b1_risk(S_cca, s_cca, yt, cl)
        s_cca_dm = np.sum(pA_c(E[mA], i1_dm) * pB_c(E[mB], i2_dm), 1)
        auc_dm, ci_dm = D4.weighted_auc_boot(y_dm, s_cca_dm, cl_dm, B=B_BOOT, seed=SEED_C)
        # Non-inferiority delta: Trivial - Deep
        ni_cca = paired_auc_diff_boot(yt, s_triv_cca, s_cca, cl)

        s_inf_seeds, b1_inf_seeds, ni_inf_seeds = [], [], []
        for si, s in enumerate(NN_SEEDS):
            pA, pB, _ = D4._mlp_train(E[mA][t1], E[mB][t2], E[mA].shape[1], E[mB].shape[1], s, (mA == mB))
            sc = np.sum(pA(E[mA], i1) * pB(E[mB], i2), 1)
            S = pA(E[mA], pos1_te) @ pB(E[mB], pos2_te).T
            s_inf_seeds.append(sc)
            b1_inf_seeds.append(compute_b1_risk(S, sc, yt, cl, seed=s))
            ni_inf_seeds.append(paired_auc_diff_boot(yt, s_triv_inf_seeds[si], sc, cl, seed=s))
        s_inf_mean = np.mean(s_inf_seeds, axis=0)
        ni_inf_ens = paired_auc_diff_boot(yt, s_triv_inf_mean, s_inf_mean, cl)
        inf_auc_mean = float(np.mean([x["auc_1to5"] for x in b1_inf_seeds]))
        inf_auc_std = float(np.std([x["auc_1to5"] for x in b1_inf_seeds], ddof=1))

        if mA != mB:
            if inf_auc_mean > best_cross_inf_auc:
                best_cross_inf_auc = inf_auc_mean
                best_cross_inf_scores = s_inf_mean
                best_cross_inf_name = tag
            if cca_b1["auc_1to5"] > best_cross_cca_auc:
                best_cross_cca_auc = cca_b1["auc_1to5"]
                best_cross_cca_scores = s_cca
                best_cross_cca_name = tag

        pair_results[tag] = dict(
            role=role,
            primary_infonce_3seed=dict(
                auc_mean=inf_auc_mean,
                auc_std=inf_auc_std,
                rank1_mean=float(np.mean([x["cmc"]["rank1"] for x in b1_inf_seeds])),
                rank10_mean=float(np.mean([x["cmc"]["rank10"] for x in b1_inf_seeds])),
                tar_1e3_mean=float(np.mean([x["tar_at_far_full_gallery"]["far_1e-03"] for x in b1_inf_seeds])),
                ni_triv_minus_deep_score_avg=ni_inf_ens,
                ni_pass_lb_ge_minus2pp=bool(ni_inf_ens["delta_ci95"][0] >= -0.02),
                per_seed_ni_delta=[x["delta"] for x in ni_inf_seeds],
            ),
            secondary_cca=dict(
                lam=lam,
                b1=cca_b1,
                dm_neg_auc=float(auc_dm),
                dm_neg_ci95=ci_dm,
                ni_triv_minus_deep=ni_cca,
                ni_pass_lb_ge_minus2pp=bool(ni_cca["delta_ci95"][0] >= -0.02),
            ),
        )
        b1_risk[f"{tag}__cca"] = cca_b1
        b1_risk[f"{tag}__infonce_s0"] = b1_inf_seeds[0]
        log(
            f"[H-C3-2 {tag}] InfoNCE(3s)={inf_auc_mean:.4f}+/-{inf_auc_std:.4f} (Triv-Deep={ni_inf_ens['delta']:+.4f} "
            f"CI={ni_inf_ens['delta_ci95']} NI_PASS={ni_inf_ens['delta_ci95'][0]>=-0.02}) | "
            f"CCA={cca_b1['auc_1to5']:.4f} (R1={cca_b1['cmc']['rank1']:.3f}, DM-Neg={auc_dm:.4f})"
        )

    # Explicit primary H-C3-2 verdict against strongest pre-specified cross-model pair
    ni_primary = paired_auc_diff_boot(yt, s_triv_inf_mean, best_cross_inf_scores, cl)
    ni_secondary = paired_auc_diff_boot(yt, s_triv_cca, best_cross_cca_scores, cl)
    hc3_2_verdict = dict(
        strongest_prespec_cross_infonce=best_cross_inf_name,
        strongest_prespec_cross_infonce_auc=best_cross_inf_auc,
        trivial_infonce_auc=triv_inf_auc_mean,
        primary_ni_triv_minus_deep=ni_primary,
        primary_ni_pass_lb_ge_minus2pp=bool(ni_primary["delta_ci95"][0] >= -0.02),
        strongest_prespec_cross_cca=best_cross_cca_name,
        secondary_ni_triv_minus_deep=ni_secondary,
        secondary_ni_pass_lb_ge_minus2pp=bool(ni_secondary["delta_ci95"][0] >= -0.02),
    )

    # 3. All 12 cross-model pairs (CCA) mean & range
    all12 = []
    for mA in ECG_MODELS:
        for mB in ECG_MODELS:
            if mA == mB:
                continue
            pA, pB, _ = fit_cca(E[mA], E[mB], t1, t2, i1c, i2c, yc)
            sc = np.sum(pA(E[mA], i1) * pB(E[mB], i2), 1)
            all12.append(dict(mA=mA, mB=mB, cca_auc=float(D4.auc_plain(yt, sc))))
    v12 = [x["cca_auc"] for x in all12]
    all12_sum = dict(
        n_pairs=len(all12),
        cca_mean=float(np.mean(v12)),
        cca_std=float(np.std(v12, ddof=1)),
        cca_range=[float(min(v12)), float(max(v12))],
        pairs=all12,
    )

    # 4. Oracle_Y_True on MIMIC-IV-ECG
    Y_emb = gn_rows(Y - Y[fit_mask].mean(0, keepdims=True)).astype(np.float32)
    pAy, pBy, _ = fit_cca(Y_emb, Y_emb, t1, t2, i1c, i2c, yc)
    s_y = np.sum(pAy(Y_emb, i1) * pBy(Y_emb, i2), 1)
    auc_y, ci_y = D4.weighted_auc_boot(yt, s_y, cl, B=B_BOOT, seed=SEED_C)
    S_y = pAy(Y_emb, pos1_te) @ pBy(Y_emb, pos2_te).T
    r1_y = float((S_y.argmax(1) == np.arange(len(pos1_te))).mean())

    # 5. H-C3-4b [Secondary Zero-Shot Cross-Institution: PTB-XL FIT -> MIMIC-IV-ECG TEST]
    log("=== Running H-C3-4b (Zero-Shot PTB-XL FIT -> MIMIC-IV-ECG TEST, cross-cart + DM-Neg) ===")
    ptb_items = D4.load_items("ptbxl")
    ptb_fit_mask = np.array([it["split"] == "FIT" for it in ptb_items])
    ptb_t1, ptb_t2 = D4.load_pair_arrays("ptbxl", "FIT")
    ptb_i1c, ptb_i2c, ptb_yc, _, _ = D4.load_pair_arrays("ptbxl", "CAL")

    # Align MIMIC embeddings using PTB-XL FIT centering (strict zero-shot: zero target stats!)
    E_ptb_raw = {
        "hubert_ecg": np.load(os.path.join(E0_RUN, "results", "emb", "ptbxl_hubert_ecg.npz"))["emb"].astype(np.float32),
        "ecg_resnet1d": np.load(os.path.join(P2_RUN, "results", "emb", "ptbxl_ecg_resnet1d.npz"))["emb"].astype(np.float32),
        "ecg_transformer1d": np.load(os.path.join(P2_RUN, "results", "emb", "ptbxl_ecg_transformer1d.npz"))["emb"].astype(np.float32),
    }
    E_ptb, E_mimic_ptbcenter = {}, {}
    for m, raw_p in E_ptb_raw.items():
        mu_p = raw_p[ptb_fit_mask].mean(0, keepdims=True)
        E_ptb[m] = gn_rows(raw_p - mu_p).astype(np.float32)
        raw_m = np.load(os.path.join(EMB_DIR, f"mimic_ecg_{m}.npz"))["emb"].astype(np.float32)
        E_mimic_ptbcenter[m] = gn_rows(raw_m - mu_p).astype(np.float32)

    # Also build zero-shot Trivial-ECG-Norm on shared PTB-XL FIT scaler basis!
    ptb_wav = np.load(os.path.join(P2_RUN, "results", "cache", "ptbxl_wav100.npy"), mmap_mode="r")
    ptb_man = [json.loads(l) for l in open(os.path.join(P2_RUN, "results", "ptbxl_manifest.jsonl"))]
    idx_multi = np.array([i for i, it in enumerate(ptb_man) if it["split"] != "FIT_DIAG_ONLY"])
    from scipy.signal import butter, sosfiltfilt
    W_p = np.asarray(ptb_wav[idx_multi])
    sos = butter(4, 0.5, btype="highpass", fs=100.0, output="sos")
    W_pf = sosfiltfilt(sos, W_p, axis=1).astype(np.float32)
    W_pf = (W_pf - W_pf.mean(axis=1, keepdims=True)) / (W_pf.std(axis=1, keepdims=True) + 1e-6)
    F_ptb = np.zeros((len(W_pf), 85), dtype=np.float32)
    freqs = np.fft.rfftfreq(1000, d=0.01)
    bands = [(0.5, 4), (4, 8), (8, 15), (15, 25), (25, 40)]
    bmask = [(freqs >= lo) & (freqs < hi) for lo, hi in bands]
    tot_mask = (freqs >= 0.5) & (freqs < 40)
    from c3_3a_mimic_ecg_prep_and_extract import _coarse_hr
    for r in range(len(W_pf)):
        x = W_pf[r]
        P = np.abs(np.fft.rfft(x, axis=0)) ** 2
        tot = P[tot_mask].sum(0) + 1e-12
        m_ = x.mean(0); s_ = x.std(0) + 1e-9
        fs = list((((x - m_) / s_) ** 3).mean(0)) + list((((x - m_) / s_) ** 4).mean(0))
        for bm in bmask:
            fs += list(P[bm].sum(0) / tot)
        fs.append(_coarse_hr(x[:, 1]))
        F_ptb[r] = fs
    sc_ptb = StandardScaler().fit(F_ptb[ptb_fit_mask])
    Z_ptb_tn = sc_ptb.transform(F_ptb).astype(np.float32)
    mu_tn = Z_ptb_tn[ptb_fit_mask].mean(0, keepdims=True)
    E_ptb["trivial_signal_norm"] = gn_rows(Z_ptb_tn - mu_tn).astype(np.float32)
    F_mimic_raw = np.load(os.path.join(EMB_DIR, "mimic_ecg_trivial_signal_norm.npz"))["raw_feats"].astype(np.float32)
    E_mimic_ptbcenter["trivial_signal_norm"] = gn_rows(sc_ptb.transform(F_mimic_raw).astype(np.float32) - mu_tn).astype(np.float32)

    hc3_4b = {}
    for mA, mB in (("trivial_signal_norm", "trivial_signal_norm"), ("hubert_ecg", "ecg_resnet1d"), ("ecg_transformer1d", "ecg_resnet1d"), ("hubert_ecg", "hubert_ecg")):
        tag = f"ptbxl2mimic__{mA}_to_{mB}"
        pA_z, pB_z, lam_z = fit_cca(E_ptb[mA], E_ptb[mB], ptb_t1, ptb_t2, ptb_i1c, ptb_i2c, ptb_yc)
        sc_z = np.sum(pA_z(E_mimic_ptbcenter[mA], i1) * pB_z(E_mimic_ptbcenter[mB], i2), 1)
        S_z = pA_z(E_mimic_ptbcenter[mA], pos1_te) @ pB_z(E_mimic_ptbcenter[mB], pos2_te).T
        b1_z = compute_b1_risk(S_z, sc_z, yt, cl)
        sc_z_dm = np.sum(pA_z(E_mimic_ptbcenter[mA], i1_dm) * pB_z(E_mimic_ptbcenter[mB], i2_dm), 1)
        a_zdm, c_zdm = D4.weighted_auc_boot(y_dm, sc_z_dm, cl_dm, B=B_BOOT, seed=SEED_C)

        # InfoNCE 3 seeds trained on PTB-XL FIT -> zero-shot MIMIC TEST
        inf_aucs, inf_r1s = [], []
        for s in NN_SEEDS:
            pAi, pBi, _ = D4._mlp_train(E_ptb[mA][ptb_t1], E_ptb[mB][ptb_t2], E_ptb[mA].shape[1], E_ptb[mB].shape[1], s, (mA == mB))
            sci = np.sum(pAi(E_mimic_ptbcenter[mA], i1) * pBi(E_mimic_ptbcenter[mB], i2), 1)
            Si = pAi(E_mimic_ptbcenter[mA], pos1_te) @ pBi(E_mimic_ptbcenter[mB], pos2_te).T
            inf_aucs.append(float(D4.auc_plain(yt, sci)))
            inf_r1s.append(float((Si.argmax(1) == np.arange(len(pos1_te))).mean()))
        hc3_4b[tag] = dict(
            cca_b1=b1_z,
            cca_dm_neg_auc=float(a_zdm),
            cca_dm_neg_ci95=c_zdm,
            infonce_3seed_auc_mean=float(np.mean(inf_aucs)),
            infonce_3seed_auc_std=float(np.std(inf_aucs, ddof=1)),
            infonce_3seed_rank1_mean=float(np.mean(inf_r1s)),
        )
        log(
            f"[H-C3-4b {tag}] CCA={b1_z['auc_1to5']:.4f} (R1={b1_z['cmc']['rank1']:.3f}, DM-Neg={a_zdm:.4f}) | "
            f"InfoNCE(3s)={np.mean(inf_aucs):.4f}+/-{np.std(inf_aucs, ddof=1):.4f} (R1={np.mean(inf_r1s):.3f})"
        )

    out = dict(
        osf_doi="https://doi.org/10.17605/OSF.IO/C2TSH",
        cohort="C1-c MIMIC-IV-ECG v1.0 (N=10,000 strictly cross-cart >=24h, TEST=2,000)",
        diag_probes=diag_probes,
        H_C3_2_verdict=hc3_2_verdict,
        prespecified_pairs=pair_results,
        all12_cross_model_cca=all12_sum,
        oracle_y_true=dict(auc=float(auc_y), ci95=ci_y, rank1=r1_y),
        H_C3_4b_zeroshot_ptbxl2mimic=hc3_4b,
        B1_actual_risk=b1_risk,
        runtime_s=round(time.time() - t0, 1),
    )
    atomic_json(os.path.join(OUT_DIR, "C3_MIMIC_ECG_RESULTS.json"), out)
    log(f"C3 ON C1-c MIMIC-IV-ECG COMPLETE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
