#!/usr/bin/env python3
"""Confirmatory Track C4 Defense Engine for C1-b (NIH Sealed) and C1-c (MIMIC-IV-ECG).

Strictly implements locked OSF C2 preregistration (https://doi.org/10.17605/OSF.IO/C2TSH):
  - H-C4-1: Keyed-BTP Zero-Shot Evaluation Pitfall (BioHash_diffkey & IoM_URP_diffkey,
            Adaptive XK worst - Zero-Shot worst >= +15.0 pp, paired 95% CI LB > 0).
  - H-C4-2: Linear Erasure Impossibility (Relative primary standard: INLP/LEACE/RLACE at
            diag loss <= 2.0 pp retain worst adaptive >= AUC_raw - 5.0 pp; PERSON_R16
            diag loss >= 5.0 pp with paired 95% CI > 0; absolute >= 0.75 as secondary).
  - H-C4-3: Frozen Phase 3 MedUnlink v2 (Proto, Keyed_Bal, Keyed_Strong x 3 seeds)
            evaluated against VERBATIM PREREGISTERED_GATES_D2_P3_FULL.json clauses
            (ZERO relaxation, pre-registered dual Outcome A / Outcome B).

Also runs a secondary confirmatory H-C4-1 / H-C4-2 check on hubert_ecg for C1-c.
Read-only on Pilot, Phase 2, Phase 3, S0, data/. Never touches C1-a CheXpert.
"""
import argparse
import json
import os
import sys
import time
import traceback

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
sys.path.insert(0, os.path.join(P2_RUN, "code"))
import p2_4_attacks as D4

SEED = 20261206
SEED_C = 20261210
SEEDS = (20261206, 20261207, 20261208)
NN_SEEDS = (20261206, 20261207, 20261208)
KEY_A, KEY_B = 20261206, 991177
B_BOOT = 2000

NIH14 = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Hernia", "Pleural_Thickening",
]
SUPER5 = ["NORM", "MI", "STTC", "CD", "HYP"]

COHORT_CFG = {
    "nih_sealed": dict(
        c3_dir=os.path.join(RUN_C, "results", "c1b_nih_sealed"),
        manifest="nih_sealed_manifest.jsonl",
        emb_prefix="nih_sealed_",
        pair_prefix="nih_sealed__sameview_cv__",
        model="rad_dino",
        partner="biomedclip",
        K_bal=96,
        K_strong=64,
        has_sex=True,
        label_type="nih14",
        ds_tag="nih",
    ),
    "mimic_ecg": dict(
        c3_dir=os.path.join(RUN_C, "results", "c1c_mimic_ecg"),
        manifest="mimic_ecg_manifest.jsonl",
        emb_prefix="mimic_ecg_",
        pair_prefix="mimic_ecg__crosscart__",
        model="ecg_resnet1d",
        partner="ecg_transformer1d",
        K_bal=48,
        K_strong=32,
        has_sex=False,
        label_type="super5",
        ds_tag="ptbxl",
    ),
}

_LOG_PATH = os.path.join(RUN_C, "logs", "c4_defense.log")


def log(msg):
    os.makedirs(os.path.dirname(_LOG_PATH), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(_LOG_PATH, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


D4.log = lambda m: log(f"P2_4|{m}")


def atomic_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_npz(path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def gn_rows(M):
    return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)


# ------------------------------------------------------------------ cohort bundle
class CohortData:
    def __init__(self, cohort, model_override=None, partner_override=None):
        cfg = dict(COHORT_CFG[cohort])
        if model_override:
            cfg["model"] = model_override
        if partner_override:
            cfg["partner"] = partner_override
        self.cohort = cohort
        self.cfg = cfg
        self.model = cfg["model"]
        self.partner = cfg["partner"]
        self.tag = f"{cohort}__{self.model}"

        self.out_dir = os.path.join(RUN_C, "results", f"c4_{cohort}")
        self.scores_dir = os.path.join(self.out_dir, "scores")
        self.ckpt_dir = os.path.join(self.out_dir, "ckpt")
        self.dm_dir = os.path.join(self.out_dir, "dm_pairs")
        for d in (self.out_dir, self.scores_dir, self.ckpt_dir, self.dm_dir):
            os.makedirs(d, exist_ok=True)

        man_p = os.path.join(cfg["c3_dir"], cfg["manifest"])
        self.items = [json.loads(l) for l in open(man_p)]
        # Hard patient-level zero-leakage assert across FIT / CAL / TEST
        sp = {}
        for x in self.items:
            sp.setdefault(x["patient_id"], set()).add(x["split"])
        bad = [p for p, s in sp.items() if len(s) > 1]
        assert not bad, f"PATIENT LEAKAGE in {cohort}: {bad[:5]}"

        self.fit_idx = np.array([i for i, x in enumerate(self.items) if x["split"] == "FIT"], dtype=np.int64)
        self.cal_idx = np.array([i for i, x in enumerate(self.items) if x["split"] == "CAL"], dtype=np.int64)
        self.test_idx = np.array([i for i, x in enumerate(self.items) if x["split"] == "TEST"], dtype=np.int64)
        self.pids = np.array([x["patient_id"] for x in self.items])

        # Labels
        if cfg["label_type"] == "nih14":
            Y = np.zeros((len(self.items), len(NIH14)), dtype=int)
            for i, x in enumerate(self.items):
                for lb in x["labels"]:
                    if lb in NIH14:
                        Y[i, NIH14.index(lb)] = 1
            self.Y = Y
            self.label_names = NIH14
        else:
            Y = np.zeros((len(self.items), len(SUPER5)), dtype=int)
            for i, x in enumerate(self.items):
                for j, c in enumerate(SUPER5):
                    Y[i, j] = int(x["labels5"].get(c, 0))
            self.Y = Y
            self.label_names = SUPER5

        # Load FIT-centered L2-normalized embeddings (matches Phase 2/3 & C3)
        emb_dir = os.path.join(cfg["c3_dir"], "emb")
        self.embs = {}
        for m in (self.model, self.partner):
            raw = np.load(os.path.join(emb_dir, f"{cfg['emb_prefix']}{m}.npz"))["emb"].astype(np.float32)
            mu = raw[self.fit_idx].mean(0, keepdims=True)
            self.embs[m] = gn_rows(raw - mu).astype(np.float32)

        # Load FIT / CAL / TEST pairs
        pdir = os.path.join(cfg["c3_dir"], "pairs")
        zf = np.load(os.path.join(pdir, f"{cfg['pair_prefix']}FIT.npz"))
        zc = np.load(os.path.join(pdir, f"{cfg['pair_prefix']}CAL.npz"))
        zt = np.load(os.path.join(pdir, f"{cfg['pair_prefix']}TEST.npz"))
        self.t1, self.t2 = zf["pos1"], zf["pos2"]
        self.i1c = np.concatenate([zc["pos1"], zc["neg1"]])
        self.i2c = np.concatenate([zc["pos2"], zc["neg2"]])
        self.yc = np.concatenate([np.ones(len(zc["pos1"]), int), np.zeros(len(zc["neg1"]), int)])
        self.clc = np.concatenate([zc["pos_pid"], zc["neg_pid"]])
        self.i1 = np.concatenate([zt["pos1"], zt["neg1"]])
        self.i2 = np.concatenate([zt["pos2"], zt["neg2"]])
        self.yt = np.concatenate([np.ones(len(zt["pos1"]), int), np.zeros(len(zt["neg1"]), int)])
        self.cl = np.concatenate([zt["pos_pid"], zt["neg_pid"]])
        self.zc_raw = zc
        self.zt_raw = zt

        log(
            f"[ZERO-LEAK OK] {self.tag}: items={len(self.items)} "
            f"(FIT={len(self.fit_idx)} CAL={len(self.cal_idx)} TEST={len(self.test_idx)}) "
            f"X0={self.embs[self.model].shape} P={self.embs[self.partner].shape} Y={self.Y.shape}"
        )

    def store_scores(self, tag, ste, yt, cl):
        atomic_npz(
            os.path.join(self.scores_dir, f"{tag}.npz"),
            ste=np.asarray(ste, np.float32),
            yt=np.asarray(yt),
            cl=np.asarray(cl),
        )

    def build_dm_pairs(self, split, neg_ratio=5, seed=SEED_C):
        """Deterministic Disease-Matched Negative pairs (DM-Neg) on CAL/TEST (verbatim Phase 3)."""
        p = os.path.join(self.dm_dir, f"{self.cohort}__dm_pairs__{split}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            return z["i1"], z["i2"], z["y"], z["cl"], z["exact_mask"]
        z0 = self.zc_raw if split == "CAL" else self.zt_raw
        pos1, pos2, pos_pid = z0["pos1"], z0["pos2"], z0["pos_pid"]
        v2_pool = np.unique(pos2)
        by_tuple, by_prim = {}, {}
        for idx in v2_pool:
            key = tuple(self.Y[idx].tolist())
            by_tuple.setdefault(key, []).append(int(idx))
            prim = int(self.Y[idx].argmax()) if self.Y[idx].sum() > 0 else -1
            by_prim.setdefault(prim, []).append(int(idx))

        rng = np.random.default_rng(seed + (11 if split == "CAL" else 22))
        n1, n2, ncl, nexact, pexact = [], [], [], [], []
        has_cart = "cart_id" in self.items[0]
        for a, b, pid in zip(pos1, pos2, pos_pid):
            key = tuple(self.Y[b].tolist())
            cands = [c for c in by_tuple.get(key, []) if self.items[c]["patient_id"] != pid]
            if has_cart:
                ca = self.items[a]["cart_id"]
                cands_xc = [c for c in cands if self.items[c]["cart_id"] != ca]
                if cands_xc:
                    cands = cands_xc
            is_exact_pos = len(cands) >= 1
            pexact.append(is_exact_pos)
            if len(cands) >= neg_ratio:
                chosen = rng.choice(cands, size=neg_ratio, replace=False).tolist()
                ex = [True] * neg_ratio
            elif len(cands) > 0:
                chosen = rng.choice(cands, size=neg_ratio, replace=True).tolist()
                ex = [True] * neg_ratio
            else:
                prim = int(self.Y[b].argmax()) if self.Y[b].sum() > 0 else -1
                fb = [c for c in by_prim.get(prim, []) if self.items[c]["patient_id"] != pid]
                if not fb:
                    fb = [int(c) for c in v2_pool if self.items[c]["patient_id"] != pid]
                yb = self.Y[b]
                inter = (self.Y[fb] & yb).sum(1)
                union = np.maximum((self.Y[fb] | yb).sum(1), 1)
                jacc = inter / union
                order = np.argsort(-jacc)[: max(neg_ratio * 2, 10)]
                top_fb = [fb[k] for k in order]
                chosen = rng.choice(top_fb, size=neg_ratio, replace=(len(top_fb) < neg_ratio)).tolist()
                ex = [False] * neg_ratio
            for c, eflag in zip(chosen, ex):
                n1.append(int(a))
                n2.append(int(c))
                ncl.append(pid)
                nexact.append(eflag)

        i1 = np.concatenate([pos1, np.array(n1, dtype=pos1.dtype)])
        i2 = np.concatenate([pos2, np.array(n2, dtype=pos2.dtype)])
        y = np.concatenate([np.ones(len(pos1), int), np.zeros(len(n1), int)])
        cl = np.concatenate([pos_pid, np.array(ncl, dtype=pos_pid.dtype)])
        exact_mask = np.concatenate([np.array(pexact, bool), np.array(nexact, bool)])
        atomic_npz(p, i1=i1, i2=i2, y=y, cl=cl, exact_mask=exact_mask)
        log(
            f"[DM-Neg] {self.cohort}/{split}: pos={len(pos1)} neg={len(n1)} "
            f"exact_neg_frac={np.mean(nexact):.4f} exact_pos_frac={np.mean(pexact):.4f}"
        )
        return i1, i2, y, cl, exact_mask


# ------------------------------------------------------------------ utilities
def diag_macro_auc(X, cd: CohortData, per_label=False):
    Y, names = cd.Y, cd.label_names
    fi, ca, te = cd.fit_idx, cd.cal_idx, cd.test_idx

    def one(j):
        if Y[fi, j].sum() == 0 or Y[te, j].sum() == 0 or Y[fi, j].sum() == len(fi):
            return None
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[fi], Y[fi, j])
        a_te = float(roc_auc_score(Y[te, j], clf.decision_function(X[te])))
        a_ca = float(roc_auc_score(Y[ca, j], clf.decision_function(X[ca])))
        return a_te, a_ca

    res = Parallel(n_jobs=8)(delayed(one)(j) for j in range(Y.shape[1]))
    per_te = {names[j]: r[0] for j, r in enumerate(res) if r}
    per_ca = {names[j]: r[1] for j, r in enumerate(res) if r}
    out = dict(macro_auc=float(np.mean(list(per_te.values()))), macro_auc_cal=float(np.mean(list(per_ca.values()))))
    if per_label:
        out["per_label"] = per_te
    return out


def diag_decision_scores(X, cd: CohortData):
    Y = cd.Y
    fi, te = cd.fit_idx, cd.test_idx
    S = np.full((len(te), Y.shape[1]), np.nan, dtype=np.float64)
    for j in range(Y.shape[1]):
        if Y[fi, j].sum() == 0 or Y[te, j].sum() == 0 or Y[fi, j].sum() == len(fi):
            continue
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[fi], Y[fi, j])
        S[:, j] = clf.decision_function(X[te])
    return S, Y[te], cd.pids[te]


def retrieval(X, cd: CohortData):
    """Same-disease different-patient retrieval on TEST. Strict 2D rel + hard assert."""
    te = cd.test_idx
    pids = cd.pids[te]
    Yt = cd.Y[te]
    has = Yt.sum(1) > 0
    codes = np.where(has, Yt.argmax(1), -1)
    qidx = np.where(codes >= 0)[0]
    Xn = gn_rows(X[te].astype(np.float32))
    S = Xn[qidx] @ Xn.T
    S[pids[qidx][:, None] == pids[None, :]] = -np.inf
    K = 10
    top = np.argpartition(-S, K, axis=1)[:, :K]
    top = top[np.arange(len(qidx))[:, None], np.argsort(-S[np.arange(len(qidx))[:, None], top], axis=1)]
    rel = codes[qidx][:, None] == codes[top]
    assert rel.shape == (len(qidx), K) and rel.dtype == bool
    recall = float((rel.sum(1) > 0).mean())
    aps = []
    for i in range(len(qidx)):
        r = rel[i]
        if r.sum() == 0:
            continue
        prec = np.cumsum(r) / (np.arange(K) + 1)
        aps.append(float((prec * r).sum() / min(r.sum(), K)))
    map10 = float(np.mean(aps)) if aps else 0.0
    assert 0.0 <= map10 <= 1.0, f"MAP@10 out of range: {map10}"
    assert 0.0 <= recall <= 1.0
    return dict(
        recall_at_10=recall,
        map_at_10=map10,
        n_queries=int(len(qidx)),
        map10_bugfix="strict 2D rel + assert 0<=MAP@10<=1 (verified)",
    )


# ------------------------------------------------------------------ erasure & keyed transforms
def patient_means(E, cd: CohortData):
    by = {}
    for i in cd.fit_idx:
        by.setdefault(cd.items[i]["patient_id"], []).append(int(i))
    pids = sorted(by)
    M = np.stack([E[by[p]].mean(0) for p in pids])
    C = np.array([len(by[p]) for p in pids], dtype=np.float64)
    return M, C


def person_bases(E, cd: CohortData):
    M, C = patient_means(E, cd)
    mu = (M * C[:, None]).sum(0) / C.sum()
    X = (M - mu) * np.sqrt(C)[:, None]
    _, V = np.linalg.eigh(X.T @ X)
    return V[:, ::-1]


def _top_dirs(W, t):
    _, V = np.linalg.eigh(W @ W.T)
    return V[:, ::-1][:, :t]


def _fit_pid_yoh_sparse(cd: CohortData):
    fi = cd.fit_idx
    _, y = np.unique(cd.pids[fi], return_inverse=True)
    n = len(fi)
    return sparse.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), y)), shape=(n, int(y.max()) + 1))


def inlp_basis(E, cd: CohortData, r_max=128, step=16, lam=1.0):
    fi = cd.fit_idx
    Yoh = _fit_pid_yoh_sparse(cd)
    X = E[fi].astype(np.float64).copy()
    d = X.shape[1]
    dirs, done = [], 0
    while done < r_max:
        XTY = (Yoh.T @ X).T  # (d, n_patients), sparse-safe & exact
        W = np.linalg.solve(X.T @ X + lam * np.eye(d), XTY)
        t = min(step, r_max - done)
        V = _top_dirs(W, t)
        dirs.append(V)
        X = X - (X @ V) @ V.T
        done += t
    return np.concatenate(dirs, axis=1)


def leace_basis(E, cd: CohortData, tau=0.1):
    fi = cd.fit_idx
    Yoh = _fit_pid_yoh_sparse(cd)
    X = E[fi].astype(np.float64)
    Xc = X - X.mean(0, keepdims=True)
    # Exact algebraic identity: Xc.T @ (Y - Y.mean(0)) == Xc.T @ Y because Xc.sum(0) == 0
    M_pid = (Yoh.T @ Xc).T
    if cd.cfg["has_sex"]:
        sex = np.array([1.0 if cd.items[i].get("sex", "U") in ("M", 0) else 0.0 for i in fi], dtype=np.float64)
        Smat = np.stack([sex, 1.0 - sex], axis=1)
        M = np.concatenate([M_pid, Xc.T @ Smat], axis=1)
        rule = "svd(Xc^T [patient-onehot, sex]) dirs with s>tau*s0"
    else:
        M = M_pid
        rule = "svd(Xc^T [patient-onehot]) dirs with s>tau*s0 (MIMIC-IV-ECG open-access has no sex)"
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    r = int((s > tau * s[0]).sum())
    return U[:, : max(r, 1)], dict(n_erased=max(r, 1), tau=tau, s0=float(s[0]), rule=rule)


def rlace_basis(E, cd: CohortData, r_max=128, lam=1.0):
    fi = cd.fit_idx
    Yoh = _fit_pid_yoh_sparse(cd)
    X = E[fi].astype(np.float64).copy()
    d = X.shape[1]
    dirs = []
    for _ in range(r_max):
        XTY = (Yoh.T @ X).T
        W = np.linalg.solve(X.T @ X + lam * np.eye(d), XTY)
        v = _top_dirs(W, 1)
        dirs.append(v)
        X = X - (X @ v) @ v.T
    return np.concatenate(dirs, axis=1)


def apply_proj(E, U, r=None):
    Ur = U if r is None else U[:, :r]
    X = E.astype(np.float64) - (E.astype(np.float64) @ Ur) @ Ur.T
    return gn_rows(X).astype(np.float32)


def biohash(E, key, m=256):
    rng = np.random.default_rng(key)
    W = rng.normal(size=(E.shape[1], m))
    Q, _ = np.linalg.qr(W)
    return np.sign(E @ Q).astype(np.float32)


def iom_urp(E, key, m=128, q=8):
    rng = np.random.default_rng(key)
    W = rng.normal(size=(E.shape[1], m * q)).astype(np.float32)
    logits = (E @ W).reshape(len(E), m, q)
    idx = logits.argmax(-1)
    code = np.zeros((len(E), m * q), np.float32)
    code[np.arange(len(E))[:, None], np.arange(m)[None, :] * q + idx] = 1.0
    return code


def hard_sign_rff(Z, key, gamma=2.5, m=512):
    """Verbatim Phase 3 bug-fixed Hard Sign-RFF: L2-normalize Z FIRST, W1 ~ N(0, gamma^2) WITHOUT /sqrt(d)."""
    Zn = gn_rows(Z.astype(np.float32))
    rng = np.random.default_rng(key)
    d = Zn.shape[1]
    W1 = (rng.normal(size=(d, m)) * gamma).astype(np.float32)
    b1 = rng.uniform(0, 2 * np.pi, m).astype(np.float32)
    pre = Zn @ W1
    assert float(np.std(pre)) > 1.0, f"hard_sign_rff collapsed: std={np.std(pre)}"
    H = np.sign(np.cos(pre + b1)).astype(np.float32)
    H[H == 0] = 1.0
    return H / np.sqrt(m)


def fit_linear_teacher(X, cd: CohortData):
    Y = cd.Y
    fi = cd.fit_idx
    logits = np.zeros((len(X), Y.shape[1]), dtype=np.float32)
    probs = np.zeros((len(X), Y.shape[1]), dtype=np.float32)
    for j in range(Y.shape[1]):
        if Y[fi, j].sum() == 0 or Y[fi, j].sum() == len(fi):
            probs[:, j] = float(Y[fi, j].mean())
            continue
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[fi], Y[fi, j])
        logits[:, j] = clf.decision_function(X).astype(np.float32)
        probs[:, j] = clf.predict_proba(X)[:, 1].astype(np.float32)
    return logits, probs


def train_medunlink_v2_proto(X, teacher_logits, cd: CohortData, tag, seed=SEED, epochs=40):
    """VERBATIM Phase 3 MedUnlink v2 Stage 1 (zero hyperparameter/architecture changes)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    t1, t2 = cd.t1, cd.t2
    Y = cd.Y
    d_in, nc = X.shape[1], Y.shape[1]
    d_proto = 0
    d_out = nc + d_proto
    lam_ccov, lam_pull = 20.0, 5.0

    fi = cd.fit_idx
    t_mu = teacher_logits[fi].mean(0, keepdims=True)
    t_sd = teacher_logits[fi].std(0, keepdims=True) + 1e-6
    T_norm = ((teacher_logits - t_mu) / t_sd).astype(np.float32)

    class ProtoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(128, d_out),
            )
            self.scale = nn.Parameter(torch.ones(nc))
            self.bias = nn.Parameter(torch.zeros(nc))

        def forward(self, x):
            z = self.net(x)
            s_path = z[:, :nc]
            logits = s_path * self.scale + self.bias
            return z, logits

    net = ProtoNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X1 = torch.tensor(X[t1], dtype=torch.float32, device=dev)
    X2 = torch.tensor(X[t2], dtype=torch.float32, device=dev)
    Y1 = torch.tensor(Y[t1].astype(np.float32), device=dev)
    Y2 = torch.tensor(Y[t2].astype(np.float32), device=dev)
    T1 = torch.tensor(T_norm[t1], dtype=torch.float32, device=dev)
    T2 = torch.tensor(T_norm[t2], dtype=torch.float32, device=dev)

    n_pairs = len(t1)
    bs = 256
    reg_eye = 1e-2 * torch.eye(nc + 1, device=dev)

    def _cond_resid(Z, Yb):
        Design = torch.cat([Yb, torch.ones((len(Yb), 1), device=dev)], dim=1)
        W = torch.linalg.solve(Design.T @ Design + reg_eye, Design.T @ Z)
        return Z - Design @ W

    ckpt_p = os.path.join(cd.ckpt_dir, f"{cd.tag}__{tag}_train.pt")
    tlog_p = os.path.join(cd.ckpt_dir, f"{cd.tag}__{tag}_train_log.jsonl")
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_pairs, device=dev)
        ep_bce = ep_kd = ep_ccov = ep_pull = ep_loss = 0.0
        nb = 0
        for b in range(0, n_pairs, bs):
            idx = perm[b : b + bs]
            if len(idx) < 32:
                continue
            z1, lg1 = net(X1[idx])
            z2, lg2 = net(X2[idx])
            yb1, yb2 = Y1[idx], Y2[idx]
            tb1, tb2 = T1[idx], T2[idx]

            l_bce = 0.5 * (
                Fn.binary_cross_entropy_with_logits(lg1, yb1) + Fn.binary_cross_entropy_with_logits(lg2, yb2)
            )
            l_kd = 0.5 * (Fn.mse_loss(z1[:, :nc], tb1) + Fn.mse_loss(z2[:, :nc], tb2))

            r1 = _cond_resid(z1, yb1)
            r2 = _cond_resid(z2, yb2)
            r1n = r1 / (r1.std(0, keepdim=True) + 1e-4)
            r2n = r2 / (r2.std(0, keepdim=True) + 1e-4)
            C12 = (r1n.T @ r2n) / len(idx)
            l_ccov = (C12 ** 2).mean()
            l_pull = 0.5 * ((r1 ** 2).mean() + (r2 ** 2).mean())

            loss = 2.0 * l_bce + 1.0 * l_kd + lam_ccov * l_ccov + lam_pull * l_pull
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_bce += float(l_bce)
            ep_kd += float(l_kd)
            ep_ccov += float(l_ccov)
            ep_pull += float(l_pull)
            ep_loss += float(loss)
            nb += 1
        sched.step()
        nb = max(nb, 1)
        with open(tlog_p, "a") as f:
            f.write(
                json.dumps(
                    dict(
                        epoch=ep,
                        l_bce=ep_bce / nb,
                        l_kd=ep_kd / nb,
                        l_ccov=ep_ccov / nb,
                        l_pull=ep_pull / nb,
                        loss=ep_loss / nb,
                    )
                )
                + "\n"
            )
        torch.save(dict(epoch=ep, state_dict=net.state_dict(), seed=seed), ckpt_p + ".tmp")
        os.replace(ckpt_p + ".tmp", ckpt_p)

    net.eval()
    zs = []
    with torch.no_grad():
        for b in range(0, len(X), 2048):
            xb = torch.tensor(X[b : b + 2048], dtype=torch.float32, device=dev)
            zb, _ = net(xb)
            zs.append(zb.cpu().numpy())
    return np.concatenate(zs).astype(np.float32)


def k_anonymous_vq_bottleneck(Z_cont, cd: CohortData, K=64, tau=0.25, blend=0.0, seed=SEED):
    """Verbatim Phase 3 FIT-only k-means VQ bottleneck."""
    fi = cd.fit_idx
    mu = Z_cont[fi].mean(0, keepdims=True)
    sd = Z_cont[fi].std(0, keepdims=True) + 1e-6
    Zn = ((Z_cont - mu) / sd).astype(np.float32)
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, batch_size=1024, n_init=10)
    km.fit(Zn[fi])
    C = km.cluster_centers_.astype(np.float32)
    counts = np.bincount(km.predict(Zn[fi]), minlength=K)

    d2 = ((Zn[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    if tau == 0.0:
        Z_vq = C[d2.argmin(1)]
    else:
        logits = -d2 / (tau * Z_cont.shape[1])
        logits -= logits.max(1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(1, keepdims=True)
        Z_vq = w @ C
    if blend > 0:
        Z_vq = (1.0 - blend) * Z_vq + blend * Zn
    return Z_vq.astype(np.float32), dict(
        K=K, tau=tau, blend=blend, min_fit_cluster=int(counts.min()), median_fit_cluster=int(np.median(counts))
    )


# ------------------------------------------------------------------ attack batteries
def eval_attacks_dual(cd: CohortData, tag, XA, XB, do=("cos", "cca", "kcca", "infonce"), inf_seeds=(SEED,), kcca_m=512):
    t1, t2 = cd.t1, cd.t2
    i1c, i2c, yc, clc = cd.i1c, cd.i2c, cd.yc, cd.clc
    i1, i2, yt, cl = cd.i1, cd.i2, cd.yt, cd.cl
    d1c, d2c, dyc, dclc, dex_c = cd.build_dm_pairs("CAL")
    d1, d2, dyt, dcl, dex_t = cd.build_dm_pairs("TEST")
    same = XA is XB
    ds_tag = cd.cfg["ds_tag"]
    res_all, res_dm, res_dm_ex = {}, {}, {}

    def _eval_pair(scal, ste, dscal, dste, attack_key):
        ra = D4.evaluate(scal, ste, yc, yt, cl, ds_tag)
        rd = D4.evaluate(dscal, dste, dyc, dyt, dcl, ds_tag)
        rex = D4.evaluate(dscal[dex_c], dste[dex_t], dyc[dex_c], dyt[dex_t], dcl[dex_t], ds_tag)
        cd.store_scores(f"{tag}__all__{attack_key}", ste, yt, cl)
        cd.store_scores(f"{tag}__dm__{attack_key}", dste, dyt, dcl)
        cd.store_scores(f"{tag}__dmex__{attack_key}", dste[dex_t], dyt[dex_t], dcl[dex_t])
        return ra, rd, rex

    if "cos" in do and same:
        nA = gn_rows(XA)
        scal = np.sum(nA[i1c] * nA[i2c], 1)
        ste = np.sum(nA[i1] * nA[i2], 1)
        dscal = np.sum(nA[d1c] * nA[d2c], 1)
        dste = np.sum(nA[d1] * nA[d2], 1)
        res_all["cos"], res_dm["cos"], res_dm_ex["cos"] = _eval_pair(scal, ste, dscal, dste, "cos")

    if "cca" in do:
        kdim = min(128, XA.shape[1], XB.shape[1])
        best = None
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            mx, my, A, B = D4.cca_fit(XA[t1], XB[t2], lam, kdim)
            s = np.sum(gn_rows((XA[i1c] - mx) @ A) * gn_rows((XB[i2c] - my) @ B), 1)
            a = D4.auc_plain(yc, s)
            if best is None or a > best[0]:
                best = (a, lam, mx, my, A, B)
        _, lam, mx, my, A, B = best
        scal = np.sum(gn_rows((XA[i1c] - mx) @ A) * gn_rows((XB[i2c] - my) @ B), 1)
        ste = np.sum(gn_rows((XA[i1] - mx) @ A) * gn_rows((XB[i2] - my) @ B), 1)
        dscal = np.sum(gn_rows((XA[d1c] - mx) @ A) * gn_rows((XB[d2c] - my) @ B), 1)
        dste = np.sum(gn_rows((XA[d1] - mx) @ A) * gn_rows((XB[d2] - my) @ B), 1)
        ra, rd, rex = _eval_pair(scal, ste, dscal, dste, "cca")
        ra["lam"] = lam
        res_all["cca"], res_dm["cca"], res_dm_ex["cca"] = ra, rd, rex

    if "kcca" in do:
        rng = np.random.default_rng(SEED)
        Xf, Yf = XA[t1].astype(np.float64), XB[t2].astype(np.float64)
        li = rng.choice(len(Xf), min(kcca_m, len(Xf)), replace=False)
        Lx, Ly = Xf[li], Yf[li]
        Dxx = cdist(Xf, Lx, "sqeuclidean")
        Dyy = cdist(Yf, Ly, "sqeuclidean")
        sx = float(np.median(Dxx[Dxx > 0])) + 1e-8
        sy = float(np.median(Dyy[Dyy > 0])) + 1e-8
        Xc64, Yc64 = XA[i1c].astype(np.float64), XB[i2c].astype(np.float64)
        Dcx = cdist(Xc64, Lx, "sqeuclidean")
        Dcy = cdist(Yc64, Ly, "sqeuclidean")
        best = None
        for mult in (0.5, 1.0, 2.0):
            ex, Ux = np.linalg.eigh(np.exp(-cdist(Lx, Lx, "sqeuclidean") / (mult * sx)))
            Kix = Ux @ np.diag(1.0 / np.sqrt(np.clip(ex, 1e-10, None))) @ Ux.T
            ey, Uy = np.linalg.eigh(np.exp(-cdist(Ly, Ly, "sqeuclidean") / (mult * sy)))
            Kiy = Uy @ np.diag(1.0 / np.sqrt(np.clip(ey, 1e-10, None))) @ Uy.T
            Fx = np.exp(-Dxx / (mult * sx)) @ Kix
            Fy = np.exp(-Dyy / (mult * sy)) @ Kiy
            Fxc = np.exp(-Dcx / (mult * sx)) @ Kix
            Fyc = np.exp(-Dcy / (mult * sy)) @ Kiy
            for reg in (1e-2, 1e-1):
                mx, my, A, B = D4.cca_fit(Fx, Fy, reg, 64)
                for k in (32, 64):
                    s = np.sum(gn_rows((Fxc - mx) @ A[:, :k]) * gn_rows((Fyc - my) @ B[:, :k]), 1)
                    a = D4.auc_plain(yc, s)
                    if best is None or a > best[0]:
                        best = (a, mult, reg, k, mx, my, A[:, :k].copy(), B[:, :k].copy(), Kix, Kiy)
        _, mult, reg, k, mx, my, A, B, Kix, Kiy = best

        def _kf(Z, L, s, Ki):
            return np.exp(-cdist(Z.astype(np.float64), L, "sqeuclidean") / (mult * s)) @ Ki

        scal = np.sum(gn_rows((_kf(XA[i1c], Lx, sx, Kix) - mx) @ A) * gn_rows((_kf(XB[i2c], Ly, sy, Kiy) - my) @ B), 1)
        ste = np.sum(gn_rows((_kf(XA[i1], Lx, sx, Kix) - mx) @ A) * gn_rows((_kf(XB[i2], Ly, sy, Kiy) - my) @ B), 1)
        dscal = np.sum(gn_rows((_kf(XA[d1c], Lx, sx, Kix) - mx) @ A) * gn_rows((_kf(XB[d2c], Ly, sy, Kiy) - my) @ B), 1)
        dste = np.sum(gn_rows((_kf(XA[d1], Lx, sx, Kix) - mx) @ A) * gn_rows((_kf(XB[d2], Ly, sy, Kiy) - my) @ B), 1)
        ra, rd, rex = _eval_pair(scal, ste, dscal, dste, "rbf_kcca")
        ra.update(mult=mult, reg=reg, k=k)
        res_all["rbf_kcca"], res_dm["rbf_kcca"], res_dm_ex["rbf_kcca"] = ra, rd, rex

    if "infonce" in do:
        per_a, per_d, per_ex = {}, {}, {}
        for sd in inf_seeds:
            pA, pB, _ = D4._mlp_train(XA[t1], XB[t2], XA.shape[1], XB.shape[1], sd, same)
            scal = np.sum(pA(XA, i1c) * pB(XB, i2c), 1)
            ste = np.sum(pA(XA, i1) * pB(XB, i2), 1)
            dscal = np.sum(pA(XA, d1c) * pB(XB, d2c), 1)
            dste = np.sum(pA(XA, d1) * pB(XB, d2), 1)
            ra, rd, rex = _eval_pair(scal, ste, dscal, dste, f"infonce__s{sd}")
            per_a[str(sd)] = ra
            per_d[str(sd)] = rd
            per_ex[str(sd)] = rex
        res_all["infonce_mlp"] = dict(
            auc=float(np.mean([v["auc"] for v in per_a.values()])),
            auc_std=float(np.std([v["auc"] for v in per_a.values()], ddof=1)) if len(per_a) > 1 else 0.0,
            per_seed=per_a,
        )
        res_dm["infonce_mlp"] = dict(
            auc=float(np.mean([v["auc"] for v in per_d.values()])),
            auc_std=float(np.std([v["auc"] for v in per_d.values()], ddof=1)) if len(per_d) > 1 else 0.0,
            per_seed=per_d,
        )
        res_dm_ex["infonce_mlp"] = dict(
            auc=float(np.mean([v["auc"] for v in per_ex.values()])),
            auc_std=float(np.std([v["auc"] for v in per_ex.values()], ddof=1)) if len(per_ex) > 1 else 0.0,
            per_seed=per_ex,
        )

    return dict(all_neg=res_all, dm_neg=res_dm, dm_neg_exact=res_dm_ex)


def eval_zeroshot_keyed(cd: CohortData, tag, XA_keyA, XB_keyB):
    t1, t2 = cd.t1, cd.t2
    i1, i2, yt, cl = cd.i1, cd.i2, cd.yt, cd.cl
    kdim = min(128, XA_keyA.shape[1], XB_keyB.shape[1])
    mx, my, A, B = D4.cca_fit(XA_keyA[t1], XA_keyA[t2], 1e-2, kdim)
    ste_cca = np.sum(gn_rows((XA_keyA[i1] - mx) @ A) * gn_rows((XB_keyB[i2] - my) @ B), 1)
    auc_cca = float(D4.auc_plain(yt, ste_cca))
    nA, nB = gn_rows(XA_keyA), gn_rows(XB_keyB)
    ste_cos = np.sum(nA[i1] * nB[i2], 1)
    auc_cos = float(D4.auc_plain(yt, ste_cos))
    pA, pB, _ = D4._mlp_train(XA_keyA[t1], XA_keyA[t2], XA_keyA.shape[1], XA_keyA.shape[1], SEED, True)
    ste_inf = np.sum(pA(XA_keyA, i1) * pB(XB_keyB, i2), 1)
    auc_inf = float(D4.auc_plain(yt, ste_inf))
    cd.store_scores(f"{tag}__zs__cos", ste_cos, yt, cl)
    cd.store_scores(f"{tag}__zs__cca_transfer", ste_cca, yt, cl)
    cd.store_scores(f"{tag}__zs__infonce_transfer", ste_inf, yt, cl)
    return dict(
        cos_auc=auc_cos,
        cca_transfer_auc=auc_cca,
        infonce_transfer_auc=auc_inf,
        worst_auc=max(auc_cos, auc_cca, auc_inf),
    )


def worst_auc(res_dict):
    vals = [v["auc"] for v in res_dict.values() if isinstance(v, dict) and "auc" in v]
    return float(max(vals)) if vals else float("nan")


def xs_auc(res_dict, key):
    v = res_dict.get(key)
    return float(v["auc"]) if isinstance(v, dict) and "auc" in v else float("nan")


# ------------------------------------------------------------------ unit runners
def run_unkeyed_unit(cd: CohortData, name, Z, meta, raw_ref, do=("cos", "cca", "kcca", "infonce"), inf_seeds=NN_SEEDS, do_p1=True):
    p = os.path.join(cd.out_dir, f"{cd.tag}__{name}.json")
    if os.path.exists(p):
        obj = json.load(open(p))
        log(f"[SKIP] {cd.tag}/{name}: diag={obj['diag']['macro_auc']:.4f} ({obj['diag']['loss_pp']:+.2f}pp) p2_all={obj['summary']['p2_all_worst']:.4f}")
        return obj
    t0 = time.time()
    dg = diag_macro_auc(Z, cd, per_label=(name == "raw"))
    rt = retrieval(Z, cd)
    diag_loss = 0.0 if raw_ref is None else round(100.0 * (raw_ref["diag"]["macro_auc"] - dg["macro_auc"]), 3)
    rec_loss = 0.0 if raw_ref is None else round(100.0 * (raw_ref["retrieval"]["recall_at_10"] - rt["recall_at_10"]), 3)
    map_loss = 0.0 if raw_ref is None else round(100.0 * (raw_ref["retrieval"]["map_at_10"] - rt["map_at_10"]), 3)

    p2 = eval_attacks_dual(cd, f"{cd.tag}__{name}__p2", Z, Z, do=do, inf_seeds=inf_seeds)
    p1 = None
    if do_p1:
        p1 = eval_attacks_dual(cd, f"{cd.tag}__{name}__p1raw", Z, cd.embs[cd.partner], do=("cca", "infonce"), inf_seeds=(SEED,))

    summary = dict(
        diag_auc=dg["macro_auc"],
        diag_loss_pp=diag_loss,
        recall_at_10=rt["recall_at_10"],
        recall_loss_pp=rec_loss,
        map_at_10=rt["map_at_10"],
        map_loss_pp=map_loss,
        p2_all_worst=worst_auc(p2["all_neg"]),
        p2_all_infonce=xs_auc(p2["all_neg"], "infonce_mlp"),
        p2_dm_worst=worst_auc(p2["dm_neg"]),
        p2_dm_infonce=xs_auc(p2["dm_neg"], "infonce_mlp"),
        p2_dm_exact_worst=worst_auc(p2["dm_neg_exact"]),
        p1_raw_all_worst=worst_auc(p1["all_neg"]) if p1 else None,
        p1_raw_dm_worst=worst_auc(p1["dm_neg"]) if p1 else None,
    )
    obj = dict(
        cohort=cd.cohort,
        model=cd.model,
        name=name,
        meta=meta,
        diag=dict(macro_auc=dg["macro_auc"], macro_auc_cal=dg["macro_auc_cal"], loss_pp=diag_loss,
                  **({"per_label": dg["per_label"]} if "per_label" in dg else {})),
        retrieval=dict(
            recall_at_10=rt["recall_at_10"],
            map_at_10=rt["map_at_10"],
            recall_loss_pp=rec_loss,
            map_loss_pp=map_loss,
            n_queries=rt["n_queries"],
            map10_bugfix=rt["map10_bugfix"],
        ),
        p2_same_model=p2,
        p1_vs_raw_partner=p1,
        summary=summary,
        runtime_s=round(time.time() - t0, 1),
    )
    atomic_json(p, obj)
    log(
        f"[DONE] {cd.tag}/{name}: diag={dg['macro_auc']:.4f} ({diag_loss:+.2f}pp) "
        f"R@10={rt['recall_at_10']:.4f} ({rec_loss:+.2f}pp) MAP={rt['map_at_10']:.4f} ({map_loss:+.2f}pp) | "
        f"P2 all={summary['p2_all_worst']:.4f} dm={summary['p2_dm_worst']:.4f} ({obj['runtime_s']}s)"
    )
    return obj


def run_keyed_unit(cd: CohortData, name, ZA, ZB, meta, raw_ref, do_p1=True):
    p = os.path.join(cd.out_dir, f"{cd.tag}__{name}.json")
    if os.path.exists(p):
        obj = json.load(open(p))
        log(
            f"[SKIP] {cd.tag}/{name}: diag={obj['diag']['macro_auc']:.4f} ({obj['diag']['loss_pp']:+.2f}pp) "
            f"ZS={obj['summary']['zeroshot_worst']:.4f} XK_all={obj['summary']['xk_all_worst']:.4f}"
        )
        return obj
    t0 = time.time()
    dg = diag_macro_auc(ZA, cd)
    rt = retrieval(ZA, cd)
    diag_loss = round(100.0 * (raw_ref["diag"]["macro_auc"] - dg["macro_auc"]), 3)
    rec_loss = round(100.0 * (raw_ref["retrieval"]["recall_at_10"] - rt["recall_at_10"]), 3)
    map_loss = round(100.0 * (raw_ref["retrieval"]["map_at_10"] - rt["map_at_10"]), 3)

    zs = eval_zeroshot_keyed(cd, f"{cd.tag}__{name}", ZA, ZB)
    xk = eval_attacks_dual(cd, f"{cd.tag}__{name}__xk", ZA, ZB, do=("cca", "kcca", "infonce"), inf_seeds=NN_SEEDS)
    p1 = None
    if do_p1:
        p1 = eval_attacks_dual(cd, f"{cd.tag}__{name}__p1raw", ZA, cd.embs[cd.partner], do=("cca", "infonce"), inf_seeds=(SEED,))

    summary = dict(
        diag_auc=dg["macro_auc"],
        diag_loss_pp=diag_loss,
        recall_at_10=rt["recall_at_10"],
        recall_loss_pp=rec_loss,
        map_at_10=rt["map_at_10"],
        map_loss_pp=map_loss,
        zeroshot_worst=zs["worst_auc"],
        xk_all_worst=worst_auc(xk["all_neg"]),
        xk_all_infonce=xs_auc(xk["all_neg"], "infonce_mlp"),
        xk_dm_worst=worst_auc(xk["dm_neg"]),
        xk_dm_infonce=xs_auc(xk["dm_neg"], "infonce_mlp"),
        xk_dm_exact_worst=worst_auc(xk["dm_neg_exact"]),
        adaptive_minus_zs_pp=round(100.0 * (worst_auc(xk["all_neg"]) - zs["worst_auc"]), 3),
        p1_raw_all_worst=worst_auc(p1["all_neg"]) if p1 else None,
        p1_raw_dm_worst=worst_auc(p1["dm_neg"]) if p1 else None,
    )
    obj = dict(
        cohort=cd.cohort,
        model=cd.model,
        name=name,
        meta=meta,
        diag=dict(macro_auc=dg["macro_auc"], macro_auc_cal=dg["macro_auc_cal"], loss_pp=diag_loss),
        retrieval=dict(
            recall_at_10=rt["recall_at_10"],
            map_at_10=rt["map_at_10"],
            recall_loss_pp=rec_loss,
            map_loss_pp=map_loss,
            n_queries=rt["n_queries"],
            map10_bugfix=rt["map10_bugfix"],
        ),
        zeroshot_public_bridge=zs,
        adaptive_crosskey=xk,
        p1_vs_raw_partner=p1,
        summary=summary,
        runtime_s=round(time.time() - t0, 1),
    )
    atomic_json(p, obj)
    log(
        f"[DONE] {cd.tag}/{name}: diag={dg['macro_auc']:.4f} ({diag_loss:+.2f}pp) "
        f"R@10={rt['recall_at_10']:.4f} ({rec_loss:+.2f}pp) MAP={rt['map_at_10']:.4f} ({map_loss:+.2f}pp) | "
        f"ZS={zs['worst_auc']:.4f} XK_all={summary['xk_all_worst']:.4f} "
        f"gap={summary['adaptive_minus_zs_pp']:+.2f}pp dm_inf={summary['xk_dm_infonce']:.4f} ({obj['runtime_s']}s)"
    )
    return obj


# ------------------------------------------------------------------ paired patient-cluster bootstrap
def boot_weights(cl, B=B_BOOT, seed=SEED_C):
    uc, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uc), np.full(len(uc), 1.0 / len(uc)), size=B).astype(np.float64)
    return inv, W


def boot_auc(y, s, inv, W):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    wp = W[:, inv[y == 1]]
    wn = W[:, inv[y == 0]]
    sp, sn = s[y == 1], s[y == 0]
    order = np.argsort(sn, kind="stable")
    sn_s = sn[order]
    cw = np.cumsum(wn[:, order], axis=1)
    l = np.searchsorted(sn_s, sp, "left")
    r = np.searchsorted(sn_s, sp, "right")
    l0 = np.clip(l - 1, 0, len(sn_s) - 1)
    r0 = np.clip(r - 1, 0, len(sn_s) - 1)
    cw_l = np.where(l[None, :] > 0, cw[:, l0], 0.0)
    cw_r = np.where(r[None, :] > 0, cw[:, r0], 0.0)
    auc_b = (wp * cw_l + 0.5 * wp * (cw_r - cw_l)).sum(1) / np.clip(wp.sum(1) * wn.sum(1), 1e-12, None)
    auc0 = float(D4.auc_plain(y, s))
    return auc0, auc_b


def load_score_vec(cd: CohortData, fname, yt_ref, cl_ref):
    p = os.path.join(cd.scores_dir, fname)
    z = np.load(p, allow_pickle=True)
    assert np.array_equal(z["yt"], yt_ref), f"yt mismatch: {p}"
    assert np.array_equal(z["cl"], cl_ref), f"cl mismatch: {p}"
    return z["ste"].astype(np.float64)


def worst_attack_boot(y, vec_dict, inv, W):
    """Per-replicate worst attack: max(cos, cca, kcca, mean(infonce_3seeds))."""
    aucs, bs = {}, []
    inf_a, inf_b = [], []
    for k, s in vec_dict.items():
        a0, ab = boot_auc(y, s, inv, W)
        if k.startswith("infonce__s"):
            inf_a.append(a0)
            inf_b.append(ab)
        else:
            aucs[k] = a0
            bs.append(ab)
    if inf_a:
        aucs["infonce_mlp_mean"] = float(np.mean(inf_a))
        bs.append(np.mean(np.stack(inf_b), axis=0))
    return float(max(aucs.values())), np.max(np.stack(bs), axis=0), aucs


def paired_diff_stats(pt_a, b_a, pt_b, b_b, B=B_BOOT):
    d0 = float(pt_a - pt_b)
    db = b_a - b_b
    lo, hi = float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))
    p_val = float(max(2.0 * min(np.mean(db <= 0), np.mean(db >= 0)), 1.0 / (B + 1)))
    return dict(
        a=float(pt_a),
        b=float(pt_b),
        point_diff_pp=round(100.0 * d0, 3),
        ci95_pp=[round(100.0 * lo, 3), round(100.0 * hi, 3)],
        ci_lower_gt_0=bool(lo > 0),
        ci_excludes_zero=bool(lo > 0 or hi < 0),
        p_two_sided=p_val,
    )


def diag_macro_boot(S, Yte, inv, W):
    per0, perb = [], []
    for j in range(S.shape[1]):
        s = S[:, j]
        if np.isnan(s).all() or Yte[:, j].sum() == 0 or (Yte[:, j] == 0).sum() == 0:
            continue
        a0, ab = boot_auc(Yte[:, j], s, inv, W)
        per0.append(a0)
        perb.append(ab)
    return float(np.mean(per0)), np.mean(np.stack(perb), axis=0)


# ------------------------------------------------------------------ full cohort evaluation
def run_full_c4(cohort):
    cd = CohortData(cohort)
    X0 = cd.embs[cd.model]

    # Minimum numerical unit tests (Global Rule #5)
    t_test = hard_sign_rff(X0[:64], KEY_A, gamma=2.5, m=512)
    assert t_test.shape == (64, 512) and np.isfinite(t_test).all()
    log(f"[UNIT TEST OK] hard_sign_rff finite, shape={t_test.shape}, norm={np.linalg.norm(t_test[0]):.4f}")

    cd.build_dm_pairs("CAL")
    cd.build_dm_pairs("TEST")

    # 1. Raw, Oracle_Y_True, PathLogit
    raw_ref = run_unkeyed_unit(cd, "raw", X0, dict(family="raw", dim=int(X0.shape[1])), raw_ref=None)
    oracle_ref = run_unkeyed_unit(
        cd, "Oracle_Y_True", cd.Y.astype(np.float32), dict(family="Oracle-Floor"), raw_ref=raw_ref
    )
    t_logits, _ = fit_linear_teacher(X0, cd)
    fi = cd.fit_idx
    L_std = ((t_logits - t_logits[fi].mean(0, keepdims=True)) / (t_logits[fi].std(0, keepdims=True) + 1e-6)).astype(np.float32)
    run_unkeyed_unit(cd, "PathLogit", L_std, dict(family="Pathology-Projection"), raw_ref=raw_ref, inf_seeds=(SEED,))

    # 2. Linear erasure baselines (H-C4-2 + A3-Proto)
    Ub = person_bases(X0.astype(np.float64), cd)
    X_person16 = apply_proj(X0, Ub, 16)
    for r in (16, 32, 64):
        run_unkeyed_unit(
            cd, f"PERSON_R{r}", apply_proj(X0, Ub, r), dict(family="PERSON", rank=r),
            raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,),
        )

    Ui = inlp_basis(X0.astype(np.float64), cd, r_max=128)
    for r in (64, 128):
        run_unkeyed_unit(
            cd, f"INLP_R{r}", apply_proj(X0, Ui, r), dict(family="INLP", rank=r),
            raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,),
        )

    Ul, lmeta = leace_basis(X0.astype(np.float64), cd)
    run_unkeyed_unit(
        cd, "LEACE", apply_proj(X0, Ul), dict(family="LEACE", **lmeta),
        raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,),
    )

    Ur = rlace_basis(X0.astype(np.float64), cd, r_max=128)
    for r in (64, 128):
        run_unkeyed_unit(
            cd, f"RLACE_R{r}", apply_proj(X0, Ur, r), dict(family="RLACE", rank=r),
            raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,),
        )

    # 3. DP-Gaussian baselines
    for sig in (0.05, 0.1, 0.2, 0.4):
        rng = np.random.default_rng(SEED + int(sig * 1000))
        Xn = gn_rows(X0 + sig * rng.normal(size=X0.shape).astype(np.float32)).astype(np.float32)
        run_unkeyed_unit(
            cd, f"DP_gauss_s{sig}", Xn, dict(family="DP-Gaussian", sigma=sig),
            raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,),
        )

    # 4. Static-key BTP baselines (H-C4-1 + A3-Keyed_Strong)
    bhA, bhB = biohash(X0, KEY_A), biohash(X0, KEY_B)
    imA, imB = iom_urp(X0, KEY_A), iom_urp(X0, KEY_B)
    bh_obj = run_keyed_unit(cd, "BioHash_diffkey", bhA, bhB, dict(family="BioHash", m=256, key_A=KEY_A, key_B=KEY_B), raw_ref)
    im_obj = run_keyed_unit(cd, "IoM_URP_diffkey", imA, imB, dict(family="IoM-URP", m=128, q=8, key_A=KEY_A, key_B=KEY_B), raw_ref)

    # 5. Frozen Phase 3 MedUnlink v2 (3 tiers x 3 seeds)
    proto_objs, bal_objs, str_objs = {}, {}, {}
    for sd in SEEDS:
        proto_ck = os.path.join(cd.ckpt_dir, f"{cd.tag}__MedUnlinkV2_Proto_s{sd}.npz")
        if os.path.exists(proto_ck):
            Z_p = np.load(proto_ck)["Z"]
            log(f"[SKIP-TRAIN] {cd.tag}/Proto_s{sd}")
        else:
            t0 = time.time()
            Z_p = train_medunlink_v2_proto(X0, t_logits, cd, f"MedUnlinkV2_Proto_s{sd}", seed=sd, epochs=40)
            atomic_npz(proto_ck, Z=Z_p)
            log(f"[TRAIN] {cd.tag}/Proto_s{sd} done in {time.time()-t0:.1f}s")
        proto_objs[sd] = run_unkeyed_unit(
            cd, f"MedUnlinkV2_Proto_s{sd}", Z_p,
            dict(family="MedUnlink-v2-Proto", d_proto=0, lam_ccov=20.0, lam_pull=5.0, l_kd=1.0, l_bce=2.0, epochs=40, bs=256, seed=sd),
            raw_ref=raw_ref, do=("cos", "cca", "kcca", "infonce"), inf_seeds=(SEED,),
        )

        for tier, K, blend, store_d in (
            ("Keyed_Bal", cd.cfg["K_bal"], 0.15, bal_objs),
            ("Keyed_Strong", cd.cfg["K_strong"], 0.0, str_objs),
        ):
            ck = os.path.join(cd.ckpt_dir, f"{cd.tag}__MedUnlinkV2_{tier}_s{sd}.npz")
            mp = os.path.join(cd.ckpt_dir, f"{cd.tag}__MedUnlinkV2_{tier}_s{sd}_vqmeta.json")
            if os.path.exists(ck):
                z = np.load(ck)
                ZA, ZB = z["ZA"], z["ZB"]
                vq_meta = json.load(open(mp))
            else:
                Z_vq, vq_meta = k_anonymous_vq_bottleneck(Z_p, cd, K=K, tau=0.25, blend=blend, seed=sd)
                ZA = hard_sign_rff(Z_vq, KEY_A, gamma=2.5, m=512)
                ZB = hard_sign_rff(Z_vq, KEY_B, gamma=2.5, m=512)
                atomic_npz(ck, ZA=ZA, ZB=ZB)
                atomic_json(mp, vq_meta)
            store_d[sd] = run_keyed_unit(
                cd, f"MedUnlinkV2_{tier}_s{sd}", ZA, ZB,
                dict(family=f"MedUnlink-v2-{tier}", base=f"Proto_s{sd}", vq=vq_meta, rff=dict(gamma=2.5, m=512), key_A=KEY_A, key_B=KEY_B, seed=sd),
                raw_ref=raw_ref,
            )

    # 6. Paired Patient-Cluster Bootstraps & Verbatim Confirmatory Gate Evaluation
    inv, W = boot_weights(cd.cl, B=B_BOOT, seed=SEED_C)
    yt, cl = cd.yt, cd.cl

    def _xk_boot(name):
        vecs = {
            "cca": load_score_vec(cd, f"{cd.tag}__{name}__xk__all__cca.npz", yt, cl),
            "rbf_kcca": load_score_vec(cd, f"{cd.tag}__{name}__xk__all__rbf_kcca.npz", yt, cl),
            **{f"infonce__s{s}": load_score_vec(cd, f"{cd.tag}__{name}__xk__all__infonce__s{s}.npz", yt, cl) for s in NN_SEEDS},
        }
        return worst_attack_boot(yt, vecs, inv, W)

    def _zs_boot(name):
        vecs = {
            "cos": load_score_vec(cd, f"{cd.tag}__{name}__zs__cos.npz", yt, cl),
            "cca_transfer": load_score_vec(cd, f"{cd.tag}__{name}__zs__cca_transfer.npz", yt, cl),
            "infonce_transfer": load_score_vec(cd, f"{cd.tag}__{name}__zs__infonce_transfer.npz", yt, cl),
        }
        return worst_attack_boot(yt, vecs, inv, W)

    def _std_boot(name):
        vecs = {
            "cos": load_score_vec(cd, f"{cd.tag}__{name}__p2__all__cos.npz", yt, cl),
            "cca": load_score_vec(cd, f"{cd.tag}__{name}__p2__all__cca.npz", yt, cl),
            f"infonce__s{SEED}": load_score_vec(cd, f"{cd.tag}__{name}__p2__all__infonce__s{SEED}.npz", yt, cl),
        }
        return worst_attack_boot(yt, vecs, inv, W)

    # --- H-C4-1: Keyed-BTP Zero-Shot Evaluation Pitfall ---
    hc4_1 = {}
    for bname in ("BioHash_diffkey", "IoM_URP_diffkey"):
        a_pt, a_b, _ = _xk_boot(bname)
        z_pt, z_b, _ = _zs_boot(bname)
        st = paired_diff_stats(a_pt, a_b, z_pt, z_b)
        st["pass_ge_15pp_and_ci_gt_0"] = bool(st["point_diff_pp"] >= 15.0 and st["ci_lower_gt_0"])
        hc4_1[bname] = st
    hc4_1["overall_pass_before_holm"] = bool(all(hc4_1[b]["pass_ge_15pp_and_ci_gt_0"] for b in ("BioHash_diffkey", "IoM_URP_diffkey")))

    # --- H-C4-2: Linear Erasure Impossibility (Relative Primary Standard) ---
    S_raw, Yte, cl_items = diag_decision_scores(X0, cd)
    S_p16, _, _ = diag_decision_scores(X_person16, cd)
    inv_i, W_i = boot_weights(cl_items, B=B_BOOT, seed=SEED_C)
    d_raw_pt, d_raw_b = diag_macro_boot(S_raw, Yte, inv_i, W_i)
    d_p16_pt, d_p16_b = diag_macro_boot(S_p16, Yte, inv_i, W_i)
    person16_diag_loss = paired_diff_stats(d_raw_pt, d_raw_b, d_p16_pt, d_p16_b)

    raw_worst = raw_ref["summary"]["p2_all_worst"]
    rel_floor = raw_worst - 0.05
    lin_methods = {}
    qualifying_methods = []
    for mname in ("INLP_R64", "INLP_R128", "LEACE", "RLACE_R64", "RLACE_R128"):
        u = json.load(open(os.path.join(cd.out_dir, f"{cd.tag}__{mname}.json")))
        dl = u["diag"]["loss_pp"]
        rw = u["summary"]["p2_all_worst"]
        rec = dict(
            diag_loss_pp=dl,
            residual_worst_adaptive=rw,
            raw_worst_adaptive=raw_worst,
            relative_floor_raw_minus_5pp=rel_floor,
            passes_diag_le_2pp=bool(dl <= 2.0),
            passes_relative_retention=bool(rw >= rel_floor),
            secondary_abs_ge_075=bool(rw >= 0.75),
        )
        lin_methods[mname] = rec
        if dl <= 2.0:
            qualifying_methods.append(mname)
    # Check each of the 3 families (INLP, LEACE, RLACE) that have a unit at diag_loss <= 2.0pp
    hc4_2 = dict(
        raw_worst_adaptive=raw_worst,
        relative_floor_raw_minus_5pp=rel_floor,
        linear_methods=lin_methods,
        qualifying_le_2pp=qualifying_methods,
        all_qualifying_retain_within_5pp=bool(len(qualifying_methods) > 0 and all(lin_methods[m]["passes_relative_retention"] for m in qualifying_methods)),
        person_r16_diag_loss=person16_diag_loss,
        person_r16_loss_ge_5pp_and_ci_gt_0=bool(person16_diag_loss["point_diff_pp"] >= 5.0 and person16_diag_loss["ci_lower_gt_0"]),
    )
    hc4_2["overall_pass"] = bool(hc4_2["all_qualifying_retain_within_5pp"] and hc4_2["person_r16_loss_ge_5pp_and_ci_gt_0"])

    # --- H-C4-3: Verbatim Phase 3 Gate Evaluation (3-seed mean + paired CI) ---
    # Mean across 3 seeds
    def _seed_mean_std(objs_dict, fn):
        vals = [fn(objs_dict[sd]) for sd in SEEDS]
        return dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)), per_seed={str(sd): float(v) for sd, v in zip(SEEDS, vals)})

    a1_bal = _seed_mean_std(bal_objs, lambda o: o["summary"]["zeroshot_worst"])
    a1_str = _seed_mean_std(str_objs, lambda o: o["summary"]["zeroshot_worst"])
    A1_pass = bool(a1_bal["mean"] <= 0.54 and a1_str["mean"] <= 0.54)

    a2_proto_r = _seed_mean_std(proto_objs, lambda o: o["retrieval"]["recall_loss_pp"])
    a2_proto_m = _seed_mean_std(proto_objs, lambda o: o["retrieval"]["map_loss_pp"])
    a2_bal_r = _seed_mean_std(bal_objs, lambda o: o["retrieval"]["recall_loss_pp"])
    a2_bal_m = _seed_mean_std(bal_objs, lambda o: o["retrieval"]["map_loss_pp"])
    a2_str_r = _seed_mean_std(str_objs, lambda o: o["retrieval"]["recall_loss_pp"])
    a2_str_m = _seed_mean_std(str_objs, lambda o: o["retrieval"]["map_loss_pp"])
    # Verbatim A2 applies to Recall@10 <= 2.0pp and MAP@10 <= 2.5pp (report all 3 tiers; gate checks Proto & Keyed_Strong!)
    A2_proto_pass = bool(a2_proto_r["mean"] <= 2.0 and a2_proto_m["mean"] <= 2.5)
    A2_bal_pass = bool(a2_bal_r["mean"] <= 2.0 and a2_bal_m["mean"] <= 2.5)
    A2_strong_pass = bool(a2_str_r["mean"] <= 2.0 and a2_str_m["mean"] <= 2.5)
    A2_pass = bool(A2_proto_pass and A2_strong_pass)

    # A3-Proto: diag loss <= 2.5pp AND adaptive same-model significantly below INLP/LEACE/RLACE/PERSON_R16/DP_s0.05
    a3_proto_diag = _seed_mean_std(proto_objs, lambda o: o["diag"]["loss_pp"])
    key5 = ["INLP_R128", "LEACE", "RLACE_R128", "PERSON_R16", "DP_gauss_s0.05"]
    proto_boot_vs_key5 = {}
    # Pool 3-seed bootstrap distributions (average across the 3 model seeds per bootstrap replicate)
    p_pts, p_bs = [], []
    for sd in SEEDS:
        pt, bb, _ = _std_boot(f"MedUnlinkV2_Proto_s{sd}")
        p_pts.append(pt)
        p_bs.append(bb)
    p_mean_pt, p_mean_b = float(np.mean(p_pts)), np.mean(np.stack(p_bs), axis=0)
    for bname in key5:
        b_pt, b_b, _ = _std_boot(bname)
        proto_boot_vs_key5[bname] = paired_diff_stats(b_pt, b_b, p_mean_pt, p_mean_b)
    A3_proto_pass = bool(
        a3_proto_diag["mean"] <= 2.5
        and all(proto_boot_vs_key5[b]["ci_lower_gt_0"] for b in key5)
    )

    # A3-Keyed_Strong: ALL 4 sub-requirements + diag loss <= 4.5pp
    a3_str_diag = _seed_mean_std(str_objs, lambda o: o["diag"]["loss_pp"])
    a3_str_dm_inf = _seed_mean_std(str_objs, lambda o: o["summary"]["xk_dm_infonce"])
    a3_str_all_inf = _seed_mean_std(str_objs, lambda o: o["summary"]["xk_all_infonce"])
    oracle_all_inf = oracle_ref["summary"]["p2_all_infonce"]

    # Pooled 3-seed Keyed_Strong XK worst vs BioHash & IoM
    ks_pts, ks_bs = [], []
    for sd in SEEDS:
        pt, bb, _ = _xk_boot(f"MedUnlinkV2_Keyed_Strong_s{sd}")
        ks_pts.append(pt)
        ks_bs.append(bb)
    ks_mean_pt, ks_mean_b = float(np.mean(ks_pts)), np.mean(np.stack(ks_bs), axis=0)
    bh_xk_pt, bh_xk_b, _ = _xk_boot("BioHash_diffkey")
    im_xk_pt, im_xk_b, _ = _xk_boot("IoM_URP_diffkey")
    ks_vs_bh_priv = paired_diff_stats(bh_xk_pt, bh_xk_b, ks_mean_pt, ks_mean_b)
    ks_vs_im_priv = paired_diff_stats(im_xk_pt, im_xk_b, ks_mean_pt, ks_mean_b)

    # Paired diag-loss advantage: Keyed_Strong macro-AUC minus BioHash / IoM macro-AUC
    S_bh, _, _ = diag_decision_scores(bhA, cd)
    S_im, _, _ = diag_decision_scores(imA, cd)
    d_bh_pt, d_bh_b = diag_macro_boot(S_bh, Yte, inv_i, W_i)
    d_im_pt, d_im_b = diag_macro_boot(S_im, Yte, inv_i, W_i)
    d_ks_pts, d_ks_bs = [], []
    for sd in SEEDS:
        ZA_sd = np.load(os.path.join(cd.ckpt_dir, f"{cd.tag}__MedUnlinkV2_Keyed_Strong_s{sd}.npz"))["ZA"]
        S_sd, _, _ = diag_decision_scores(ZA_sd, cd)
        pt, bb = diag_macro_boot(S_sd, Yte, inv_i, W_i)
        d_ks_pts.append(pt)
        d_ks_bs.append(bb)
    d_ks_mean_pt, d_ks_mean_b = float(np.mean(d_ks_pts)), np.mean(np.stack(d_ks_bs), axis=0)
    ks_vs_bh_diag = paired_diff_stats(d_ks_mean_pt, d_ks_mean_b, d_bh_pt, d_bh_b)
    ks_vs_im_diag = paired_diff_stats(d_ks_mean_pt, d_ks_mean_b, d_im_pt, d_im_b)

    req1 = bool(
        ks_vs_bh_priv["point_diff_pp"] >= 10.0 and ks_vs_bh_priv["ci_lower_gt_0"]
        and ks_vs_im_priv["point_diff_pp"] >= 10.0 and ks_vs_im_priv["ci_lower_gt_0"]
    )
    req2 = bool(
        ks_vs_bh_diag["point_diff_pp"] >= 4.0 and ks_vs_bh_diag["ci_lower_gt_0"]
        and ks_vs_im_diag["point_diff_pp"] >= 4.0 and ks_vs_im_diag["ci_lower_gt_0"]
    )
    req3 = bool(a3_str_dm_inf["mean"] <= 0.58)
    req4 = bool(a3_str_all_inf["mean"] <= oracle_all_inf + 0.05)
    A3_ks_pass = bool(a3_str_diag["mean"] <= 4.5 and req1 and req2 and req3 and req4)

    hc4_3 = dict(
        A1_zeroshot_public_bridge=dict(Keyed_Bal=a1_bal, Keyed_Strong=a1_str, threshold_max=0.54, PASS=A1_pass),
        A2_retrieval_utility=dict(
            Proto=dict(recall_loss_pp=a2_proto_r, map_loss_pp=a2_proto_m, PASS=A2_proto_pass),
            Keyed_Bal=dict(recall_loss_pp=a2_bal_r, map_loss_pp=a2_bal_m, PASS=A2_bal_pass),
            Keyed_Strong=dict(recall_loss_pp=a2_str_r, map_loss_pp=a2_str_m, PASS=A2_strong_pass),
            PASS=A2_pass,
        ),
        A3_Proto=dict(
            diag_loss_pp=a3_proto_diag,
            threshold_max_pp=2.5,
            target_cxr_pp=2.0,
            vs_key5_paired_boot=proto_boot_vs_key5,
            PASS=A3_proto_pass,
        ),
        A3_Keyed_Strong=dict(
            diag_loss_pp=a3_str_diag,
            diag_threshold_max_pp=4.5,
            req1_privacy_ge_10pp_vs_BioHash=ks_vs_bh_priv,
            req1_privacy_ge_10pp_vs_IoM=ks_vs_im_priv,
            req1_PASS=req1,
            req2_diag_adv_ge_4pp_vs_BioHash=ks_vs_bh_diag,
            req2_diag_adv_ge_4pp_vs_IoM=ks_vs_im_diag,
            req2_PASS=req2,
            req3_dm_neg_infonce=a3_str_dm_inf,
            req3_threshold_max=0.58,
            req3_PASS=req3,
            req4_all_neg_infonce=a3_str_all_inf,
            req4_oracle_all_infonce=oracle_all_inf,
            req4_gap_to_oracle=round(a3_str_all_inf["mean"] - oracle_all_inf, 4),
            req4_PASS=req4,
            PASS=A3_ks_pass,
        ),
        OVERALL_H_C4_3_PASS=bool(A1_pass and A2_pass and A3_proto_pass and A3_ks_pass),
        preregistered_outcome="Outcome_A_CONFIRMED" if (A1_pass and A2_pass and A3_proto_pass and A3_ks_pass) else "Outcome_B_EMPIRICAL_FRONTIER_ONLY",
    )

    summary_out = dict(
        cohort=cohort,
        model=cd.model,
        partner=cd.partner,
        osf_doi="https://doi.org/10.17605/OSF.IO/C2TSH",
        raw_diag_auc=raw_ref["diag"]["macro_auc"],
        raw_recall_at_10=raw_ref["retrieval"]["recall_at_10"],
        raw_map_at_10=raw_ref["retrieval"]["map_at_10"],
        raw_p2_all_worst=raw_ref["summary"]["p2_all_worst"],
        oracle_all_infonce=oracle_all_inf,
        BioHash_diffkey_summary=bh_obj["summary"],
        IoM_URP_diffkey_summary=im_obj["summary"],
        H_C4_1=hc4_1,
        H_C4_2=hc4_2,
        H_C4_3=hc4_3,
    )
    atomic_json(os.path.join(cd.out_dir, f"C4_SUMMARY_{cohort}.json"), summary_out)
    log(
        f"=== C4 {cohort} ({cd.model}) SUMMARY ===\n"
        f"  H-C4-1 (Keyed-BTP gap >=15pp): BioHash={hc4_1['BioHash_diffkey']['point_diff_pp']:+.2f}pp "
        f"IoM={hc4_1['IoM_URP_diffkey']['point_diff_pp']:+.2f}pp -> PASS={hc4_1['overall_pass_before_holm']}\n"
        f"  H-C4-2 (Linear erasure rel): qual={qualifying_methods} P16_loss={person16_diag_loss['point_diff_pp']:+.2f}pp -> PASS={hc4_2['overall_pass']}\n"
        f"  H-C4-3 (Verbatim P3 gate): A1={A1_pass} A2={A2_pass} A3_Proto={A3_proto_pass} A3_KS={A3_ks_pass} "
        f"(r1={req1} r2={req2} r3={req3} r4={req4}) -> {hc4_3['preregistered_outcome']}"
    )


def run_hubert_ecg_c4_check():
    """Secondary confirmatory H-C4-1 & H-C4-2 check on public pretrained SSL hubert_ecg (MIMIC-IV-ECG)."""
    cd = CohortData("mimic_ecg", model_override="hubert_ecg", partner_override="ecg_resnet1d")
    X0 = cd.embs[cd.model]
    cd.build_dm_pairs("CAL")
    cd.build_dm_pairs("TEST")
    raw_ref = run_unkeyed_unit(cd, "raw", X0, dict(family="raw", dim=int(X0.shape[1])), raw_ref=None, do_p1=False)
    Ub = person_bases(X0.astype(np.float64), cd)
    run_unkeyed_unit(cd, "PERSON_R16", apply_proj(X0, Ub, 16), dict(family="PERSON", rank=16), raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,), do_p1=False)
    Ui = inlp_basis(X0.astype(np.float64), cd, r_max=128)
    run_unkeyed_unit(cd, "INLP_R128", apply_proj(X0, Ui, 128), dict(family="INLP", rank=128), raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,), do_p1=False)
    Ul, lmeta = leace_basis(X0.astype(np.float64), cd)
    run_unkeyed_unit(cd, "LEACE", apply_proj(X0, Ul), dict(family="LEACE", **lmeta), raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,), do_p1=False)
    Ur = rlace_basis(X0.astype(np.float64), cd, r_max=128)
    run_unkeyed_unit(cd, "RLACE_R128", apply_proj(X0, Ur, 128), dict(family="RLACE", rank=128), raw_ref=raw_ref, do=("cos", "cca", "infonce"), inf_seeds=(SEED,), do_p1=False)
    bh_obj = run_keyed_unit(cd, "BioHash_diffkey", biohash(X0, KEY_A), biohash(X0, KEY_B), dict(family="BioHash", m=256), raw_ref, do_p1=False)
    im_obj = run_keyed_unit(cd, "IoM_URP_diffkey", iom_urp(X0, KEY_A), iom_urp(X0, KEY_B), dict(family="IoM-URP", m=128, q=8), raw_ref, do_p1=False)

    inv, W = boot_weights(cd.cl, B=B_BOOT, seed=SEED_C)
    yt, cl = cd.yt, cd.cl
    hc4_1 = {}
    for bname in ("BioHash_diffkey", "IoM_URP_diffkey"):
        a_vecs = {
            "cca": load_score_vec(cd, f"{cd.tag}__{bname}__xk__all__cca.npz", yt, cl),
            "rbf_kcca": load_score_vec(cd, f"{cd.tag}__{bname}__xk__all__rbf_kcca.npz", yt, cl),
            **{f"infonce__s{s}": load_score_vec(cd, f"{cd.tag}__{bname}__xk__all__infonce__s{s}.npz", yt, cl) for s in NN_SEEDS},
        }
        z_vecs = {
            "cos": load_score_vec(cd, f"{cd.tag}__{bname}__zs__cos.npz", yt, cl),
            "cca_transfer": load_score_vec(cd, f"{cd.tag}__{bname}__zs__cca_transfer.npz", yt, cl),
            "infonce_transfer": load_score_vec(cd, f"{cd.tag}__{bname}__zs__infonce_transfer.npz", yt, cl),
        }
        a_pt, a_b, _ = worst_attack_boot(yt, a_vecs, inv, W)
        z_pt, z_b, _ = worst_attack_boot(yt, z_vecs, inv, W)
        hc4_1[bname] = paired_diff_stats(a_pt, a_b, z_pt, z_b)
    atomic_json(
        os.path.join(cd.out_dir, "C4_SECONDARY_hubert_ecg.json"),
        dict(
            cohort="mimic_ecg",
            model="hubert_ecg",
            raw_summary=raw_ref["summary"],
            BioHash_summary=bh_obj["summary"],
            IoM_summary=im_obj["summary"],
            H_C4_1_hubert=hc4_1,
        ),
    )
    log(
        f"[DONE] C4 secondary hubert_ecg check: BioHash gap={hc4_1['BioHash_diffkey']['point_diff_pp']:+.2f}pp, "
        f"IoM gap={hc4_1['IoM_URP_diffkey']['point_diff_pp']:+.2f}pp"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["nih_sealed", "mimic_ecg"])
    ap.add_argument("--with-hubert-check", action="store_true")
    args = ap.parse_args()
    global _LOG_PATH
    _LOG_PATH = os.path.join(RUN_C, "logs", f"c4_{args.cohort}.log")
    log(f"=== C4 CONFIRMATORY DEFENSE START: cohort={args.cohort} ===")
    try:
        run_full_c4(args.cohort)
        if args.cohort == "mimic_ecg" and args.with_hubert_check:
            run_hubert_ecg_c4_check()
    except Exception:
        log("C4 FAILED\n" + traceback.format_exc())
        raise
    log(f"=== C4 CONFIRMATORY DEFENSE DONE: cohort={args.cohort} ===")


if __name__ == "__main__":
    main()
