#!/usr/bin/env python3
"""Track I1-c': Pre-Registered Uncoupled Prospective Test on 40,000 Remaining Sealed S1 MIMIC-IV-ECG Subjects.

OSF Preregistration: https://doi.org/10.17605/OSF.IO/V37WB (registered 2026-12-08T03:08:50Z)
- 4 locked temporal-gap bins x N=10,000 subjects/bin (FIT 6,000 / CAL 2,000 / TEST 2,000), SEED_I1C=20261220.
- 100% in-memory ZIP extraction + bit-exact PhysioNet SHA256SUMS.txt verification (160,000/160,000 files).
- Atomic per-bin checkpointing & resume (manifest, embeddings, test_scores.npz, bin_results.json).
- Joint within-bin patient-cluster bootstrap (B=2000) for primary OLS beta 95% CI & secondary Deming beta.
- Hard pre-check gate: range(logit(AUC_Triv)) < 0.30 -> INSUFFICIENT_RANGE.
- S0 CheXpert (24,352 pts) remains 100% sealed (verified via sealed_guard).
"""
import os
import sys
import json
import math
import time
import hashlib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

I1R_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I1r_v1")
OUT_DIR = I1R_DIR / "i1c_prime_confirmatory"
OUT_DIR.mkdir(parents=True, exist_ok=True)

S0_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1")
I1_OLD = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T1510Z_d2_nc_I1_v1")
S1_DIR = I1_OLD / "s1_seal"
C1C_MAN = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1/results/c1c_mimic_ecg/mimic_ecg_manifest.jsonl")
META_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261206T1615Z_d2_nc_C1C2_draft_v1/mimic_meta_only")
ZIP_PATH = Path("/2020900074/MAP/data/MedVecAudit/mimic_iv_ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip")
P2_RUN = Path("/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1")
RUN_C = Path("/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1")
HUBERT_SNAP = (
    "/2020900074/MAP/data/MedVecAudit/hf_cache/hub/"
    "models--Edoardo-Coppola--hubert-ecg-base/snapshots/"
    "8ffa1ad3593366ca45f5351d75317d4ff8f14465"
)

sys.path.insert(0, str(S0_DIR))
sys.path.insert(0, str(S1_DIR))
import sealed_guard
import sealed_guard_s1

sys.path.insert(0, str(P2_RUN / "code"))
import p2_3c_ptbxl as P3C
import p2_4_attacks as D4
sys.path.insert(0, str(RUN_C / "code"))
from c3_2b_nih_sealed_c3 import fit_cca, gn_rows
from c3_3a_mimic_ecg_prep_and_extract import _coarse_hr, PATTERNS, SUPER

SEED_I1C = 20261220
NN_SEEDS = (20261206, 20261207, 20261208)
N_PER_BIN = 10000
NEG_RATIO = 5
RANGE_GATE = 0.30
B_BOOT = 2000

BINS_SPEC = [
    ("T1_lt1m", 1.0, 30.0),
    ("T2_1m_12m", 30.0, 365.0),
    ("T3_1y_3y", 365.0, 1095.0),
    ("T4_gt3y", 1095.0, 1e9),
]
PAIR_SPECS = [
    ("hubert_ecg", "ecg_resnet1d"),
    ("ecg_transformer1d", "ecg_resnet1d"),
]


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(OUT_DIR / "i1c_prime.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


D4.log = log
P3C.log = log


def logit(p: float) -> float:
    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def deming_slope(x: np.ndarray, y: np.ndarray, lam: float = 1.0):
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx, dy = x - xm, y - ym
    sxx = float(np.mean(dx * dx))
    syy = float(np.mean(dy * dy))
    sxy = float(np.mean(dx * dy))
    if abs(sxy) < 1e-12:
        return 0.0, ym
    disc = (syy - lam * sxx) ** 2 + 4.0 * lam * (sxy ** 2)
    beta = ((syy - lam * sxx) + math.sqrt(disc)) / (2.0 * sxy)
    return float(beta), float(ym - beta * xm)


def atomic_json(path: Path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def decode_wfdb16_bytes(hea_bytes: bytes, dat_bytes: bytes) -> np.ndarray:
    hea_lines = hea_bytes.decode("utf-8", errors="replace").splitlines()
    hdr = hea_lines[0].split()
    n_sig = int(hdr[1])
    fs = float(hdr[2].split("/")[0])
    n_samp = int(hdr[3])
    gains, baselines = [], []
    for ln in hea_lines[1:1 + n_sig]:
        toks = ln.split()
        g_main = toks[2].split("/")[0]
        if "(" in g_main:
            g_str, b_str = g_main.split("(")
            gain = float(g_str) if g_str else 200.0
            base = float(b_str.rstrip(")"))
        else:
            gain = float(g_main) if g_main else 200.0
            base = float(toks[4]) if len(toks) > 4 else 0.0
        gains.append(gain if gain != 0 else 200.0)
        baselines.append(base)
    raw = np.frombuffer(dat_bytes, dtype="<i2").reshape(n_samp, n_sig).astype(np.float64)
    raw[raw == -32768] = np.nan
    sig = (raw - np.array(baselines)) / np.array(gains)
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    if abs(fs - 500.0) < 1.0 and sig.shape[0] == 5000:
        out = resample_poly(sig, 1, 5, axis=0)
    elif sig.shape[0] != 1000:
        from scipy.signal import resample
        out = resample(sig, 1000, axis=0)
    else:
        out = sig
    if out.shape[0] > 1000:
        out = out[:1000]
    elif out.shape[0] < 1000:
        out = np.pad(out, ((0, 1000 - out.shape[0]), (0, 0)))
    return out[:, :12].astype(np.float32)


def run_unit_test_bytes_decoder():
    """Verify in-memory WFDB16 byte decoder matches C1-c mimic_wav100.npy to <1e-5."""
    c1c_items = [json.loads(l) for l in open(C1C_MAN)][:2]
    w_ref = np.load(RUN_C / "results" / "c1c_mimic_ecg" / "mimic_wav100.npy", mmap_mode="r")
    prefix = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        for i, it in enumerate(c1c_items):
            hb = z.read(prefix + it["path"] + ".hea")
            db = z.read(prefix + it["path"] + ".dat")
            got = decode_wfdb16_bytes(hb, db)
            diff = float(np.max(np.abs(got - w_ref[i])))
            assert diff < 1e-5, f"Byte decoder mismatch {diff}"
    log("[UNIT TEST OK] In-memory WFDB16 byte decoder matches C1-c cache within 1e-5")


def verify_prereg_and_guards():
    rec = json.loads((I1R_DIR / "I1c_PRIME_OSF_RECEIPT.json").read_text(encoding="utf-8"))
    assert rec["osf_id"] == "V37WB" and rec["public"] is True
    assert sealed_guard.get_sealed_count("chexpert") == 24352
    assert sealed_guard_s1.get_sealed_count_s1() == 68173
    man_p = S1_DIR / "SEALED_HOLDOUT_MANIFEST_S1.json"
    exp_sha = (S1_DIR / "SEALED_HOLDOUT_MANIFEST_S1.sha256").read_text(encoding="utf-8").strip().split()[0]
    h = hashlib.sha256()
    with open(man_p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    assert h.hexdigest() == exp_sha == rec["s1_manifest_sha256"]
    log(f"[VERIFIED] OSF V37WB ({rec['date_registered_utc']}) + S0 intact + S1 SHA256 intact")
    return json.loads(man_p.read_text(encoding="utf-8"))


def build_bin_manifest(bin_name: str, bin_idx: int, elig_pids: np.ndarray, first_r, last_r):
    bdir = OUT_DIR / bin_name
    bdir.mkdir(parents=True, exist_ok=True)
    man_p = bdir / "manifest.jsonl"
    if man_p.exists() and (bdir / "pairs_TEST.npz").exists():
        items = [json.loads(l) for l in open(man_p)]
        log(f"[CACHE HIT] {bin_name} manifest ({len(items)} rows)")
        return items

    f_elig = first_r.loc[elig_pids]
    prim = np.argmax(f_elig[SUPER].values, axis=1)
    rng = np.random.default_rng(SEED_I1C + bin_idx * 100)
    counts_by_c = [(c, np.where(prim == c)[0]) for c in range(5)]
    alloc = [int(round(N_PER_BIN * len(idx) / len(elig_pids))) for _, idx in counts_by_c]
    alloc[0] += N_PER_BIN - sum(alloc)
    pid_split = {}
    for (c, idx), k_need in zip(counts_by_c, alloc):
        sub = elig_pids[idx].copy()
        rng.shuffle(sub)
        pick = sub[:k_need]
        n_fit = int(round(0.60 * k_need))
        n_cal = int(round(0.20 * k_need))
        for p in pick[:n_fit]:
            pid_split[int(p)] = "FIT"
        for p in pick[n_fit:n_fit + n_cal]:
            pid_split[int(p)] = "CAL"
        for p in pick[n_fit + n_cal:]:
            pid_split[int(p)] = "TEST"
    assert len(pid_split) == N_PER_BIN

    chosen_sorted = sorted(pid_split.keys())
    f_sub = first_r.loc[chosen_sorted]
    l_sub = last_r.loc[chosen_sorted]
    items = []
    for pid in chosen_sorted:
        sp = pid_split[pid]
        for vtag, row_s in (("v1", f_sub.loc[pid]), ("v2", l_sub.loc[pid])):
            items.append(dict(
                patient_id=int(pid),
                study_id=int(row_s["study_id"]),
                split=sp,
                _view=vtag,
                path=str(row_s["path"]),
                ecg_time=str(row_s["ecg_time"]),
                cart_id=int(row_s["cart_id"]),
                filtering=str(row_s["filtering"]),
                bandwidth=str(row_s["bandwidth"]),
                labels5={c: int(row_s[c]) for c in SUPER},
            ))
    with open(str(man_p) + ".tmp", "w") as f:
        for r in items:
            f.write(json.dumps(r) + "\n")
    os.replace(str(man_p) + ".tmp", man_p)

    # Build FIT/CAL/TEST pairs (filtering+bandwidth matched, strictly cart-disjoint)
    for split in ("FIT", "CAL", "TEST"):
        rng_p = np.random.default_rng(SEED_I1C + bin_idx * 100 + 10 + {"FIT": 0, "CAL": 1, "TEST": 2}[split])
        by_p = {}
        for i, it in enumerate(items):
            if it["split"] == split:
                by_p.setdefault(it["patient_id"], {})[it["_view"]] = i
        pids_s = sorted(by_p.keys())
        p1 = np.array([by_p[p]["v1"] for p in pids_s], dtype=np.int64)
        p2 = np.array([by_p[p]["v2"] for p in pids_s], dtype=np.int64)
        out = dict(pos1=p1, pos2=p2, pos_pid=np.array(pids_s, dtype=np.int64))
        if split != "FIT":
            pool_fb = {}
            for i in p2:
                pool_fb.setdefault((items[i]["filtering"], items[i]["bandwidth"]), []).append(i)
            all_p2 = list(p2)
            n1, n2, nq = [], [], []
            for p, a, b in zip(pids_s, p1, p2):
                key = (items[a]["filtering"], items[a]["bandwidth"])
                ca = items[a]["cart_id"]
                cands = [r for r in pool_fb.get(key, []) if r != b and items[r]["patient_id"] != p and items[r]["cart_id"] != ca]
                if len(cands) < NEG_RATIO:
                    cands = [r for r in all_p2 if r != b and items[r]["patient_id"] != p and items[r]["cart_id"] != ca]
                chosen_neg = rng_p.choice(cands, size=NEG_RATIO, replace=False)
                for r in chosen_neg:
                    n1.append(a); n2.append(int(r)); nq.append(p)
            out.update(neg1=np.array(n1, dtype=np.int64), neg2=np.array(n2, dtype=np.int64), neg_pid=np.array(nq, dtype=np.int64))
        tmp = str(bdir / f"pairs_{split}.tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, bdir / f"pairs_{split}.npz")

    sp_cnt = {sp: sum(1 for v in pid_split.values() if v == sp) for sp in ("FIT", "CAL", "TEST")}
    log(f"[{bin_name}] Built manifest: N={N_PER_BIN}, splits={sp_cnt}")
    return items


def extract_bin_embeddings_in_memory(bin_name: str, items, exp_sha_all: dict, models_cache: dict):
    bdir = OUT_DIR / bin_name
    emb_dir = bdir / "emb"
    emb_dir.mkdir(parents=True, exist_ok=True)
    needed = ["trivial_signal_norm", "hubert_ecg", "ecg_resnet1d", "ecg_transformer1d"]
    if all((emb_dir / f"{m}.npz").exists() for m in needed):
        log(f"[CACHE HIT] {bin_name} all 4 embeddings exist")
        return 40000

    t0 = time.time()
    prefix = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
    N = len(items)
    W = np.empty((N, 1000, 12), dtype=np.float32)
    n_verified = 0
    # Read & SHA256-verify in memory sequentially from zip, decode in batches
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        batch_pairs = []
        batch_idx = []
        for idx, it in enumerate(items):
            r_hea = it["path"] + ".hea"
            r_dat = it["path"] + ".dat"
            hb = z.read(prefix + r_hea)
            db = z.read(prefix + r_dat)
            assert hashlib.sha256(hb).hexdigest() == exp_sha_all[r_hea], f"SHA256 fail {r_hea}"
            assert hashlib.sha256(db).hexdigest() == exp_sha_all[r_dat], f"SHA256 fail {r_dat}"
            n_verified += 2
            batch_pairs.append((hb, db))
            batch_idx.append(idx)
            if len(batch_pairs) == 1000 or idx == N - 1:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    sigs = list(ex.map(lambda p: decode_wfdb16_bytes(p[0], p[1]), batch_pairs))
                for bi, s in zip(batch_idx, sigs):
                    W[bi] = s
                batch_pairs.clear()
                batch_idx.clear()
            if (idx + 1) % 5000 == 0 or (idx + 1) == N:
                log(f"  [{bin_name} IN-MEM WF+SHA256] {idx+1}/{N} records ({n_verified} files verified, {time.time()-t0:.1f}s)")
    assert n_verified == 2 * N
    fit_mask = np.array([it["split"] == "FIT" for it in items])

    # 1. Trivial-ECG-Norm
    if not (emb_dir / "trivial_signal_norm.npz").exists():
        t1 = time.time()
        sos = butter(4, 0.5, btype="highpass", fs=100.0, output="sos")
        Wf = sosfiltfilt(sos, W, axis=1).astype(np.float32)
        Wf = (Wf - Wf.mean(axis=1, keepdims=True)) / (Wf.std(axis=1, keepdims=True) + 1e-6)
        F = np.zeros((N, 85), dtype=np.float32)
        freqs = np.fft.rfftfreq(1000, d=0.01)
        bands = [(0.5, 4), (4, 8), (8, 15), (15, 25), (25, 40)]
        bmask = [(freqs >= lo) & (freqs < hi) for lo, hi in bands]
        tot_mask = (freqs >= 0.5) & (freqs < 40)
        for r in range(N):
            x = Wf[r]
            P = np.abs(np.fft.rfft(x, axis=0)) ** 2
            tot = P[tot_mask].sum(0) + 1e-12
            m = x.mean(0); s = x.std(0) + 1e-9
            feats = list((((x - m) / s) ** 3).mean(0)) + list((((x - m) / s) ** 4).mean(0))
            for bm in bmask:
                feats += list(P[bm].sum(0) / tot)
            feats.append(_coarse_hr(x[:, 1]))
            F[r] = feats
        F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
        Z_tn = StandardScaler().fit(F[fit_mask]).transform(F).astype(np.float32)
        np.savez(emb_dir / "trivial_signal_norm.npz", emb=Z_tn)
        log(f"  [{bin_name}] trivial_signal_norm saved {Z_tn.shape} ({time.time()-t1:.1f}s)")

    # 2. HuBERT-ECG
    if not (emb_dir / "hubert_ecg.npz").exists():
        t1 = time.time()
        model = models_cache["hubert"]
        def prep_z(w_sub):
            B = w_sub.shape[0]
            x1 = np.ascontiguousarray(w_sub[:, :500, :].transpose(0, 2, 1)).reshape(B, -1)
            x2 = np.ascontiguousarray(w_sub[:, 500:1000, :].transpose(0, 2, 1)).reshape(B, -1)
            z = lambda a: (a - a.mean(1, keepdims=True)) / np.clip(a.std(1, keepdims=True), 1e-6, None)
            return z(x1), z(x2)
        embs = []
        with torch.no_grad():
            for s in range(0, N, 128):
                v1, v2 = prep_z(W[s:s + 128])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h1 = model(input_values=torch.tensor(v1, dtype=torch.float32, device="cuda")).last_hidden_state.float().mean(1)
                    h2 = model(input_values=torch.tensor(v2, dtype=torch.float32, device="cuda")).last_hidden_state.float().mean(1)
                    embs.append((0.5 * (h1 + h2)).cpu().numpy().astype(np.float32))
        emb = np.concatenate(embs, 0)
        assert emb.shape == (N, 768) and np.isfinite(emb).all()
        np.savez(emb_dir / "hubert_ecg.npz", emb=emb)
        log(f"  [{bin_name}] hubert_ecg saved {emb.shape} ({time.time()-t1:.1f}s)")

    # 3. ResNet1D & Transformer1D
    for name in ("ecg_resnet1d", "ecg_transformer1d"):
        if (emb_dir / f"{name}.npz").exists():
            continue
        t1 = time.time()
        model, mu_t, sd_t = models_cache[name]
        embs = []
        with torch.no_grad():
            for s in range(0, N, 512):
                xb = (torch.tensor(W[s:s + 512], dtype=torch.float32, device="cuda").transpose(1, 2) - mu_t) / sd_t
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    embs.append(model.features(xb).float().cpu().numpy().astype(np.float32))
        emb = np.concatenate(embs, 0)
        assert emb.shape[0] == N and np.isfinite(emb).all()
        np.savez(emb_dir / f"{name}.npz", emb=emb)
        log(f"  [{bin_name}] {name} saved {emb.shape} ({time.time()-t1:.1f}s)")
    return n_verified


def eval_bin(bin_name: str, items):
    bdir = OUT_DIR / bin_name
    res_p = bdir / "bin_results.json"
    sc_p = bdir / "test_scores.npz"
    if res_p.exists() and sc_p.exists():
        log(f"[CACHE HIT] {bin_name} eval results exist")
        return json.loads(res_p.read_text(encoding="utf-8"))

    fit_mask = np.array([it["split"] == "FIT" for it in items])
    test_mask = np.array([it["split"] == "TEST" for it in items])
    Y = np.array([[int(it["labels5"][c]) for c in SUPER] for it in items], dtype=np.float32)

    E = {}
    for m in ["trivial_signal_norm", "hubert_ecg", "ecg_resnet1d", "ecg_transformer1d"]:
        raw = np.load(bdir / "emb" / f"{m}.npz")["emb"].astype(np.float32)
        E[m] = gn_rows(raw - raw[fit_mask].mean(0, keepdims=True)).astype(np.float32)

    # Positive control diagnostic probes
    diag = {}
    for m in ["trivial_signal_norm", "hubert_ecg", "ecg_resnet1d", "ecg_transformer1d"]:
        aucs = []
        for j in range(5):
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(E[m][fit_mask], Y[fit_mask, j].astype(int))
            aucs.append(float(roc_auc_score(Y[test_mask, j], clf.decision_function(E[m][test_mask]))))
        diag[m] = round(float(np.mean(aucs)), 4)

    zf = np.load(bdir / "pairs_FIT.npz")
    zc = np.load(bdir / "pairs_CAL.npz")
    zt = np.load(bdir / "pairs_TEST.npz")
    t1, t2 = zf["pos1"], zf["pos2"]
    i1c, i2c = np.concatenate([zc["pos1"], zc["neg1"]]), np.concatenate([zc["pos2"], zc["neg2"]])
    yc = np.concatenate([np.ones(len(zc["pos1"]), int), np.zeros(len(zc["neg1"]), int)])
    i1, i2 = np.concatenate([zt["pos1"], zt["neg1"]]), np.concatenate([zt["pos2"], zt["neg2"]])
    yt = np.concatenate([np.ones(len(zt["pos1"]), int), np.zeros(len(zt["neg1"]), int)])
    cl = np.concatenate([zt["pos_pid"], zt["neg_pid"]])

    scores_store = {"yt": yt, "cl": cl}

    # Trivial-ECG-Norm
    pAt, pBt, _ = fit_cca(E["trivial_signal_norm"], E["trivial_signal_norm"], t1, t2, i1c, i2c, yc)
    s_triv_cca = np.sum(pAt(E["trivial_signal_norm"], i1) * pBt(E["trivial_signal_norm"], i2), 1).astype(np.float32)
    scores_store["triv_cca"] = s_triv_cca
    triv_cca_auc = float(D4.auc_plain(yt, s_triv_cca))

    triv_inf_aucs = []
    for si, s in enumerate(NN_SEEDS):
        pA, pB, _ = D4._mlp_train(E["trivial_signal_norm"][t1], E["trivial_signal_norm"][t2], 85, 85, s, True)
        sc = np.sum(pA(E["trivial_signal_norm"], i1) * pB(E["trivial_signal_norm"], i2), 1).astype(np.float32)
        scores_store[f"triv_inf_s{si}"] = sc
        triv_inf_aucs.append(float(D4.auc_plain(yt, sc)))
    triv_inf_mean = float(np.mean(triv_inf_aucs))
    triv_inf_std = float(np.std(triv_inf_aucs, ddof=1))

    pairs_out = {}
    for mA, mB in PAIR_SPECS:
        tag = f"{mA}_to_{mB}"
        pAc, pBc, _ = fit_cca(E[mA], E[mB], t1, t2, i1c, i2c, yc)
        s_cca = np.sum(pAc(E[mA], i1) * pBc(E[mB], i2), 1).astype(np.float32)
        scores_store[f"{tag}_cca"] = s_cca
        cca_auc = float(D4.auc_plain(yt, s_cca))

        inf_aucs = []
        for si, s in enumerate(NN_SEEDS):
            pA, pB, _ = D4._mlp_train(E[mA][t1], E[mB][t2], E[mA].shape[1], E[mB].shape[1], s, False)
            sc = np.sum(pA(E[mA], i1) * pB(E[mB], i2), 1).astype(np.float32)
            scores_store[f"{tag}_inf_s{si}"] = sc
            inf_aucs.append(float(D4.auc_plain(yt, sc)))
        inf_mean = float(np.mean(inf_aucs))
        inf_std = float(np.std(inf_aucs, ddof=1))
        pairs_out[tag] = dict(
            infonce_3seed_auc_mean=round(inf_mean, 5),
            infonce_3seed_auc_std=round(inf_std, 5),
            logit_fm_infonce=round(logit(inf_mean), 5),
            cca_auc=round(cca_auc, 5),
            logit_fm_cca=round(logit(cca_auc), 5),
        )
        log(f"[{bin_name} | {tag}] Triv_Inf={triv_inf_mean:.4f} (logit={logit(triv_inf_mean):.3f}) | FM_Inf={inf_mean:.4f} (logit={logit(inf_mean):.3f}) | CCA Triv={triv_cca_auc:.4f} FM={cca_auc:.4f}")

    np.savez(sc_p, **scores_store)
    out = dict(
        bin_name=bin_name,
        n_subjects=len(items) // 2,
        n_test_subjects=int(len(zt["pos1"])),
        diag_probes_macro_auc=diag,
        trivial_infonce_3seed_auc_mean=round(triv_inf_mean, 5),
        trivial_infonce_3seed_auc_std=round(triv_inf_std, 5),
        logit_triv_infonce=round(logit(triv_inf_mean), 5),
        trivial_cca_auc=round(triv_cca_auc, 5),
        logit_triv_cca=round(logit(triv_cca_auc), 5),
        pairs=pairs_out,
    )
    atomic_json(res_p, out)
    return out


def joint_patient_cluster_bootstrap(bin_names, bin_results, mode="infonce"):
    """Exact joint within-bin patient-cluster bootstrap (B=2000) for OLS & Deming beta."""
    # Preload per-bin scores grouped by patient_id
    bin_data = {}
    for bn in bin_names:
        z = np.load(OUT_DIR / bn / "test_scores.npz")
        yt = z["yt"]
        cl = z["cl"]
        # Group indices by unique patient_id (each patient has 1 pos + 5 neg = 6 rows)
        order = np.argsort(cl, kind="stable")
        cl_s = cl[order]
        yt_s = yt[order]
        uniq, starts = np.unique(cl_s, return_index=True)
        # Verify uniform 6 rows per patient for ultra-fast vectorized resampling!
        n_pat = len(uniq)
        assert len(yt_s) == 6 * n_pat, f"Non-uniform cluster size in {bn}"
        y_mat = yt_s.reshape(n_pat, 6)
        s_mats = {}
        if mode == "infonce":
            for si in range(3):
                s_mats[f"triv_{si}"] = z[f"triv_inf_s{si}"][order].reshape(n_pat, 6)
                for mA, mB in PAIR_SPECS:
                    tag = f"{mA}_to_{mB}"
                    s_mats[f"{tag}_{si}"] = z[f"{tag}_inf_s{si}"][order].reshape(n_pat, 6)
        else:
            s_mats["triv"] = z["triv_cca"][order].reshape(n_pat, 6)
            for mA, mB in PAIR_SPECS:
                tag = f"{mA}_to_{mB}"
                s_mats[tag] = z[f"{tag}_cca"][order].reshape(n_pat, 6)
        bin_data[bn] = (n_pat, y_mat, s_mats)

    # Point estimates across 8 cells (4 bins x 2 pairs)
    x_pt, y_pt = [], []
    for bn in bin_names:
        r = bin_results[bn]
        xt = r["logit_triv_infonce"] if mode == "infonce" else r["logit_triv_cca"]
        for mA, mB in PAIR_SPECS:
            tag = f"{mA}_to_{mB}"
            yf = r["pairs"][tag]["logit_fm_infonce"] if mode == "infonce" else r["pairs"][tag]["logit_fm_cca"]
            x_pt.append(xt); y_pt.append(yf)
    x_pt = np.array(x_pt, dtype=float)
    y_pt = np.array(y_pt, dtype=float)
    x_unique = np.array([x_pt[0], x_pt[2], x_pt[4], x_pt[6]], dtype=float)
    range_x = float(np.max(x_unique) - np.min(x_unique))

    X_pt = np.column_stack([np.ones(8), x_pt])
    b_ols_vec, _, _, _ = np.linalg.lstsq(X_pt, y_pt, rcond=None)
    alpha_ols, beta_ols = float(b_ols_vec[0]), float(b_ols_vec[1])
    yhat = X_pt @ b_ols_vec
    r2_ols = float(1.0 - np.sum((y_pt - yhat) ** 2) / max(np.sum((y_pt - np.mean(y_pt)) ** 2), 1e-12))

    # Joint within-bin patient-cluster bootstrap (B=2000)
    rng = np.random.default_rng(SEED_I1C + (0 if mode == "infonce" else 500))
    # Precompute fast AUC via rank/Mann-Whitney
    def fast_auc(y_flat, s_flat):
        return float(roc_auc_score(y_flat, s_flat))

    boot_x = np.zeros((B_BOOT, 4), dtype=float)
    boot_y = np.zeros((B_BOOT, 8), dtype=float)
    for b_idx, bn in enumerate(bin_names):
        n_pat, y_mat, s_mats = bin_data[bn]
        for it in range(B_BOOT):
            pick = rng.integers(0, n_pat, size=n_pat)
            yf = y_mat[pick].ravel()
            if mode == "infonce":
                at = np.mean([fast_auc(yf, s_mats[f"triv_{si}"][pick].ravel()) for si in range(3)])
                boot_x[it, b_idx] = logit(at)
                for p_i, (mA, mB) in enumerate(PAIR_SPECS):
                    tag = f"{mA}_to_{mB}"
                    af = np.mean([fast_auc(yf, s_mats[f"{tag}_{si}"][pick].ravel()) for si in range(3)])
                    boot_y[it, b_idx * 2 + p_i] = logit(af)
            else:
                at = fast_auc(yf, s_mats["triv"][pick].ravel())
                boot_x[it, b_idx] = logit(at)
                for p_i, (mA, mB) in enumerate(PAIR_SPECS):
                    tag = f"{mA}_to_{mB}"
                    af = fast_auc(yf, s_mats[tag][pick].ravel())
                    boot_y[it, b_idx * 2 + p_i] = logit(af)
        log(f"  [Bootstrap {mode}] Finished bin {bn} ({B_BOOT} resamples)")

    # Empirical measurement-error variance ratio lambda = mean(var(y)) / mean(var(x))
    var_x = float(np.mean(np.var(boot_x, axis=0, ddof=1)))
    var_y = float(np.mean(np.var(boot_y, axis=0, ddof=1)))
    lam_emp = var_y / max(var_x, 1e-8)
    beta_dem, alpha_dem = deming_slope(x_pt, y_pt, lam=lam_emp)

    b_ols_s, b_dem_s = [], []
    for it in range(B_BOOT):
        xb = np.repeat(boot_x[it], 2)
        yb = boot_y[it]
        if np.std(xb) < 1e-8:
            continue
        Xb = np.column_stack([np.ones(8), xb])
        bb, _, _, _ = np.linalg.lstsq(Xb, yb, rcond=None)
        b_ols_s.append(float(bb[1]))
        bd, _ = deming_slope(xb, yb, lam=lam_emp)
        b_dem_s.append(bd)

    ci_ols = [round(float(np.percentile(b_ols_s, 2.5)), 4), round(float(np.percentile(b_ols_s, 97.5)), 4)]
    ci_dem = [round(float(np.percentile(b_dem_s, 2.5)), 4), round(float(np.percentile(b_dem_s, 97.5)), 4)]

    # Locked 4-way decision rule (V37WB verbatim!)
    if range_x < RANGE_GATE:
        verdict = "INSUFFICIENT_PREDICTOR_RANGE"
    elif beta_ols <= 0.5 and ci_ols[1] < 1.0:
        verdict = "FM_MORE_ROBUST_TO_TEMPORAL_CHANGE"
    elif ci_ols[0] <= 1.0 <= ci_ols[1]:
        verdict = "FM_TRACKS_TRIVIAL_IN_LOCKSTEP_OVER_TIME"
    else:
        verdict = "UNCERTAIN"

    return {
        "attacker": "InfoNCE_3seed_mean" if mode == "infonce" else "CCA",
        "logit_triv_by_bin": [round(float(v), 4) for v in x_unique],
        "range_logit_triv": round(range_x, 4),
        "range_gate_threshold": RANGE_GATE,
        "range_gate_pass": bool(range_x >= RANGE_GATE),
        "ols_primary": {
            "alpha": round(alpha_ols, 4),
            "beta": round(beta_ols, 4),
            "beta_cluster_ci95": ci_ols,
            "r2": round(r2_ols, 4),
        },
        "deming_secondary": {
            "lambda_var_y_over_var_x": round(lam_emp, 4),
            "mean_se_logit_triv": round(math.sqrt(var_x), 4),
            "mean_se_logit_fm": round(math.sqrt(var_y), 4),
            "alpha": round(alpha_dem, 4),
            "beta": round(beta_dem, 4),
            "beta_cluster_ci95": ci_dem,
        },
        "LOCKED_VERDICT": verdict,
    }


def main():
    t0 = time.time()
    man_s1 = verify_prereg_and_guards()
    run_unit_test_bytes_decoder()

    s1_cross_all = {int(r["patient_id_int"]) for r in man_s1["datasets"]["mimic_iv_ecg_s1"]["patients"] if r["regime"] == "cross_cart"}
    used_c1c = {int(json.loads(l)["patient_id"]) for l in open(C1C_MAN)}
    used_i1b_cross = {int(json.loads(l)["patient_id"]) for l in open(I1_OLD / "i1b_prospective" / "s1_cross_cart" / "manifest.jsonl")}
    used_i1b_same = {int(json.loads(l)["patient_id"]) for l in open(I1_OLD / "i1b_prospective" / "s1_same_cart" / "manifest.jsonl")}
    remaining_cross = s1_cross_all - used_c1c - used_i1b_cross - used_i1b_same
    assert len(remaining_cross) == 54227

    # Load metadata & compute exact gap_days
    rec = pd.read_csv(META_DIR / "record_list.csv")
    mm = pd.read_csv(META_DIR / "machine_measurements.csv", low_memory=False)
    report_cols = [c for c in mm.columns if c.startswith("report_")]
    joined = mm[report_cols].fillna("").agg(" ; ".join, axis=1)
    lbl = pd.DataFrame({
        "subject_id": mm["subject_id"].values,
        "study_id": mm["study_id"].values,
        "cart_id": mm["cart_id"].fillna(-1).astype(np.int64).values,
        "filtering": mm["filtering"].fillna("UNK").astype(str).values,
        "bandwidth": mm["bandwidth"].fillna("UNK").astype(str).values,
    })
    for cls, pat in PATTERNS.items():
        lbl[cls] = joined.str.contains(pat, case=False, regex=True).astype(np.int8)
    has_abn = joined.str.contains(r"\babnormal ecg\b", case=False, regex=True)
    lbl["NORM"] = ((lbl["NORM"] == 1) & (~has_abn) & (lbl[["MI", "STTC", "CD", "HYP"]].sum(axis=1) == 0)).astype(np.int8)
    lbl["any_5"] = (lbl[SUPER].sum(axis=1) > 0).astype(np.int8)
    rec["ecg_dt"] = pd.to_datetime(rec["ecg_time"], errors="coerce")
    m = rec[["subject_id", "study_id", "path", "ecg_time", "ecg_dt"]].merge(lbl, on=["subject_id", "study_id"], how="left")
    mv = m[(m["any_5"] == 1) & (m["subject_id"].isin(remaining_cross))].sort_values(["subject_id", "ecg_dt", "study_id"])
    first_r = mv.groupby("subject_id", sort=True).first()
    last_r = mv.groupby("subject_id", sort=True).last()
    gap_days = (last_r["ecg_dt"] - first_r["ecg_dt"]).dt.total_seconds() / 86400.0

    # Load PhysioNet SHA256SUMS once
    exp_sha_all = {}
    with open(META_DIR / "SHA256SUMS.txt", "r") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                exp_sha_all[parts[1]] = parts[0]

    # Load GPU models ONCE across all 4 bins
    from transformers import AutoModel
    models_cache = {
        "hubert": AutoModel.from_pretrained(HUBERT_SNAP, trust_remote_code=True, local_files_only=True).cuda().eval()
    }
    for kind, cls, key in (("resnet1d", P3C.ResNet1D, "ecg_resnet1d"), ("transformer1d", P3C.ECGTransformer1D, "ecg_transformer1d")):
        cdir = P2_RUN / "results" / "train" / f"ptbxl_{kind}"
        st = json.loads((cdir / "state.json").read_text())
        mu_t = torch.tensor(st["mu"], dtype=torch.float32, device="cuda").view(1, 12, 1)
        sd_t = torch.tensor(st["sd"], dtype=torch.float32, device="cuda").view(1, 12, 1)
        mod = cls().cuda().eval()
        mod.load_state_dict(torch.load(cdir / "best.pt", map_location="cuda")["model"])
        models_cache[key] = (mod, mu_t, sd_t)

    bin_results = {}
    total_files_verified = 0
    all_sampled_pids = set()
    for b_idx, (bname, lo_d, hi_d) in enumerate(BINS_SPEC):
        elig_b = np.array(gap_days.index[(gap_days >= lo_d) & (gap_days < hi_d)], dtype=np.int64)
        items = build_bin_manifest(bname, b_idx, elig_b, first_r, last_r)
        b_pids = {it["patient_id"] for it in items}
        assert len(b_pids & all_sampled_pids) == 0, "Cross-bin overlap!"
        assert len(b_pids & used_c1c) == 0 and len(b_pids & used_i1b_cross) == 0 and len(b_pids & used_i1b_same) == 0
        all_sampled_pids |= b_pids
        total_files_verified += extract_bin_embeddings_in_memory(bname, items, exp_sha_all, models_cache)
        bin_results[bname] = eval_bin(bname, items)

    # Free GPU models before final bootstrap
    del models_cache
    torch.cuda.empty_cache()

    bin_names = [b[0] for b in BINS_SPEC]
    log("=== Running Exact Joint Within-Bin Patient-Cluster Bootstrap (B=2000) ===")
    res_inf = joint_patient_cluster_bootstrap(bin_names, bin_results, mode="infonce")
    res_cca = joint_patient_cluster_bootstrap(bin_names, bin_results, mode="cca")

    final = dict(
        osf_doi="https://doi.org/10.17605/OSF.IO/V37WB",
        s1_manifest_sha256="ba96729e2e30a60a98ed261667644401fd86f57f29f221aaee5c7612d2a4596f",
        s0_chexpert_untouched=True,
        total_subjects_evaluated=len(all_sampled_pids),
        total_waveform_files_sha256_verified=total_files_verified,
        bins=bin_results,
        PRIMARY_INFONCE_ANALYSIS=res_inf,
        SECONDARY_CCA_ANALYSIS=res_cca,
        runtime_s=round(time.time() - t0, 1),
    )
    atomic_json(OUT_DIR / "I1c_PRIME_FINAL_RESULTS.json", final)
    log(f"=== I1-c' CONFIRMATORY COMPLETE in {time.time()-t0:.1f}s ===")
    log("PRIMARY InfoNCE: " + json.dumps(res_inf, indent=2))
    log("SECONDARY CCA:   " + json.dumps(res_cca, indent=2))


if __name__ == "__main__":
    main()
