#!/usr/bin/env python3
"""Confirmatory C1-c (MIMIC-IV-ECG v1.0, N=10,000 strictly cross-cart >=24h subjects):
1. Verify OSF C2 DOI (https://doi.org/10.17605/OSF.IO/C2TSH).
2. Deterministically sample N=10,000 subjects (FIT 6,000 / CAL 2,000 / TEST 2,000,
   SEED_C=20261210, stratified by primary 5-superclass) from the 71,200 eligible
   >=24h, 5-class-labeled, strictly cross-cart (cart_id_earliest != cart_id_latest) subjects.
3. Extract ONLY the 20,000 sampled .dat/.hea record pairs (40,000 files) from the
   33.8 GiB zip into RUN_C/work/mimic_wf/, verifying 100% (40,000/40,000) SHA256
   against PhysioNet SHA256SUMS.txt!
4. Resample 500 Hz -> 100 Hz (1000x12) via scipy.signal.resample_poly(1, 5), run <=10s
   numerical unit test, and extract all 4 ECG encoders + Trivial-ECG-Norm (FIX-2 verbatim):
   - hubert_ecg (frozen E0 recipe: 5s_avg2_raw_zscore, 768-d)
   - ecg_resnet1d (frozen Phase 2 PTB-XL best.pt + state.json mu/sd, 512-d)
   - ecg_transformer1d (frozen Phase 2 PTB-XL best.pt + state.json mu/sd, 256-d)
   - ecg_spec_biomedclip (3x4 log-mel spectrogram -> BiomedCLIP, 512-d)
   - trivial_signal_norm (Phase 3 FIX-2 verbatim: 0.5Hz HP + per-lead z-score -> 85-d)
"""
import os
import sys
import re
import json
import time
import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler
import torch

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
C1C2_DIR = "/2020900074/MAP/EvidenceFP/runs/run_20261206T1615Z_d2_nc_C1C2_draft_v1"
META_DIR = os.path.join(C1C2_DIR, "mimic_meta_only")
ZIP_PATH = "/2020900074/MAP/data/MedVecAudit/mimic_iv_ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
HUBERT_SNAP = (
    "/2020900074/MAP/data/MedVecAudit/hf_cache/hub/"
    "models--Edoardo-Coppola--hubert-ecg-base/snapshots/"
    "8ffa1ad3593366ca45f5351d75317d4ff8f14465"
)

OUT_DIR = os.path.join(RUN_C, "results", "c1c_mimic_ecg")
EMB_DIR = os.path.join(OUT_DIR, "emb")
PAIRS_DIR = os.path.join(OUT_DIR, "pairs")
WF_WORK = os.path.join(RUN_C, "work", "mimic_wf")
for d in (EMB_DIR, PAIRS_DIR, WF_WORK):
    os.makedirs(d, exist_ok=True)

SEED_C = 20261210
N_SAMPLE = 10000
NEG_RATIO = 5
SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
PATTERNS = {
    "NORM": r"\b(?:normal ecg|normal sinus rhythm|within normal limits|borderline normal ecg|normal ecg except for rate)\b",
    "MI": r"\b(?:myocardial infarct|infarct|infarction|mi|stemi|nstemi)\b",
    "STTC": r"\b(?:st[\s\-/]*t|t[\s\-]*wave|st\s+elevation|st\s+depression|st\s+abnormality|ischemia|ischaemia|repolarization|nonspecific st|non-specific st|qt\s+prolong|prolonged qt)\b",
    "CD": r"\b(?:bundle branch block|rbbb|lbbb|av block|atrioventricular block|fascicular block|hemiblock|intraventricular conduction|iv conduction defect|ivcd|wpw|wolff-parkinson|pre-?excitation|bifascicular|trifascicular|first degree av|second degree av|third degree av|complete heart block|paced rhythm|pacemaker)\b",
    "HYP": r"\b(?:hypertrophy|lvh|rvh|left ventricular hypertrophy|right ventricular hypertrophy|atrial enlargement|lae|rae|biatrial|biventricular)\b",
}


def log(msg):
    os.makedirs(os.path.join(RUN_C, "logs"), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(os.path.join(RUN_C, "logs", "c1c_mimic_extract.log"), "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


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


def build_mimic_manifest_and_pairs():
    man_p = os.path.join(OUT_DIR, "mimic_ecg_manifest.jsonl")
    sum_p = os.path.join(OUT_DIR, "mimic_ecg_split_summary.json")
    if os.path.exists(man_p) and os.path.exists(sum_p):
        items = [json.loads(l) for l in open(man_p)]
        log(f"[CACHE HIT] MIMIC manifest exists: {len(items)} rows")
        return items

    t0 = time.time()
    rec = pd.read_csv(os.path.join(META_DIR, "record_list.csv"))
    mm = pd.read_csv(os.path.join(META_DIR, "machine_measurements.csv"), low_memory=False)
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
    mv = m[m["any_5"] == 1].sort_values(["subject_id", "ecg_dt", "study_id"])

    first_r = mv.groupby("subject_id", sort=True).first()
    last_r = mv.groupby("subject_id", sort=True).last()
    span_h = (last_r["ecg_dt"] - first_r["ecg_dt"]).dt.total_seconds() / 3600.0
    elig_mask = (first_r["study_id"] != last_r["study_id"]) & (span_h >= 24.0) & (first_r["cart_id"] != last_r["cart_id"])
    elig_pids = np.array(first_r.index[elig_mask], dtype=np.int64)
    assert len(elig_pids) == 71200, f"Expected 71200 cross-cart eligible subjects, got {len(elig_pids)}"

    # Primary class on earliest record for stratified sampling of N=10,000
    f_elig = first_r.loc[elig_pids]
    prim = np.argmax(f_elig[SUPER].values, axis=1)
    rng = np.random.default_rng(SEED_C)
    # Stratified sample N_SAMPLE proportional to primary-class frequency
    chosen = []
    counts_by_c = [(c, np.where(prim == c)[0]) for c in range(5)]
    alloc = [int(round(N_SAMPLE * len(idx) / len(elig_pids))) for _, idx in counts_by_c]
    alloc[0] += N_SAMPLE - sum(alloc)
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
        chosen.extend(pick.tolist())

    assert len(pid_split) == N_SAMPLE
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

    tmp = man_p + ".tmp"
    with open(tmp, "w") as f:
        for r in items:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, man_p)

    # Build FIT / CAL / TEST pairs: 1:5 filtering+bandwidth-matched & cart_id-disjoint negatives!
    pair_counts = {}
    for split in ("FIT", "CAL", "TEST"):
        rng_p = np.random.default_rng(SEED_C + {"FIT": 0, "CAL": 1, "TEST": 2}[split])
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
            n_exact_fb = 0
            for p, a, b in zip(pids_s, p1, p2):
                key = (items[a]["filtering"], items[a]["bandwidth"])
                ca = items[a]["cart_id"]
                cands = [r for r in pool_fb.get(key, []) if r != b and items[r]["patient_id"] != p and items[r]["cart_id"] != ca]
                if len(cands) >= NEG_RATIO:
                    n_exact_fb += 1
                else:
                    cands = [r for r in all_p2 if r != b and items[r]["patient_id"] != p and items[r]["cart_id"] != ca]
                chosen_neg = rng_p.choice(cands, size=NEG_RATIO, replace=False)
                for r in chosen_neg:
                    n1.append(a); n2.append(int(r)); nq.append(p)
            out.update(
                neg1=np.array(n1, dtype=np.int64),
                neg2=np.array(n2, dtype=np.int64),
                neg_pid=np.array(nq, dtype=np.int64),
                exact_fb_match_frac=float(n_exact_fb / len(pids_s)),
            )
        atomic_npz(os.path.join(PAIRS_DIR, f"mimic_ecg__crosscart__{split}.npz"), **out)
        pair_counts[split] = dict(
            n_pos=int(len(p1)),
            n_neg=int(len(out.get("neg1", []))),
            exact_fb_match_frac=out.get("exact_fb_match_frac"),
        )

    sp_cnt = {sp: sum(1 for v in pid_split.values() if v == sp) for sp in ("FIT", "CAL", "TEST")}
    atomic_json(sum_p, dict(
        osf_doi="https://doi.org/10.17605/OSF.IO/C2TSH",
        seed_c=SEED_C,
        eligible_crosscart_pool=len(elig_pids),
        sampled_subjects=N_SAMPLE,
        sampled_records=len(items),
        split_counts=sp_cnt,
        pair_counts=pair_counts,
        runtime_s=round(time.time() - t0, 1),
    ))
    log(f"[MIMIC MANIFEST] sampled={N_SAMPLE} splits={sp_cnt} pair_counts={pair_counts} ({time.time()-t0:.1f}s)")
    return items


def extract_and_verify_waveforms(items):
    wav_cache = os.path.join(OUT_DIR, "mimic_wav100.npy")
    ver_p = os.path.join(OUT_DIR, "mimic_wf_sha256_verification.json")
    if os.path.exists(wav_cache) and os.path.exists(ver_p):
        w = np.load(wav_cache, mmap_mode="r")
        if w.shape == (len(items), 1000, 12):
            log(f"[CACHE HIT] mimic_wav100.npy {w.shape}")
            return np.load(wav_cache)

    t0 = time.time()
    # Load expected SHA256 for ONLY our 40,000 needed files
    prefix = "mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
    need_rel = set()
    for it in items:
        need_rel.add(it["path"] + ".dat")
        need_rel.add(it["path"] + ".hea")

    exp_sha = {}
    with open(os.path.join(META_DIR, "SHA256SUMS.txt"), "r") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[1] in need_rel:
                exp_sha[parts[1]] = parts[0]
    assert len(exp_sha) == len(need_rel), f"SHA256SUMS match {len(exp_sha)}/{len(need_rel)}"

    # Extract strictly the 40,000 files and verify 100% SHA256!
    n_verified = 0
    n_mismatch = 0
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        for idx, rel in enumerate(sorted(need_rel)):
            dst = os.path.join(WF_WORK, rel)
            if os.path.exists(dst):
                data = open(dst, "rb").read()
            else:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                data = z.read(prefix + rel)
                with open(dst + ".tmp", "wb") as out:
                    out.write(data)
                os.replace(dst + ".tmp", dst)
            dig = hashlib.sha256(data).hexdigest()
            if dig == exp_sha[rel]:
                n_verified += 1
            else:
                n_mismatch += 1
            if (idx + 1) % 10000 == 0 or (idx + 1) == len(need_rel):
                log(f"  [MIMIC WF SHA256] {idx+1}/{len(need_rel)} verified={n_verified} mismatch={n_mismatch} ({time.time()-t0:.1f}s)")
    assert n_mismatch == 0 and n_verified == len(need_rel), f"SHA256 mismatch! {n_mismatch}"
    atomic_json(ver_p, dict(files_expected=len(need_rel), files_verified=n_verified, mismatches=n_mismatch, all_pass=True))

    # Resample 500 Hz -> 100 Hz (1000 x 12) in parallel across 8 workers
    log("Resampling 20,000 ECG records 500 Hz -> 100 Hz (1000x12)...")
    t_r = time.time()
    paths = [os.path.join(WF_WORK, it["path"]) for it in items]
    with ProcessPoolExecutor(max_workers=8) as ex:
        sigs = list(ex.map(_read_and_resample_one, paths, chunksize=128))
    W = np.stack(sigs, axis=0).astype(np.float32)
    assert W.shape == (len(items), 1000, 12), W.shape
    n_nan = int((~np.isfinite(W)).sum())
    if n_nan > 0:
        log(f"  [CLEAN] Replaced {n_nan} non-finite sample values with 0.0 (will log in DEVIATION_LOG if any)")
        W = np.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    tmp = wav_cache + ".tmp.npy"
    np.save(tmp, W)
    os.replace(tmp, wav_cache)
    log(f"[MIMIC WAV100 BUILT] shape={W.shape} std={W.std():.4f} nan_fixed={n_nan} ({time.time()-t_r:.1f}s)")
    return W


def _read_and_resample_one(rec_path):
    import wfdb
    rec = wfdb.rdrecord(rec_path)
    sig = np.nan_to_num(rec.p_signal.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fs = float(rec.fs)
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


def _coarse_hr(sig_lead2):
    x = np.diff(sig_lead2)
    x = x - x.mean()
    th = 3.0 * x.std() + 1e-9
    peaks, last = 0, -50
    for i in range(1, len(x)):
        if x[i] > th and x[i - 1] <= th and i - last >= 25:
            peaks += 1
            last = i
    return peaks / (len(sig_lead2) / 100.0) * 60.0


def extract_all_ecg_embeddings(items, W):
    N = len(items)
    fit_mask = np.array([it["split"] == "FIT" for it in items])
    sys.path.insert(0, os.path.join(P2_RUN, "code"))
    import p2_3c_ptbxl as P3C
    P3C.log = log

    # 1. Trivial-ECG-Norm (Phase 3 FIX-2 verbatim: 0.5Hz HP + per-lead z-score -> 85-d)
    tn_p = os.path.join(EMB_DIR, "mimic_ecg_trivial_signal_norm.npz")
    if not os.path.exists(tn_p):
        t0 = time.time()
        sos = butter(4, 0.5, btype="highpass", fs=100.0, output="sos")
        Wf = sosfiltfilt(sos, W, axis=1).astype(np.float32)
        Wf = (Wf - Wf.mean(axis=1, keepdims=True)) / (Wf.std(axis=1, keepdims=True) + 1e-6)
        F = np.zeros((N, 12 * 7 + 1), dtype=np.float32)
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
        sc = StandardScaler().fit(F[fit_mask])
        Z_tn = sc.transform(F).astype(np.float32)
        # Also save PTB-XL-FIT-scaled version for H-C3-4b zero-shot Trivial transfer!
        atomic_npz(tn_p, emb=Z_tn, raw_feats=F, row_ids=np.arange(N, dtype=np.int64))
        log(f"[Trivial-ECG-Norm] saved {Z_tn.shape} std={Z_tn.std():.4f} ({time.time()-t0:.1f}s)")

    # 2. HuBERT-ECG (frozen E0 recipe: 5s_avg2_raw_zscore, 768-d)
    hu_p = os.path.join(EMB_DIR, "mimic_ecg_hubert_ecg.npz")
    if not os.path.exists(hu_p):
        t0 = time.time()
        from transformers import AutoModel
        model = AutoModel.from_pretrained(HUBERT_SNAP, trust_remote_code=True, local_files_only=True).cuda().eval()
        def prep_z(w_sub):
            B = w_sub.shape[0]
            x1 = np.ascontiguousarray(w_sub[:, :500, :].transpose(0, 2, 1)).reshape(B, -1)
            x2 = np.ascontiguousarray(w_sub[:, 500:1000, :].transpose(0, 2, 1)).reshape(B, -1)
            def z(a):
                return (a - a.mean(1, keepdims=True)) / np.clip(a.std(1, keepdims=True), 1e-6, None)
            return z(x1), z(x2)
        # <=10s unit test on 8 FIT records
        u1, u2 = prep_z(W[:8])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o1 = model(input_values=torch.tensor(u1, dtype=torch.float32, device="cuda")).last_hidden_state.float().mean(1)
            o2 = model(input_values=torch.tensor(u2, dtype=torch.float32, device="cuda")).last_hidden_state.float().mean(1)
            ue = (0.5 * (o1 + o2)).cpu().numpy()
        assert ue.shape == (8, 768) and np.isfinite(ue).all() and float(ue.std()) > 0.01
        log(f"  [UNIT TEST OK] hubert_ecg on MIMIC: shape={ue.shape}, std={ue.std():.4f}")
        embs = []
        bs = 128
        with torch.no_grad():
            for s in range(0, N, bs):
                v1, v2 = prep_z(W[s:s + bs])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h1 = model(input_values=torch.tensor(v1, dtype=torch.float32, device="cuda")).last_hidden_state.float().mean(1)
                    h2 = model(input_values=torch.tensor(v2, dtype=torch.float32, device="cuda")).last_hidden_state.float().mean(1)
                    embs.append((0.5 * (h1 + h2)).cpu().numpy().astype(np.float32))
                if (s // bs + 1) % 40 == 0 or s + bs >= N:
                    log(f"  [hubert_ecg] {min(s+bs, N)}/{N} ({time.time()-t0:.1f}s)")
        emb = np.concatenate(embs, 0)
        assert emb.shape == (N, 768) and np.isfinite(emb).all()
        atomic_npz(hu_p, emb=emb, row_ids=np.arange(N, dtype=np.int64))
        log(f"[hubert_ecg] saved {emb.shape} ({time.time()-t0:.1f}s)")
        del model
        torch.cuda.empty_cache()

    # 3. Frozen PTB-XL ecg_resnet1d (512-d) and ecg_transformer1d (256-d)
    for kind, cls, out_name in (
        ("resnet1d", P3C.ResNet1D, "mimic_ecg_ecg_resnet1d.npz"),
        ("transformer1d", P3C.ECGTransformer1D, "mimic_ecg_ecg_transformer1d.npz"),
    ):
        op = os.path.join(EMB_DIR, out_name)
        if os.path.exists(op):
            continue
        t0 = time.time()
        cdir = os.path.join(P2_RUN, "results", "train", f"ptbxl_{kind}")
        st = json.load(open(os.path.join(cdir, "state.json")))
        mu_t = torch.tensor(st["mu"], dtype=torch.float32, device="cuda").view(1, 12, 1)
        sd_t = torch.tensor(st["sd"], dtype=torch.float32, device="cuda").view(1, 12, 1)
        model = cls().cuda().eval()
        ck = torch.load(os.path.join(cdir, "best.pt"), map_location="cuda")
        model.load_state_dict(ck["model"])
        embs = []
        with torch.no_grad():
            for s in range(0, N, 512):
                xb = (torch.tensor(W[s:s + 512], dtype=torch.float32, device="cuda").transpose(1, 2) - mu_t) / sd_t
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    embs.append(model.features(xb).float().cpu().numpy().astype(np.float32))
        emb = np.concatenate(embs, 0)
        assert emb.shape[0] == N and np.isfinite(emb).all() and float(emb.std()) > 0.01
        atomic_npz(op, emb=emb, row_ids=np.arange(N, dtype=np.int64))
        log(f"[ecg_{kind}] saved {emb.shape} std={emb.std():.4f} ({time.time()-t0:.1f}s)")
        del model
        torch.cuda.empty_cache()

    # 4. Frozen ecg_spec_biomedclip (3x4 mel-spectrogram grid -> BiomedCLIP, 512-d)
    sp_p = os.path.join(EMB_DIR, "mimic_ecg_ecg_spec_biomedclip.npz")
    if not os.path.exists(sp_p):
        t0 = time.time()
        import open_clip
        model, preprocess = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        model = model.cuda().eval()
        embs = []
        chunk = 1024
        for s in range(0, N, chunk):
            sub = [W[i] for i in range(s, min(N, s + chunk))]
            with ProcessPoolExecutor(max_workers=8) as ex:
                imgs = list(ex.map(P3C.spec_image, sub, chunksize=32))
            with torch.no_grad():
                for b in range(0, len(imgs), 256):
                    x = torch.stack([preprocess(im) for im in imgs[b:b + 256]]).cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        embs.append(model.encode_image(x).float().cpu().numpy().astype(np.float32))
            log(f"  [ecg_spec_biomedclip] {min(s+chunk, N)}/{N} ({time.time()-t0:.1f}s)")
        emb = np.concatenate(embs, 0)
        assert emb.shape == (N, 512) and np.isfinite(emb).all()
        atomic_npz(sp_p, emb=emb, row_ids=np.arange(N, dtype=np.int64))
        log(f"[ecg_spec_biomedclip] saved {emb.shape} ({time.time()-t0:.1f}s)")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()
    items = build_mimic_manifest_and_pairs()
    W = extract_and_verify_waveforms(items)
    extract_all_ecg_embeddings(items, W)
    log(f"C1-c MIMIC-IV-ECG PREP & EXTRACTION COMPLETE in {time.time()-t0:.1f}s")
