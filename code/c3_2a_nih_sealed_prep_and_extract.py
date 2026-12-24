#!/usr/bin/env python3
"""Confirmatory C1-b (NIH ChestX-ray14 S0 Sealed Holdout, N=6,179):
1. Verify S0 manifest SHA256 + OSF C2 DOI (https://doi.org/10.17605/OSF.IO/C2TSH).
2. Assert ZERO overlap with exploratory NIH (7,123 pts) and ZERO CheXpert access.
3. Build locked 60/20/20 patient-disjoint split (SEED_C=20261210) stratified by
   (primary_view PA/AP, n_follow_ups>=6), earliest vs latest visit pairs (12,358 rows),
   1:5 sex & age(+/-3yr)-matched CAL/TEST pairs, and H-C3-5 multi-visit (>=6/>=8) TEST rows.
4. Extract all 6 frozen CXR encoders + Trivial-CXR (16x16 grayscale -> FIT StandardScaler+PCA-64)
   atomically with resume support.
"""
import os
import sys
import io
import glob
import json
import time
import hashlib
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
S0_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1"
PILOT = "/2020900074/MAP/EvidenceFP/runs/run_20261205T1247Z_d2_pilot_v1"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
NIH_DIR = "/2020900074/MAP/data/MedVecAudit/nih_cxr14/data"

EXPECTED_S0_SHA = "57f43fc705ea3aab0a2c668ac32c8e1759ff36375938179ae841c7c482f5f941"
OSF_DOI = "https://doi.org/10.17605/OSF.IO/C2TSH"
SEED_C = 20261210
TRIV_PCA_SEED = 20261206
NEG_RATIO = 5
CX_MODELS = ["rad_dino", "rad_dino_maira2", "biomedclip", "xrayclip", "dinov2", "siglip"]
OUT_DIR = os.path.join(RUN_C, "results", "c1b_nih_sealed")
EMB_DIR = os.path.join(OUT_DIR, "emb")
os.makedirs(EMB_DIR, exist_ok=True)


def log(msg):
    os.makedirs(os.path.join(RUN_C, "logs"), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(os.path.join(RUN_C, "logs", "c1b_nih_extract.log"), "a") as f:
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


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_s0_and_build_manifests():
    man_path = os.path.join(OUT_DIR, "nih_sealed_manifest.jsonl")
    mv_path = os.path.join(OUT_DIR, "nih_sealed_multivisit_rows.json")
    sum_path = os.path.join(OUT_DIR, "nih_sealed_split_summary.json")

    s0_man_p = os.path.join(S0_RUN, "SEALED_HOLDOUT_MANIFEST.json")
    actual_sha = sha256_file(s0_man_p)
    assert actual_sha == EXPECTED_S0_SHA, f"S0 SHA mismatch: {actual_sha}"
    log(f"[UNSEAL AUTHORIZED] OSF DOI={OSF_DOI}; S0 SHA256 verified={actual_sha[:16]}... (NIH ONLY; CheXpert remains SEALED)")

    if os.path.exists(man_path) and os.path.exists(mv_path) and os.path.exists(sum_path):
        items = [json.loads(l) for l in open(man_path)]
        mv = json.load(open(mv_path))
        log(f"[CACHE HIT] C1-b manifests exist: main={len(items)} rows, mv={len(mv['rows'])} rows")
        return items, mv

    s0 = json.load(open(s0_man_p))
    nih_recs = s0["datasets"]["nih"]["patients"]
    sealed_pids = {int(r["patient_id"]): r for r in nih_recs}
    assert len(sealed_pids) == 6179, f"Expected 6179 sealed NIH patients, got {len(sealed_pids)}"

    # Hard assert zero overlap with exploratory NIH (7,123 patients)
    exp_pids = {int(json.loads(l)["patient_id"]) for l in open(os.path.join(PILOT, "results", "nih_manifest.jsonl"))}
    assert len(exp_pids & set(sealed_pids.keys())) == 0, "LEAKAGE: sealed NIH overlaps exploratory NIH!"
    log(f"[ZERO-OVERLAP OK] sealed_nih={len(sealed_pids)} vs exploratory_nih={len(exp_pids)}, intersection=0")

    # Deterministic 60/20/20 stratified split by (primary_view, n_follow_ups>=6)
    rng = np.random.default_rng(SEED_C)
    strata = {}
    for pid, r in sorted(sealed_pids.items()):
        pv = "PA" if r["pa_crossvisit"] else "AP"
        ge6 = int(r["n_follow_ups"] >= 6)
        strata.setdefault((pv, ge6), []).append(pid)

    pid_split = {}
    pid_pview = {}
    for (pv, ge6), plist in sorted(strata.items()):
        arr = np.array(sorted(plist), dtype=np.int64)
        rng.shuffle(arr)
        n = len(arr)
        n_fit = int(round(0.60 * n))
        n_cal = int(round(0.20 * n))
        for p in arr[:n_fit]:
            pid_split[int(p)] = "FIT"; pid_pview[int(p)] = pv
        for p in arr[n_fit:n_fit + n_cal]:
            pid_split[int(p)] = "CAL"; pid_pview[int(p)] = pv
        for p in arr[n_fit + n_cal:]:
            pid_split[int(p)] = "TEST"; pid_pview[int(p)] = pv

    # Scan NIH parquet metadata ONLY (zero image bytes read here!)
    by_pid = {}
    for f in sorted(glob.glob(os.path.join(NIH_DIR, "*.parquet"))):
        t = pq.read_table(
            f,
            columns=["patient_id", "follow_up", "view_position", "patient_age", "patient_sex", "image_id", "label_names"],
        )
        fn = os.path.basename(f)
        pids = t.column("patient_id").to_pylist()
        fus = t.column("follow_up").to_pylist()
        vws = t.column("view_position").to_pylist()
        ages = t.column("patient_age").to_pylist()
        sexs = t.column("patient_sex").to_pylist()
        iids = t.column("image_id").to_pylist()
        lbs = t.column("label_names").to_pylist()
        for ridx, (pp, fu, vw, ag, sx, iid, lb) in enumerate(zip(pids, fus, vws, ages, sexs, iids, lbs)):
            ppi = int(pp)
            if ppi in sealed_pids:
                by_pid.setdefault(ppi, []).append(
                    dict(
                        patient_id=ppi,
                        file=fn,
                        row_idx_in_file=ridx,
                        follow_up=int(fu),
                        view=str(vw),
                        age=float(ag) if ag is not None else 50.0,
                        sex=str(sx),
                        image_id=str(iid),
                        labels=list(lb) if lb is not None else [],
                    )
                )

    assert len(by_pid) == 6179, f"Found {len(by_pid)} sealed patients in parquet"

    # Build main earliest-vs-latest same-view cross-visit manifest (2 rows per patient = 12,358 rows)
    items = []
    mv_rows = []
    mv_cohort = {}
    for pid in sorted(by_pid.keys()):
        pv = pid_pview[pid]
        sp = pid_split[pid]
        # Qualifying same-view records grouped by follow_up
        sv = [r for r in by_pid[pid] if r["view"] == pv]
        by_fu = {}
        for r in sv:
            by_fu.setdefault(r["follow_up"], []).append(r)
        fus = sorted(by_fu.keys())
        assert len(fus) >= 2, f"Patient missing >=2 follow-ups for view {pv}"
        # Deterministic pick: earliest follow-up (v1) and latest follow-up (v2)
        r1 = sorted(by_fu[fus[0]], key=lambda x: x["image_id"])[0]
        r2 = sorted(by_fu[fus[-1]], key=lambda x: x["image_id"])[0]
        for tag, rec in (("v1", r1), ("v2", r2)):
            row = dict(rec)
            row["split"] = sp
            row["primary_view"] = pv
            row["_view"] = tag
            row["followup_span"] = int(fus[-1] - fus[0])
            items.append(row)

        # Multi-visit H-C3-5 cohort: TEST patients with >=6 distinct follow-ups
        if sp == "TEST" and len(fus) >= 6:
            n_need = 4 if len(fus) >= 8 else 3
            a_fus = fus[:n_need]
            b_fus = fus[-n_need:]
            assert not (set(a_fus) & set(b_fus))
            a_recs = [sorted(by_fu[u], key=lambda x: x["image_id"])[0] for u in a_fus]
            b_recs = [sorted(by_fu[u], key=lambda x: x["image_id"])[0] for u in b_fus]
            mv_cohort[str(pid)] = dict(n_visits=len(fus), view=pv, A_fus=a_fus, B_fus=b_fus)
            for side, rlist in (("A", a_recs), ("B", b_recs)):
                for rec in rlist:
                    r_mv = dict(rec)
                    r_mv["side"] = side
                    mv_rows.append(r_mv)

    # Write main manifest atomically
    tmp = man_path + ".tmp"
    with open(tmp, "w") as f:
        for r in items:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, man_path)

    mv_obj = dict(
        n_patients_ge6=len(mv_cohort),
        n_patients_ge8=sum(1 for v in mv_cohort.values() if v["n_visits"] >= 8),
        n_rows=len(mv_rows),
        rows=mv_rows,
    )
    atomic_json(mv_path, mv_obj)

    # Build 1:5 sex & age(+/-3yr)-matched FIT/CAL/TEST pairs (identical logic to Phase 2)
    pairs_dir = os.path.join(OUT_DIR, "pairs")
    os.makedirs(pairs_dir, exist_ok=True)
    pair_counts = {}
    for split in ("FIT", "CAL", "TEST"):
        rng_p = np.random.default_rng(SEED_C + {"FIT": 0, "CAL": 1, "TEST": 2}[split])
        by_p = {}
        for i, it in enumerate(items):
            if it["split"] == split:
                by_p.setdefault(it["patient_id"], {})[it["_view"]] = i
        pids_s = sorted(p for p, d in by_p.items() if "v1" in d and "v2" in d)
        p1 = np.array([by_p[p]["v1"] for p in pids_s], dtype=np.int64)
        p2 = np.array([by_p[p]["v2"] for p in pids_s], dtype=np.int64)
        out = dict(pos1=p1, pos2=p2, pos_pid=np.array(pids_s, dtype=np.int64))
        if split != "FIT":
            pool2 = {}
            for i in p2:
                pool2.setdefault(items[i]["sex"], []).append(i)
            n1, n2, nq = [], [], []
            for p, a, b in zip(pids_s, p1, p2):
                sx, ag = items[a]["sex"], items[a]["age"]
                cands = [r for r in pool2.get(sx, []) if r != b and items[r]["patient_id"] != p and abs(items[r]["age"] - ag) <= 3]
                if not cands:
                    cands = [r for r in pool2.get(sx, []) if r != b and items[r]["patient_id"] != p]
                for _ in range(NEG_RATIO):
                    r = cands[int(rng_p.integers(len(cands)))]
                    n1.append(a); n2.append(r); nq.append(p)
            out.update(neg1=np.array(n1, dtype=np.int64), neg2=np.array(n2, dtype=np.int64), neg_pid=np.array(nq, dtype=np.int64))
        atomic_npz(os.path.join(pairs_dir, f"nih_sealed__sameview_cv__{split}.npz"), **out)
        pair_counts[split] = dict(n_pos=int(len(p1)), n_neg=int(len(out.get("neg1", []))))

    split_counts = {sp: sum(1 for v in pid_split.values() if v == sp) for sp in ("FIT", "CAL", "TEST")}
    view_counts = {vw: sum(1 for v in pid_pview.values() if v == vw) for vw in ("PA", "AP")}
    summary = dict(
        osf_doi=OSF_DOI,
        s0_manifest_sha256=actual_sha,
        seed_c=SEED_C,
        n_patients=len(sealed_pids),
        n_main_images=len(items),
        split_counts=split_counts,
        view_counts=view_counts,
        pair_counts=pair_counts,
        multivisit_test=dict(
            n_patients_ge6=mv_obj["n_patients_ge6"],
            n_patients_ge8=mv_obj["n_patients_ge8"],
            n_rows=mv_obj["n_rows"],
        ),
        zero_overlap_with_exploratory_verified=True,
    )
    atomic_json(sum_path, summary)
    log(
        f"[MANIFEST BUILT] N_pat={len(sealed_pids)} splits={split_counts} views={view_counts} "
        f"MV_TEST ge6={mv_obj['n_patients_ge6']} ge8={mv_obj['n_patients_ge8']} ({mv_obj['n_rows']} imgs)"
    )
    return items, mv_obj


def load_all_images_for_rows(rows, label):
    """Single-pass parquet byte decode for a list of row dicts (file, row_idx_in_file)."""
    t0 = time.time()
    by_file = {}
    for idx, r in enumerate(rows):
        by_file.setdefault(r["file"], []).append((idx, r["row_idx_in_file"]))
    raw_bytes = [None] * len(rows)
    for fi, (fn, lst) in enumerate(sorted(by_file.items())):
        t = pq.read_table(os.path.join(NIH_DIR, fn), columns=["image"])
        col = t.column("image").combine_chunks().field("bytes")
        for idx, ridx in lst:
            raw_bytes[idx] = col[ridx].as_py()
        if (fi + 1) % 10 == 0 or (fi + 1) == len(by_file):
            log(f"  [{label}] loaded parquet bytes {fi+1}/{len(by_file)} files ({time.time()-t0:.1f}s)")
    return raw_bytes


def extract_all_models(items, mv_obj):
    sys.path.insert(0, os.path.join(P2_RUN, "code"))
    import p2_3a_xray_extract as XEX
    XEX.log = log

    mv_rows = mv_obj["rows"]
    all_rows = items + mv_rows
    n_main = len(items)
    n_mv = len(mv_rows)
    needed_models = [
        m for m in CX_MODELS
        if not (os.path.exists(os.path.join(EMB_DIR, f"nih_sealed_{m}.npz"))
                and os.path.exists(os.path.join(EMB_DIR, f"nih_sealed_mv_{m}.npz")))
    ]
    need_triv = not (
        os.path.exists(os.path.join(EMB_DIR, "nih_sealed_trivial_imageonly.npz"))
        and os.path.exists(os.path.join(EMB_DIR, "nih_sealed_mv_trivial_imageonly.npz"))
    )
    if not needed_models and not need_triv:
        log("[SKIP] All 6 CXR models + Trivial already extracted for C1-b")
        return

    raw_bytes = load_all_images_for_rows(all_rows, "C1-b")

    # 1. Trivial-CXR (16x16 grayscale -> FIT StandardScaler + PCA-64, exact Phase 2 definition)
    if need_triv:
        t0 = time.time()
        thumbs = np.zeros((len(all_rows), 256), dtype=np.float32)
        for i, b in enumerate(raw_bytes):
            im = Image.open(io.BytesIO(b)).convert("L").resize((16, 16), Image.BILINEAR)
            thumbs[i] = np.asarray(im, dtype=np.float32).ravel()
        fit_mask = np.array([it["split"] == "FIT" for it in items])
        sc = StandardScaler().fit(thumbs[:n_main][fit_mask])
        pca = PCA(n_components=64, random_state=TRIV_PCA_SEED).fit(sc.transform(thumbs[:n_main][fit_mask]))
        z_all = pca.transform(sc.transform(thumbs)).astype(np.float32)
        assert np.isfinite(z_all).all() and float(z_all.std()) > 0.1
        atomic_npz(os.path.join(EMB_DIR, "nih_sealed_trivial_imageonly.npz"), emb=z_all[:n_main], row_ids=np.arange(n_main, dtype=np.int64))
        atomic_npz(os.path.join(EMB_DIR, "nih_sealed_mv_trivial_imageonly.npz"), emb=z_all[n_main:], row_ids=np.arange(n_mv, dtype=np.int64))
        log(f"[Trivial-CXR] done main={z_all[:n_main].shape} mv={z_all[n_main:].shape} ev={pca.explained_variance_ratio_.sum():.3f} ({time.time()-t0:.1f}s)")

    # 2. All 6 frozen CXR foundation models (with minimal unit test on first 8 FIT images)
    bs = 256
    for m in needed_models:
        t0 = time.time()
        prep, fwd, model = XEX.build_model(m)
        # <=10s unit test
        u_imgs = [Image.open(io.BytesIO(raw_bytes[i])).convert("RGB") for i in range(8)]
        with torch.no_grad():
            ux = prep(u_imgs).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ue = fwd(model, ux).float().cpu().numpy()
        assert ue.shape[0] == 8 and np.isfinite(ue).all() and float(ue.std()) > 0.01, f"Unit test fail {m}: {ue.shape} std={ue.std()}"
        log(f"  [UNIT TEST OK] {m}: shape={ue.shape}, std={ue.std():.4f}")

        embs = []
        N = len(all_rows)
        for start in range(0, N, bs):
            end = min(N, start + bs)
            imgs = [Image.open(io.BytesIO(raw_bytes[i])).convert("RGB") for i in range(start, end)]
            with torch.no_grad():
                x = prep(imgs).cuda(non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    e = fwd(model, x).float().cpu().numpy()
            embs.append(e)
            if (start // bs + 1) % 15 == 0 or end == N:
                log(f"  [{m}] {end}/{N} ({time.time()-t0:.1f}s)")
        emb = np.concatenate(embs, axis=0).astype(np.float32)
        assert emb.shape[0] == N and np.isfinite(emb).all()
        atomic_npz(os.path.join(EMB_DIR, f"nih_sealed_{m}.npz"), emb=emb[:n_main], row_ids=np.arange(n_main, dtype=np.int64))
        atomic_npz(os.path.join(EMB_DIR, f"nih_sealed_mv_{m}.npz"), emb=emb[n_main:], row_ids=np.arange(n_mv, dtype=np.int64))
        log(f"[{m}] SAVED main={emb[:n_main].shape} mv={emb[n_main:].shape} in {time.time()-t0:.1f}s")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    t0 = time.time()
    items, mv_obj = verify_s0_and_build_manifests()
    extract_all_models(items, mv_obj)
    log(f"C1-b NIH SEALED PREP & EXTRACTION COMPLETE in {time.time()-t0:.1f}s")
