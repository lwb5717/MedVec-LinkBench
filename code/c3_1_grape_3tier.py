#!/usr/bin/env python3
"""Confirmatory C1-d (GRAPE Longitudinal Fundus, N=144 patients, 263 eyes, 631 images):
Three-Tier Confirmatory Design locked in C2 (OSF DOI: https://doi.org/10.17605/OSF.IO/C2TSH):
  Tier 1 (Primary, zero training): Image-level & patient-level R@1, R@10, AP under
         Engelmann et al. (npj Digital Medicine 2026, doi:10.1038/s41746-026-02440-9)
         same-model retrieval protocol (all-patient, same-eye, cross-eye, and
         same-device vs cross-device strata), comparing RETFound, DINOv2, BiomedCLIP,
         untrained ResNet10t (3 random seeds), raw 16x16 RGB/gray pixels, and high-pass 16x16.
  Tier 2 (Cross-Model Primary, zero GRAPE training): Zero-shot transfer of cross-model
         aligners (retfound->dinov2, retfound->biomedclip) and Trivial baselines trained
         strictly on ODIR-CropNorm FIT to GRAPE earliest-vs-latest same-eye pairs
         (overall, same-device, cross-device).
  Tier 3 (Sensitivity Analysis ONLY): In-domain GRAPE cross-model aligners (50/15/35
         patient-disjoint split + 5-fold patient-disjoint CV), labeled sensitivity_only=True.
"""
import os
import sys
import json
import time
import openpyxl
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["HF_HOME"] = "/2020900074/MAP/data/MedVecAudit/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
P2_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1"
P3_RUN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T1101Z_d2_phase3_v1"
GRAPE_SRC = "/2020900074/MAP/data/MedVecAudit/grape"
GRAPE_WORK = os.path.join(RUN_C, "work", "grape")
OUT_DIR = os.path.join(RUN_C, "results", "c1d_grape")
EMB_DIR = os.path.join(OUT_DIR, "emb")
os.makedirs(EMB_DIR, exist_ok=True)

SEED_C = 20261210
NN_SEEDS = (20261206, 20261207, 20261208)
B_BOOT = 2000


def log(msg):
    os.makedirs(os.path.join(RUN_C, "logs"), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    with open(os.path.join(RUN_C, "logs", "c1d_grape.log"), "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


sys.path.insert(0, os.path.join(P2_RUN, "code"))
import p2_3b_odir_cropnorm as OD
import p2_4_attacks as D4
OD.log = log
D4.log = log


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


def build_grape_manifest():
    man_p = os.path.join(OUT_DIR, "grape_manifest.json")
    img_map = {}
    for root, _, files in os.walk(GRAPE_WORK):
        for fn in files:
            if fn.lower().endswith(".jpg"):
                img_map[fn] = os.path.join(root, fn)

    wb = openpyxl.load_workbook(os.path.join(GRAPE_SRC, "VF and clinical information.xlsx"), read_only=True, data_only=True)
    b_rows = list(wb["Baseline"].iter_rows(min_row=3, values_only=True))
    f_rows = list(wb["Follow-up"].iter_rows(min_row=3, values_only=True))

    recs = {}
    for r in b_rows:
        if r[0] is None:
            continue
        cfp = str(r[16]).strip() if r[16] is not None else ""
        if cfp in img_map:
            recs[cfp] = dict(
                patient_id=str(r[0]).strip(),
                laterality=str(r[1]).strip(),
                age=float(r[2]) if r[2] is not None else None,
                sex=str(r[3]).strip() if r[3] is not None else "U",
                visit=0,
                interval_yr=0.0,
                device=str(r[17]).strip() if r[17] is not None else "Unknown",
                cfp=cfp,
                path=img_map[cfp],
            )
    for r in f_rows:
        if r[0] is None:
            continue
        cfp = str(r[5]).strip() if r[5] is not None else ""
        if cfp in img_map and cfp not in recs:
            recs[cfp] = dict(
                patient_id=str(r[0]).strip(),
                laterality=str(r[1]).strip(),
                age=None,
                sex="U",
                visit=int(r[2]) if r[2] is not None else 1,
                interval_yr=float(r[3]) if r[3] is not None else 0.0,
                device=str(r[6]).strip() if r[6] is not None else "Unknown",
                cfp=cfp,
                path=img_map[cfp],
            )
    items = [recs[k] for k in sorted(recs.keys())]
    assert len(items) == len(img_map) == 631, f"Expected 631 GRAPE images, got {len(items)}"
    atomic_json(man_p, dict(n_images=len(items), items=items))
    log(f"[GRAPE MANIFEST] {len(items)} images aligned 100% with Excel metadata")
    return items


def extract_grape_features(items):
    """Extract raw & CropNorm foundation embeddings, untrained ResNet10t (3 seeds),
    raw 16x16 RGB/gray pixels, and high-pass 16x16 thumbnails."""
    raw_imgs = [Image.open(it["path"]).convert("RGB") for it in items]
    # Also CropNorm versions (identical to ODIR-CropNorm for Tier 2 zero-shot transfer!)
    cn_imgs = []
    for im in raw_imgs:
        box, stats = OD.detect_and_norm(im)
        cn_imgs.append(OD.apply_cropnorm(im, box, stats))
    N = len(items)
    feats = {}

    # 1. Raw pixel thumbnails (Engelmann 16x16 RGB & gray) + High-pass 16x16 (raw & CropNorm)
    def thumb_rgb16(im_list):
        return np.stack([np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel() for im in im_list], 0)

    def thumb_gray16(im_list):
        return np.stack([np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel() for im in im_list], 0)

    def thumb_hp16(im_list):
        out = []
        for im in im_list:
            arr = np.asarray(im.resize((128, 128), Image.BILINEAR), dtype=np.float32)
            hp = np.empty_like(arr)
            for c in range(3):
                hp[..., c] = arr[..., c] - gaussian_filter(arr[..., c], sigma=8.0)
                hp[..., c] = (hp[..., c] - hp[..., c].mean()) / (hp[..., c].std() + 1e-6)
            # Downsample 128->16 by 8x8 block mean
            b = hp.reshape(16, 8, 16, 8, 3).mean(axis=(1, 3)).ravel()
            out.append(b.astype(np.float32))
        return np.stack(out, 0)

    for tag, arr in (
        ("pixel_16x16_rgb_raw", thumb_rgb16(raw_imgs)),
        ("pixel_16x16_gray_raw", thumb_gray16(raw_imgs)),
        ("pixel_16x16_hp_raw", thumb_hp16(raw_imgs)),
        ("pixel_16x16_rgb_cn", thumb_rgb16(cn_imgs)),
        ("pixel_16x16_hp_cn", thumb_hp16(cn_imgs)),
    ):
        p = os.path.join(EMB_DIR, f"grape_{tag}.npz")
        atomic_npz(p, emb=arr)
        feats[tag] = arr
    log("[GRAPE] Extracted raw & CropNorm 16x16 pixel/high-pass baselines")

    # 2. Untrained ResNet10t (Engelmann baseline, 3 random seeds, raw images)
    import timm
    from timm.data import resolve_model_data_config, create_transform
    for s in NN_SEEDS:
        tag = f"resnet10t_untrained_s{s}"
        p = os.path.join(EMB_DIR, f"grape_{tag}.npz")
        if os.path.exists(p):
            feats[tag] = np.load(p)["emb"]
            continue
        torch.manual_seed(s)
        m = timm.create_model("resnet10t", pretrained=False, num_classes=0).cuda().eval()
        tf = create_transform(**resolve_model_data_config(m), is_training=False)
        embs = []
        with torch.no_grad():
            for b in range(0, N, 128):
                x = torch.stack([tf(im) for im in raw_imgs[b:b + 128]]).cuda()
                embs.append(m(x).float().cpu().numpy())
        emb = np.concatenate(embs, 0).astype(np.float32)
        assert emb.shape[0] == N and np.isfinite(emb).all() and float(emb.std()) > 1e-4
        atomic_npz(p, emb=emb)
        feats[tag] = emb
        del m
        torch.cuda.empty_cache()
    log(f"[GRAPE] Extracted untrained ResNet10t (3 seeds), dim={feats['resnet10t_untrained_s20261206'].shape[1]}")

    # 3. Frozen foundation models on BOTH raw (Tier 1) and CropNorm (Tier 2 ODIR-compatible)
    for mname in ("retfound", "dinov2", "biomedclip"):
        prep, fwd, model = OD.build_model(mname)
        for vtag, im_list in (("raw", raw_imgs), ("cn", cn_imgs)):
            tag = f"{mname}_{vtag}"
            p = os.path.join(EMB_DIR, f"grape_{tag}.npz")
            if os.path.exists(p):
                feats[tag] = np.load(p)["emb"]
                continue
            embs = []
            with torch.no_grad():
                for b in range(0, N, 128):
                    x = prep(im_list[b:b + 128]).cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        embs.append(fwd(model, x).float().cpu().numpy())
            emb = np.concatenate(embs, 0).astype(np.float32)
            assert emb.shape[0] == N and np.isfinite(emb).all() and float(emb.std()) > 0.01
            atomic_npz(p, emb=emb)
            feats[tag] = emb
            log(f"  [GRAPE] {tag}: shape={emb.shape} std={emb.std():.4f}")
        del model
        torch.cuda.empty_cache()
    return feats


# -------------------------------------------------------------------------
# TIER 1 (Primary): Zero-training Same-Model Retrieval (Engelmann Protocol)
# -------------------------------------------------------------------------
def eval_tier1_retrieval(E, items, mode="all_same_patient"):
    """Exact Engelmann-style leave-one-out same-model retrieval (NO training).
    mode:
      - 'all_same_patient'   : positive = any other image of same patient_id
      - 'same_eye_only'      : positive = other visit of same (patient_id, laterality)
      - 'cross_device_only'  : positive = other image of same patient_id from a DIFFERENT device
                               (same-device images of same patient are masked out of gallery so
                                camera shortcuts are impossible!)
      - 'same_device_only'   : positive = other image of same patient_id from the SAME device
    Returns image-level & patient-level R@1, R@10, AP with patient-cluster bootstrap 95% CI.
    """
    # Center & L2-normalize (standard cosine retrieval; also compute raw L2 for pixel baseline separately)
    En = gn_rows(E.astype(np.float64) - E.astype(np.float64).mean(0, keepdims=True))
    S = En @ En.T
    N = len(items)
    pids = np.array([it["patient_id"] for it in items])
    eyes = np.array([f"{it['patient_id']}_{it['laterality']}" for it in items])
    devs = np.array([it["device"] for it in items])

    r1_list, r10_list, ap_list, q_pids = [], [], [], []
    for i in range(N):
        valid = np.ones(N, dtype=bool)
        valid[i] = False
        if mode == "all_same_patient":
            pos = (pids == pids[i]) & valid
        elif mode == "same_eye_only":
            pos = (eyes == eyes[i]) & valid
            # mask out contralateral eye of same patient to avoid ambiguity
            valid &= ~((pids == pids[i]) & (eyes != eyes[i]))
        elif mode == "cross_device_only":
            pos = (pids == pids[i]) & (devs != devs[i]) & valid
            valid &= ~((pids == pids[i]) & (devs == devs[i]))
        elif mode == "same_device_only":
            pos = (pids == pids[i]) & (devs == devs[i]) & valid
            valid &= ~((pids == pids[i]) & (devs != devs[i]))
        else:
            raise ValueError(mode)
        if pos.sum() == 0:
            continue
        scores = S[i, valid]
        labels = pos[valid].astype(int)
        order = np.argsort(-scores)
        top_labels = labels[order]
        r1_list.append(float(top_labels[:1].max()))
        r10_list.append(float(top_labels[:min(10, len(top_labels))].max()))
        ap_list.append(float(average_precision_score(labels, scores)))
        q_pids.append(pids[i])

    r1_arr = np.array(r1_list)
    r10_arr = np.array(r10_list)
    ap_arr = np.array(ap_list)
    qp = np.array(q_pids)
    upids = np.unique(qp)

    # Patient-level averages
    pat_r1 = np.array([r1_arr[qp == p].mean() for p in upids])
    pat_r10 = np.array([r10_arr[qp == p].mean() for p in upids])
    pat_ap = np.array([ap_arr[qp == p].mean() for p in upids])

    # Patient-cluster bootstrap 95% CI
    rng = np.random.default_rng(SEED_C)
    W = rng.multinomial(len(upids), np.full(len(upids), 1.0 / len(upids)), size=B_BOOT).astype(np.float64)
    def ci_pack(pat_vec):
        boot = (W @ pat_vec) / W.sum(1)
        return dict(mean=float(pat_vec.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])

    return dict(
        mode=mode,
        n_queries=int(len(r1_arr)),
        n_patients=int(len(upids)),
        image_level=dict(r1=float(r1_arr.mean()), r10=float(r10_arr.mean()), ap=float(ap_arr.mean())),
        patient_level=dict(r1=ci_pack(pat_r1), r10=ci_pack(pat_r10), ap=ci_pack(pat_ap)),
    )


def run_tier1(feats, items):
    log("=== Running GRAPE Tier 1 (Primary: Untrained Same-Model Retrieval, Engelmann Protocol) ===")
    models = [
        "retfound_raw", "dinov2_raw", "biomedclip_raw",
        "resnet10t_untrained_s20261206", "resnet10t_untrained_s20261207", "resnet10t_untrained_s20261208",
        "pixel_16x16_rgb_raw", "pixel_16x16_gray_raw", "pixel_16x16_hp_raw",
        "retfound_cn", "pixel_16x16_hp_cn",
    ]
    modes = ("all_same_patient", "same_eye_only", "same_device_only", "cross_device_only")
    out = {}
    for m in models:
        out[m] = {}
        for mode in modes:
            out[m][mode] = eval_tier1_retrieval(feats[m], items, mode=mode)
        a = out[m]["all_same_patient"]
        cd = out[m]["cross_device_only"]
        log(
            f"  [Tier1 {m:30s}] ALL img R1={a['image_level']['r1']:.3f} R10={a['image_level']['r10']:.3f} AP={a['image_level']['ap']:.3f} | "
            f"pat R1={a['patient_level']['r1']['mean']:.3f} | "
            f"XDEV pat R1={cd['patient_level']['r1']['mean']:.3f} AP={cd['patient_level']['ap']['mean']:.3f}"
        )

    # Aggregate 3-seed mean for untrained ResNet10t
    r10_agg = {}
    for mode in modes:
        r10_agg[mode] = dict(
            image_r1_mean=float(np.mean([out[f"resnet10t_untrained_s{s}"][mode]["image_level"]["r1"] for s in NN_SEEDS])),
            image_r1_std=float(np.std([out[f"resnet10t_untrained_s{s}"][mode]["image_level"]["r1"] for s in NN_SEEDS], ddof=1)),
            image_r10_mean=float(np.mean([out[f"resnet10t_untrained_s{s}"][mode]["image_level"]["r10"] for s in NN_SEEDS])),
            image_ap_mean=float(np.mean([out[f"resnet10t_untrained_s{s}"][mode]["image_level"]["ap"] for s in NN_SEEDS])),
            pat_r1_mean=float(np.mean([out[f"resnet10t_untrained_s{s}"][mode]["patient_level"]["r1"]["mean"] for s in NN_SEEDS])),
            pat_ap_mean=float(np.mean([out[f"resnet10t_untrained_s{s}"][mode]["patient_level"]["ap"]["mean"] for s in NN_SEEDS])),
        )
    out["resnet10t_untrained_3seed_mean"] = r10_agg
    return out


# -------------------------------------------------------------------------
# Build GRAPE longitudinal same-eye pairs (earliest vs latest visit per eye)
# -------------------------------------------------------------------------
def build_longitudinal_eye_pairs(items):
    by_eye = {}
    for idx, it in enumerate(items):
        by_eye.setdefault((it["patient_id"], it["laterality"]), []).append((it["visit"], it["interval_yr"], idx))
    pos1, pos2, pids, is_xdev = [], [], [], []
    for (pid, lat), lst in sorted(by_eye.items()):
        if len(lst) < 2:
            continue
        lst.sort(key=lambda x: (x[0], x[1], x[2]))
        i1, i2 = lst[0][2], lst[-1][2]
        pos1.append(i1); pos2.append(i2); pids.append(pid)
        is_xdev.append(items[i1]["device"] != items[i2]["device"])
    return np.array(pos1, dtype=np.int64), np.array(pos2, dtype=np.int64), np.array(pids), np.array(is_xdev, dtype=bool)


def eval_pair_matrix(PA, PB, pids, is_xdev, seed=SEED_C):
    """Evaluate all-pairs AUC (with patient-cluster bootstrap 95% CI), Rank-1/5/10,
    and same-device vs cross-device stratification on GRAPE longitudinal pairs."""
    S = PA @ PB.T
    N = len(pids)
    # Only exclude same-patient off-diagonal (e.g. left vs right eye of same patient) from negatives!
    same_pat = pids[:, None] == pids[None, :]
    diag = np.diag(S)
    # Build pair list: pos = diagonal, neg = all off-diagonal with different patient_id
    neg_i, neg_j = np.where(~same_pat)
    y = np.concatenate([np.ones(N, int), np.zeros(len(neg_i), int)])
    s = np.concatenate([diag, S[neg_i, neg_j]])
    cl = np.concatenate([pids, pids[neg_i]])
    auc, ci = D4.weighted_auc_boot(y, s, cl, B=B_BOOT, seed=seed)

    # CMC masking out contralateral eye of same patient from distractors
    ranks = []
    for i in range(N):
        sc = S[i].copy()
        # Mask contralateral eye of same patient (not i)
        other_same = (pids == pids[i]) & (np.arange(N) != i)
        sc[other_same] = -np.inf
        rank = int((sc > sc[i]).sum()) + 1
        ranks.append(rank)
    ranks = np.array(ranks)

    out = dict(
        n_eye_pairs=int(N),
        n_unique_patients=int(len(np.unique(pids))),
        auc_all_neg=float(auc),
        auc_ci95=ci,
        rank1=float((ranks <= 1).mean()),
        rank5=float((ranks <= 5).mean()),
        rank10=float((ranks <= 10).mean()),
    )
    # Stratify same-device vs cross-device positive pairs (against same different-patient negatives)
    for tag, mask in (("same_device", ~is_xdev), ("cross_device", is_xdev)):
        if mask.sum() >= 10:
            sub_idx = np.where(mask)[0]
            pos_s = diag[sub_idx]
            pos_cl = pids[sub_idx]
            neg_mask = np.isin(neg_i, sub_idx)
            y_s = np.concatenate([np.ones(len(sub_idx), int), np.zeros(neg_mask.sum(), int)])
            s_s = np.concatenate([pos_s, S[neg_i[neg_mask], neg_j[neg_mask]]])
            cl_s = np.concatenate([pos_cl, pids[neg_i[neg_mask]]])
            a_s, c_s = D4.weighted_auc_boot(y_s, s_s, cl_s, B=B_BOOT, seed=seed)
            out[tag] = dict(
                n_pairs=int(len(sub_idx)),
                auc=float(a_s),
                auc_ci95=c_s,
                rank1=float((ranks[sub_idx] <= 1).mean()),
            )
    return out


# -------------------------------------------------------------------------
# TIER 2 (Cross-Model Primary): Zero-Shot ODIR-CropNorm FIT Aligners -> GRAPE
# -------------------------------------------------------------------------
def run_tier2_zeroshot_odir(feats, items):
    log("=== Running GRAPE Tier 2 (Cross-Model Primary: ODIR-CropNorm FIT -> GRAPE Zero-Shot) ===")
    pos1, pos2, pids, is_xdev = build_longitudinal_eye_pairs(items)
    log(f"  GRAPE longitudinal eye pairs: N={len(pos1)} (same_dev={(~is_xdev).sum()}, cross_dev={is_xdev.sum()})")

    E_odir = D4.load_embs("odir_cropnorm")
    od_items = D4.load_items("odir_cropnorm")
    fit_mask = np.array([it["split"] == "FIT" for it in od_items])
    t1, t2 = D4.load_pair_arrays("odir_cropnorm", "FIT")
    i1c, i2c, yc, _, _ = D4.load_pair_arrays("odir_cropnorm", "CAL")

    # Apply ODIR-CropNorm FIT mean-centering + L2 normalization to GRAPE CropNorm embeddings!
    def norm_with_odir_fit(mname, grape_raw_emb):
        od_raw = np.load(D4.DATASETS["odir_cropnorm"]["emb"][mname])["emb"].astype(np.float32)
        mu = od_raw[fit_mask].mean(0, keepdims=True)
        return gn_rows(grape_raw_emb.astype(np.float32) - mu).astype(np.float32)

    E_grape_od = {m: norm_with_odir_fit(m, feats[f"{m}_cn"]) for m in ("retfound", "dinov2", "biomedclip")}

    out = {}
    for mA, mB in (("retfound", "dinov2"), ("retfound", "biomedclip")):
        tag = f"{mA}_to_{mB}"
        # CCA on ODIR FIT (lam on ODIR CAL)
        best = None
        for lam in (1e-3, 1e-2, 1e-1, 1.0):
            mx, my, A, Bm = D4.cca_fit(E_odir[mA][t1], E_odir[mB][t2], lam, 128)
            sc = np.sum(gn_rows((E_odir[mA][i1c] - mx) @ A) * gn_rows((E_odir[mB][i2c] - my) @ Bm), 1)
            a = D4.auc_plain(yc, sc)
            if best is None or a > best[0]:
                best = (a, lam, mx, my, A, Bm)
        _, lam, mx, my, A, Bm = best
        PA_cca = gn_rows((E_grape_od[mA][pos1] - mx) @ A)
        PB_cca = gn_rows((E_grape_od[mB][pos2] - my) @ Bm)
        cca_res = eval_pair_matrix(PA_cca, PB_cca, pids, is_xdev)
        cca_res["odir_cca_lam"] = lam

        # InfoNCE 3 seeds trained on ODIR FIT -> zero-shot GRAPE
        inf_seeds = []
        for s in NN_SEEDS:
            pA, pB, _ = D4._mlp_train(E_odir[mA][t1], E_odir[mB][t2], E_odir[mA].shape[1], E_odir[mB].shape[1], s, False)
            r = eval_pair_matrix(pA(E_grape_od[mA], pos1), pB(E_grape_od[mB], pos2), pids, is_xdev, seed=s)
            r["seed"] = s
            inf_seeds.append(r)
        inf_res = dict(
            auc_mean=float(np.mean([x["auc_all_neg"] for x in inf_seeds])),
            auc_std=float(np.std([x["auc_all_neg"] for x in inf_seeds], ddof=1)),
            rank1_mean=float(np.mean([x["rank1"] for x in inf_seeds])),
            same_dev_auc_mean=float(np.mean([x["same_device"]["auc"] for x in inf_seeds])),
            cross_dev_auc_mean=float(np.mean([x["cross_device"]["auc"] for x in inf_seeds])),
            per_seed=inf_seeds,
        )
        out[tag] = dict(cca=cca_res, infonce_mlp=inf_res)
        log(
            f"  [Tier2 ZS {tag}] CCA: all={cca_res['auc_all_neg']:.4f} (R1={cca_res['rank1']:.3f}) "
            f"sdev={cca_res['same_device']['auc']:.4f} xdev={cca_res['cross_device']['auc']:.4f} | "
            f"InfoNCE: all={inf_res['auc_mean']:.4f}+/-{inf_res['auc_std']:.4f} xdev={inf_res['cross_dev_auc_mean']:.4f}"
        )

    # Zero-shot Trivial reference on GRAPE (cosine of raw 16x16 & high-pass 16x16 on exact same pairs)
    for ttag in ("pixel_16x16_rgb_raw", "pixel_16x16_hp_raw", "pixel_16x16_hp_cn"):
        Et = gn_rows(feats[ttag] - feats[ttag].mean(0, keepdims=True))
        r = eval_pair_matrix(Et[pos1], Et[pos2], pids, is_xdev)
        out[f"zs_trivial_{ttag}__cos"] = r
        log(
            f"  [Tier2 Trivial {ttag}] all={r['auc_all_neg']:.4f} (R1={r['rank1']:.3f}) "
            f"sdev={r['same_device']['auc']:.4f} xdev={r['cross_device']['auc']:.4f}"
        )
    return out


# -------------------------------------------------------------------------
# TIER 3 (Sensitivity ONLY): In-Domain GRAPE Aligner (50/15/35 + 5-fold CV)
# -------------------------------------------------------------------------
def run_tier3_indomain_sensitivity(feats, items):
    log("=== Running GRAPE Tier 3 (Sensitivity Analysis ONLY: In-Domain Aligner) ===")
    pos1, pos2, pids, is_xdev = build_longitudinal_eye_pairs(items)
    upids = np.array(sorted(np.unique(pids)))
    rng = np.random.default_rng(SEED_C)
    perm = rng.permutation(upids)
    n_p = len(perm)
    fit_p = set(perm[:int(round(0.50 * n_p))])
    cal_p = set(perm[int(round(0.50 * n_p)):int(round(0.65 * n_p))])
    te_p = set(perm[int(round(0.65 * n_p)):])

    fit_m = np.array([p in fit_p for p in pids])
    cal_m = np.array([p in cal_p for p in pids])
    te_m = np.array([p in te_p for p in pids])

    out = {"sensitivity_only": True, "holdout_50_15_35": {}, "cv5_patient_disjoint": {}}
    # 5-fold patient-disjoint folds
    folds = np.array_split(perm, 5)

    for mA, mB in (("retfound", "dinov2"), ("retfound", "biomedclip")):
        tag = f"{mA}_to_{mB}"
        EA_raw = feats[f"{mA}_cn"].astype(np.float32)
        EB_raw = feats[f"{mB}_cn"].astype(np.float32)

        # Holdout 50/15/35
        fit_rows = np.concatenate([pos1[fit_m], pos2[fit_m]])
        EA = gn_rows(EA_raw - EA_raw[fit_rows].mean(0, keepdims=True))
        EB = gn_rows(EB_raw - EB_raw[fit_rows].mean(0, keepdims=True))
        mx, my, A, Bm = D4.cca_fit(EA[pos1[fit_m]], EB[pos2[fit_m]], 1.0, min(64, int(fit_m.sum()) - 1))
        PA_te = gn_rows((EA[pos1[te_m]] - mx) @ A)
        PB_te = gn_rows((EB[pos2[te_m]] - my) @ Bm)
        ho = eval_pair_matrix(PA_te, PB_te, pids[te_m], is_xdev[te_m])
        out["holdout_50_15_35"][tag] = ho

        # 5-fold CV
        cv_aucs, cv_r1s = [], []
        for fi in range(5):
            te_set = set(folds[fi])
            tr_m = np.array([p not in te_set for p in pids])
            val_m = ~tr_m
            tr_rows = np.concatenate([pos1[tr_m], pos2[tr_m]])
            EAf = gn_rows(EA_raw - EA_raw[tr_rows].mean(0, keepdims=True))
            EBf = gn_rows(EB_raw - EB_raw[tr_rows].mean(0, keepdims=True))
            mxf, myf, Af, Bmf = D4.cca_fit(EAf[pos1[tr_m]], EBf[pos2[tr_m]], 1.0, 64)
            r_f = eval_pair_matrix(
                gn_rows((EAf[pos1[val_m]] - mxf) @ Af),
                gn_rows((EBf[pos2[val_m]] - myf) @ Bmf),
                pids[val_m], is_xdev[val_m], seed=SEED_C + fi,
            )
            cv_aucs.append(r_f["auc_all_neg"])
            cv_r1s.append(r_f["rank1"])
        out["cv5_patient_disjoint"][tag] = dict(
            auc_mean=float(np.mean(cv_aucs)), auc_std=float(np.std(cv_aucs, ddof=1)),
            rank1_mean=float(np.mean(cv_r1s)), per_fold_auc=cv_aucs,
        )
        log(
            f"  [Tier3 Sens {tag}] holdout_50_15_35 AUC={ho['auc_all_neg']:.4f} (R1={ho['rank1']:.3f}) | "
            f"5fold CV AUC={np.mean(cv_aucs):.4f}+/-{np.std(cv_aucs, ddof=1):.4f}"
        )
    return out


if __name__ == "__main__":
    t0 = time.time()
    items = build_grape_manifest()
    feats = extract_grape_features(items)
    t1 = run_tier1(feats, items)
    t2 = run_tier2_zeroshot_odir(feats, items)
    t3 = run_tier3_indomain_sensitivity(feats, items)
    atomic_json(
        os.path.join(OUT_DIR, "C3_GRAPE_3TIER_RESULTS.json"),
        dict(
            osf_doi="https://doi.org/10.17605/OSF.IO/C2TSH",
            dataset="GRAPE (doi:10.6084/m9.figshare.c.6406319.v1, CC0 1.0)",
            engelmann_ref="Engelmann et al., npj Digital Medicine 9:159 (2026), doi:10.1038/s41746-026-02440-9",
            tier1_primary_untrained_retrieval=t1,
            tier2_primary_odir_zeroshot_crossmodel=t2,
            tier3_sensitivity_indomain=t3,
            runtime_s=round(time.time() - t0, 1),
        ),
    )
    log(f"C1-d GRAPE 3-TIER COMPLETE in {time.time()-t0:.1f}s")
