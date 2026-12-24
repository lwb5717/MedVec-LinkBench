# Preregistration Deviation Log (OSF DOI: 10.17605/OSF.IO/C2TSH)

- **Run ID**: `run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1`
- **Protocol Reference**: `C2_OSF_PREREGISTRATION_FINAL.md`, Section 6.2 (Mandatory Deviation Handling Protocol)

---

## Deviation Entry #1 — Category 1: Verified Software / Implementation Defect (`C1-d` GRAPE Feature Extraction)

- **Logged UTC**: `2026-12-07T11:18:00Z`
- **Affected Cohort / Units**: `C1-d` GRAPE (`c3_1_grape_3tier.py` Tier 1 & Tier 2 RETFound/ResNet10t extraction ONLY).
- **Unaffected Units (Bitwise Identical)**: `C1-b` NIH Sealed (C3 & C4), `C1-c` MIMIC-IV-ECG (C3 & C4), and `C1-d` GRAPE `dinov2`, `biomedclip`, `pixel_16x16_*`, and random-init `resnet10t` embeddings remain 100% unchanged and bitwise identical.
- **Pre-Fix Archive Preserved**:
  - File: `results/c1d_grape/C3_GRAPE_3TIER_RESULTS_PREFIX_20261207.json`
  - SHA256: `d45d1d9a1776abbe828a8ee8ae22315fdde112aa93ce87284fe8e6d209fd83c0`
- **Root Causes Identified (2 Software Bugs)**:
  1. **ResNet10t baseline weight bug (`pretrained=False` instead of `pretrained=True`)**:
     - Engelmann et al. (*npj Digital Medicine* 9:159, 2026; public gist `justinengelmann/63d5ad32cad4b57bb31627ded9111093`) used an ImageNet-pretrained `resnet10t` (`timm.create_model("resnet10t", pretrained=True)`), `Resize((224, 224))`, ImageNet normalization (`mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]`), and `forward_features(x).mean(dim=(2,3))`.
     - Our initial `c3_1_grape_3tier.py` (line 187) erroneously set `pretrained=False` (random initialization, 3 seeds: image-level R@1 `0.224`, cross-device patient R@1 `0.048`).
     - **Fix**: Re-extracted `resnet10t(pretrained=True)` following Engelmann's exact gist protocol (image-level R@1 **`0.715`** raw cosine / **`0.704`** centered, R@10 `0.884`, AP `0.445`, cross-device patient R@1 **`0.479`**), while retaining the 3-seed random-init `resnet10t` as an additional control.
  2. **RETFound pooling-layer & normalization bug (`global_pool="token"` CLS extraction)**:
     - The HuggingFace `timm` mirror `bitfount/RETFound_MAE` ships with `"global_pool": "token"` and `mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]` in `config.json`. Calling `timm.create_model("hf-hub:bitfount/RETFound_MAE", pretrained=True, num_classes=0)(x)` therefore extracted the **unsupervised MAE CLS token `[:, 0]`** instead of official RETFound global average pooling over patch tokens (`x[:, 1:, :].mean(dim=1)` before the classification head with `224×224` ImageNet normalization; Zhou et al., *Nature* 2023; Nebbia et al., *npj Digital Medicine* 2025).
     - That defect artificially depressed RETFound on GRAPE to image-level R@1 `0.124` (and depressed ODIR-5K 8-class OvR linear-probe macro-AUC to `0.7639`).
     - **Fix**: Re-extracted RETFound using official `224×224` ImageNet normalization and patch-token global average pooling (reporting BOTH post-mean LayerNorm `retfound_patchnorm`: GRAPE raw-cos R@1 **`0.351`** / centered **`0.338`**, ODIR-5K probe **`0.7939`**, AND pre-LayerNorm `retfound_patchprenorm`: GRAPE raw-cos R@1 **`0.605`** / centered **`0.597`**, ODIR-5K probe **`0.8030`**). This restores positive-control alignment with Engelmann et al. Table 1 (`~38.9%`).
- **Fix Script**: `code/c3_1b_grape_fix_and_posctrl.py` (no change to any hypothesis, threshold, split, or other cohort).
- **Minimal Logical Diff (`c3_1_grape_3tier.py` -> `c3_1b_grape_fix_and_posctrl.py`)**:
  ```diff
  - m = timm.create_model("resnet10t", pretrained=False, num_classes=0).cuda().eval()
  + m = timm.create_model("resnet10t", pretrained=True).cuda().eval()
  + # Resize((224,224)) + ImageNet norm -> m.forward_features(x).mean(dim=(2, 3))
  - fwd(retfound, x)  # returned CLS token [:, 0] via timm default global_pool="token"
  + pm = xt[:, 1:, :].mean(dim=1)  # official RETFound MAE patch-token average pooling
  + feat_norm = m_rf.norm(pm)      # post-mean LayerNorm (and pre-norm pm reported alongside)
  ```
- **Impact on Conclusions (Full Transparency)**:
  1. The prior claim *"MAE-pretrained RETFound discards vascular identity (R@1=0.124)"* was an artifact of the CLS-token bug and is **permanently withdrawn**.
  2. Comparing against the corrected ImageNet-pretrained `ResNet10t` baseline (`img R@1 = 0.715` raw / `0.704` centered; `cross-device pat R@1 = 0.479`):
     - `BiomedCLIP` (`0.599`, cross-device `0.373`) and corrected `RETFound` (`0.338–0.605`, cross-device `0.067–0.086`) are **significantly WORSE** than tiny 5.4M-parameter ImageNet `ResNet10t` (`p <= 0.032`);
     - Generalist `DINOv2` (`0.739` centered / `0.725` raw, cross-device `0.495`) shows **no statistically significant advantage** over ImageNet `ResNet10t` (`dPatR1 = +3.51 pp`, 95% CI `[-2.21, +9.47]`, `p = 0.235`; cross-device `+1.66 pp`, 95% CI `[-5.92, +9.38]`, `p = 0.666`).
  3. Thus, `C1-d` GRAPE fully confirms Engelmann et al. (2026) across ALL tested medical and generalist foundation models on longitudinal fundus photography.

---

## Deviation Entry #2 — Category 4: External Governance Hold (`C1-a` CheXpert Sealed Holdout)

- **Status**: Active (explicitly pre-registered in C2 Section 2.2 & Section 6.2).
- **Disclosure**: `C1-a` CheXpert sealed holdout (`24,352` patients) remains 100% sealed and untouched pending written confirmation from Stanford AIMI (`aimicenter@stanford.edu`); `C1-b` NIH sealed holdout serves as the mandatory chest X-ray confirmatory floor.
