#!/usr/bin/env python3
"""Track I2r PI adjudication: write the 153 screening disagreements to a final
adjudication CSV. Adjudication = independent third-party semantic re-read of
title+abstract against the LOCKED eligibility criteria (PREREGISTER.md §3), NOT
majority vote. Deterministic; asserts full coverage of the disagreement set.
"""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

I2R_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I2r_v1")
DIS = I2R_DIR / "I2_SCREENING_DISAGREEMENTS.csv"

# cand_id -> (decision, reason_code, rationale)
# INCLUDE = reports quantitative patient re-identification / verification / cross-record
#          linkage measurement (EER / Rank-k / identity accuracy / re-id risk).
# EX-2 = privacy/de-id/DP/FL/synthesis measured ONLY via epsilon, membership inference,
#        reconstruction quality, downstream utility, encryption strength, or attribute/liveness.
# EX-1 = modality is not a medical image or physiological signal (ECG/EEG/PPG).
# EX-3 = non-primary (review/chapter/editorial/dataset-only).
# EX-5 = duplicate/superseded preprint.
ADJ = {
    # ---- batch 0 ----
    "C0022": ("EXCLUDE", "EX-2", "de-id (redaction+inpainting) measured via residual PHI/redaction success + image/task quality; no patient re-id/verification metric"),
    "C0041": ("EXCLUDE", "EX-2", "FL attacks measured via membership inference (AUC) + gradient leakage (SSIM/PSNR) + poisoning; EX-2 (no patient re-id/linkage)"),
    "C0086": ("EXCLUDE", "EX-2", "multimodal medical data generation benchmarked on realism (Visual Turing Test); no de-id/re-id"),
    "C0110": ("EXCLUDE", "EX-2", "defacing evaluated via Dice/HD95 segmentation utility; no re-id metric"),
    "C0124": ("INCLUDE", "PASS_TA", "HE+Fuzzy-Vault cancelable biometric cryptosystem reports EER (verification); EDGE - confirm biometric subject (access-control vs patient) at full text"),
    "C0134": ("EXCLUDE", "EX-2", "histopathology generative foundation model evaluated on downstream utility; no re-id"),
    "C0170": ("EXCLUDE", "EX-2", "panoramic X-ray StyleGAN synthesis; anonymization only 'could be applied', no re-id"),
    "C0215": ("EXCLUDE", "EX-2", "synthetic COVID CXR as anonymization tool; evaluated on detection utility only"),
    "C0222": ("EXCLUDE", "EX-2", "ECG privacy-preserving compressive analysis via mutual information + classification accuracy; no identity re-id"),
    "C0231": ("EXCLUDE", "EX-2", "memorisation bias measured via diagnostic sensitivity/specificity; not re-id risk"),
    "C0233": ("EXCLUDE", "EX-2", "multimodal PHI sanitization measured via PHI leakage + MedVQA utility; no identity re-id"),
    "C0245": ("EXCLUDE", "EX-5", "arXiv duplicate of C0022 (same redaction+inpainting+Stable Diffusion 2 pipeline)"),
    "C0283": ("EXCLUDE", "EX-2", "polyp object re-id (mAP), not patient re-id"),
    "C0295": ("EXCLUDE", "EX-2", "polyp object re-id, not patient re-id"),
    "C0300": ("EXCLUDE", "EX-2", "ultrasound de-id evaluated via Dice + compression ratio; no re-id"),
    "C0311": ("EXCLUDE", "EX-1", "generic tabular data (healthcare+financial) de-id trade-off; modality not medical image/signal"),
    "C0315": ("EXCLUDE", "EX-1", "synthetic medical records (structured/tabular); modality not medical image/signal"),
    "C0334": ("EXCLUDE", "EX-1", "accelerometer/gyroscope gait anonymization (measures identifiability but non-medical motion modality)"),
    "C0337": ("EXCLUDE", "EX-2", "PHI de-identification of medical documents; no re-id metric reported"),
    "C0385": ("EXCLUDE", "EX-1", "finger-vein cancelable template; non-medical biometric modality"),
    "C0407": ("EXCLUDE", "EX-1", "generic computer vision anonymization (autonomous driving/security); not medical imaging"),
    "C0411": ("EXCLUDE", "EX-2", "medical scan anonymization evaluated via visual quality + downstream utility; no re-id"),
    "C0421": ("EXCLUDE", "EX-2", "MRI defacing evaluated via EEG source-localization error (utility); no re-id"),
    "C0476": ("EXCLUDE", "EX-2", "ECG-encrypted face template for e-gate; security/threat-model only, no re-id"),
    "C0547": ("EXCLUDE", "EX-2", "mHealth privacy optimization via generic privacy metrics; no re-id"),
    "C0671": ("EXCLUDE", "EX-1", "eye-tracking gaze differential privacy; non-medical modality"),
    "C0681": ("EXCLUDE", "EX-2", "heart-rate synthetic digital twins + data trusts measured via data quality; signal modality but no re-id/linkage eval"),
    "C0708": ("EXCLUDE", "EX-1", "iris obfuscation in eye-tracking; non-medical modality"),
    "C0721": ("EXCLUDE", "EX-1", "generic IoT sensor time-series anonymization; non-medical modality"),
    "C0837": ("EXCLUDE", "EX-1", "eye-tracking gaze DP (prevents re-id but non-medical modality)"),
    "R2_0033": ("EXCLUDE", "EX-2", "gradient inversion on retinal FL measured via reconstruction similarity; EX-2 (reconstruction quality)"),
    "R2_0125": ("EXCLUDE", "EX-2", "demographic attribute (race/sex/ethnicity) disruption in fundus; attribute prediction not identity re-id"),
    "R2_0198": ("EXCLUDE", "EX-2", "membership inference + model inversion defense; EX-2"),
    "R2_0275": ("EXCLUDE", "EX-2", "homomorphic-encryption image search evaluated on classification/retrieval utility; no re-id"),
    "R2_0457": ("EXCLUDE", "EX-2", "FHE collaborative learning via gradient-inversion leakage rate; EX-2"),
    "R2_0702": ("EXCLUDE", "EX-2", "ghost-imaging encrypted facial imaging + HR; feasibility only, no re-id"),
    "R2_0727": ("EXCLUDE", "EX-2", "PUNN model-inversion resistance; no patient re-id"),
    "R2_0757": ("EXCLUDE", "EX-2", "FPGA ECG monitoring diagnostic accuracy + adversarial robustness; no re-id"),
    "R2_0775": ("EXCLUDE", "EX-2", "reversible rPPG concealment measured via PSNR/SSIM/HR error; physiological concealment not identity re-id"),
    "R2_0786": ("EXCLUDE", "EX-2", "remote biometric data-collection platform; no re-id eval"),
    # ---- batch 1 ----
    "R2_0962": ("EXCLUDE", "EX-2", "biosignal GAN synthesis/modality transfer; generation quality only"),
    "R2_0987": ("EXCLUDE", "EX-2", "rPPG face spoof detection; liveness not identity re-id"),
    "R2_1078": ("EXCLUDE", "EX-2", "ECG GAN generation; synthesis quality only"),
    "R2_1093": ("EXCLUDE", "EX-2", "camouflage against video physiological measurement; concealment not identity re-id"),
    "R2_1102": ("EXCLUDE", "EX-1", "fingerprint authentication for IMD; fingerprint is non-medical modality"),
    "R2_1103": ("EXCLUDE", "EX-1", "gait-based biometric cryptosystem; non-medical motion modality"),
    "R2_1116": ("EXCLUDE", "EX-2", "IPI randomness analysis (PRNG); no re-id"),
    "R2_1158": ("EXCLUDE", "EX-2", "ECG chaotic encryption telemonitoring; encryption strength only"),
    "R2_1200": ("EXCLUDE", "EX-2", "membership inference attacks on ECG foundation encoders; EX-2"),
    "R2_1218": ("EXCLUDE", "EX-2", "facial kinship verification from rPPG; kinship not patient re-id (face modality)"),
    "R2_1226": ("EXCLUDE", "EX-2", "ECG record-integrity triage via AUROC; linkage-integrity not patient re-id risk (text views); EDGE"),
    "R2_1233": ("EXCLUDE", "EX-1", "biometric EER theory across eye-movement/keystroke/face/ECG; generic non-medical"),
    "R2_1237": ("EXCLUDE", "EX-2", "split learning 1D CNN; accuracy + leakage mitigation, no re-id"),
    "R2_1239": ("EXCLUDE", "EX-2", "machine unlearning for personalized ECG; adversarial robustness, no re-id"),
    "R2_1424": ("INCLUDE", "PASS_TA", "ECG person authentication reported at 95% accuracy (identity verification)"),
    "R2_1462": ("EXCLUDE", "EX-3", "book chapter overview of ECG biometric authentication"),
    "R2_1512": ("EXCLUDE", "EX-2", "rPPG palm spoof detection; liveness not identity re-id"),
    "R2_1583": ("EXCLUDE", "EX-2", "'Biometric recognition' = arrhythmia pattern recognition; no patient identity metric"),
    "R2_1586": ("EXCLUDE", "EX-2", "ECG/PPG spoof detection; liveness not re-id"),
    "R2_1589": ("EXCLUDE", "EX-3", "CRC Press chapter on ECG biometric authentication (overview)"),
    "R2_1596": ("EXCLUDE", "EX-2", "ECG chest band for arrhythmia + EHR access; no re-id"),
    "R2_1651": ("EXCLUDE", "EX-3", "comprehensive analysis/review of telehealth ECG biometrics"),
    "R2_1727": ("EXCLUDE", "EX-2", "ECG filtering preprocessing (PSNR/EPI); no identity metric"),
    "R2_1774": ("EXCLUDE", "EX-2", "PPG vascular assessment (biological age); no re-id"),
    "R2_1780": ("EXCLUDE", "EX-2", "HLS constant-time accelerator for ECG biometric auth; side-channel security, no re-id"),
    "R2_1790": ("EXCLUDE", "EX-2", "synthetic PCG/ECG generation; synthesis quality only"),
    "R2_1812": ("EXCLUDE", "EX-3", "chapter on MCPS biometric authentication (review)"),
    "R2_1817": ("EXCLUDE", "EX-2", "DeepFake ECG synthesis; realism only, no re-id"),
    "R2_1841": ("EXCLUDE", "EX-2", "spectral-temporal noise shaping for federated ECG; DP utility, no re-id"),
    "R2_1861": ("EXCLUDE", "EX-3", "InTech chapter reviewing ECG anonymization wavelets"),
    "R2_1863": ("EXCLUDE", "EX-2", "reproduction code for adaptive DP ECG; no re-id"),
    "R2_1896": ("EXCLUDE", "EX-3", "special-issue intro on EEG biometrics (review)"),
    "R2_1928": ("EXCLUDE", "EX-2", "rECG reconstruction from facial video; signal reconstruction, no re-id"),
    "R2_1967": ("EXCLUDE", "EX-3", "dataset repository for CardioPRINT (non-primary)"),
    "R2_1988": ("EXCLUDE", "EX-2", "ECG cloud auth service measured via registration latency; no identity metric"),
    "R2_1989": ("EXCLUDE", "EX-2", "military context-aware behavioral biometrics; not patient re-id"),
    "R2_2000": ("EXCLUDE", "EX-2", "smart-textile ECG acquisition comparison; data quality only"),
    "R2_2053": ("EXCLUDE", "EX-3", "Zenodo review/synthesis of cross-session ECG biometrics"),
    "R2_2104": ("EXCLUDE", "EX-2", "open-source ECG anonymizer; no re-id metric reported"),
    "R2_2129": ("EXCLUDE", "EX-2", "ECG classification (KELM); diagnosis, no re-id"),
    # ---- batch 2 ----
    "R2_2168": ("EXCLUDE", "EX-1", "facial-recognition biometric lock (FAR); face non-medical modality"),
    "R2_2215": ("EXCLUDE", "EX-3", "review of advanced biometric systems"),
    "R2_2239": ("EXCLUDE", "EX-2", "ECG key-establishment protocol; key/energy security, no re-id"),
    "R2_2247": ("EXCLUDE", "EX-2", "ECG sex recognition (soft biometric attribute), not identity re-id"),
    "R2_2251": ("EXCLUDE", "EX-2", "ECG age/gender classification (demographic attribute), not identity re-id"),
    "R2_2263": ("EXCLUDE", "EX-2", "12-lead ECG trustworthiness (reproducibility/XAI); no re-id"),
    "R2_2279": ("EXCLUDE", "EX-2", "encrypted ECG transmission key agreement; no re-id"),
    "R2_2298": ("EXCLUDE", "EX-2", "ECC mutual-auth protocol with ECG continuous monitoring; security analysis, no re-id"),
    "R2_2323": ("EXCLUDE", "EX-2", "rPPG HR correlation after exercise; measurement accuracy, no re-id"),
    "R2_2356": ("EXCLUDE", "EX-2", "lead-I ECG database construction; no re-id eval"),
    "R2_2364": ("EXCLUDE", "EX-2", "12-lead ECG diffusion-GAN generation; lead correlation, no re-id"),
    "R2_2382": ("EXCLUDE", "EX-2", "wearable biometric data-collection protocol; no re-id"),
    "R2_2384": ("EXCLUDE", "EX-2", "quantum federated blockchain for cardiovascular risk; no re-id"),
    "R2_2387": ("EXCLUDE", "EX-1", "smartwatch behavioral biometrics (gait/touch/keystroke); non-medical"),
    "R2_2431": ("EXCLUDE", "EX-1", "galvanic-coupling intra-body communication physical layer; non-medical modality"),
    "R2_2444": ("EXCLUDE", "EX-2", "AI ECG edge monitoring; detection accuracy, no re-id"),
    "R2_2454": ("EXCLUDE", "EX-1", "athlete monitoring via fingerprint/iris/face biometrics; non-medical"),
    "R2_2577": ("EXCLUDE", "EX-2", "social-media patient-privacy observation (identity exposure 13%); not technical re-id/linkage eval"),
    "R2_2611": ("EXCLUDE", "EX-2", "ECG-feature symmetric key agreement; no re-id"),
    "R2_2647": ("EXCLUDE", "EX-1", "VR motion-sensor BP inference; non-medical motion modality"),
    "R2_2659": ("EXCLUDE", "EX-2", "HE-FedStress federated stress monitoring; F1 + model-inversion defense, no re-id"),
    "R2_2731": ("EXCLUDE", "EX-2", "pre-registered DP ECG streaming; membership-inference AUC, EX-2"),
    "R2_2762": ("EXCLUDE", "EX-2", "cardiac pulse prediction ML; diagnosis, no re-id"),
    "R2_3034": ("EXCLUDE", "EX-2", "ECG/EEG touch-detection key generation; no re-id"),
    "R2_3168": ("EXCLUDE", "EX-2", "multi-modal compression+encryption (MCEN); no re-id"),
    "R2_3180": ("EXCLUDE", "EX-2", "monkey vs human HRV discrimination; cross-species, not patient re-id"),
    "R2_3183": ("EXCLUDE", "EX-2", "face spoof detection (Swin+rPPG); liveness, not re-id"),
    "R2_3215": ("EXCLUDE", "EX-2", "wearable fluid-overload prediction (DP); predictive accuracy, no re-id"),
    "R2_3289": ("EXCLUDE", "EX-2", "ECG multi-feature key generation; KGR/security, no re-id"),
    "R2_3371": ("EXCLUDE", "EX-1", "masked face recognition (Rank-1); face non-medical modality"),
    "R2_3395": ("EXCLUDE", "EX-2", "federated ICU deterioration prediction; no re-id"),
    "R2_3447": ("EXCLUDE", "EX-2", "DNN access control + rPPG privacy (dissertation); no re-id"),
    "R2_3630": ("EXCLUDE", "EX-2", "EEG gender recognition (soft attribute), not identity re-id"),
    "R2_3713": ("EXCLUDE", "EX-2", "bio-contextual cognitive encryption; encryption architecture, no re-id"),
    "R2_3874": ("EXCLUDE", "EX-2", "pre-registered digital-twin encoder extensions; no re-id"),
    "R2_4195": ("EXCLUDE", "EX-2", "synthetic histopathology dataset; synthesis quality only"),
    "R2_4248": ("EXCLUDE", "EX-2", "synthetic medical imaging (diffusion); biomarker preservation, no re-id"),
    "R2_4273": ("EXCLUDE", "EX-2", "distributed synthetic learning (Nature Comms); Dist-FID/segmentation, no re-id"),
    "R2_4297": ("EXCLUDE", "EX-2", "diffusion gigapixel WSI generation; realism only"),
    "R2_4303": ("EXCLUDE", "EX-2", "federated distillation for WSI; downstream performance, no re-id"),
    # ---- batch 3 ----
    "R2_4305": ("EXCLUDE", "EX-2", "privacy-preserving cloud WSI preprocessing; efficiency, no re-id"),
    "R2_4308": ("EXCLUDE", "EX-2", "hybrid-cloud medical image scheduling; scheduling optimization, no re-id"),
    "R2_4330": ("EXCLUDE", "EX-2", "histopathology image distillation for sharing; downstream utility, no re-id"),
    "R2_4351": ("EXCLUDE", "EX-2", "WSI parse-and-anonymize tool; no re-id metric"),
    "R2_4399": ("EXCLUDE", "EX-2", "HFed-MIL federated ovarian WSI; diagnostic performance, no re-id"),
    "R2_4406": ("EXCLUDE", "EX-2", "FedKC federated knowledge condensation; diagnostic performance, no re-id"),
    "R2_4411": ("EXCLUDE", "EX-2", "DP-GAN synthetic pediatric pathology; DP guarantee + synthesis, no re-id"),
    "R2_4615": ("EXCLUDE", "EX-2", "histopathology image retrieval (hash+DNA encryption); retrieval accuracy + security, no re-id"),
    "R2_4633": ("EXCLUDE", "EX-2", "SHE-AI liver histology synthesis; synthesis quality, no re-id"),
    "R2_4674": ("EXCLUDE", "EX-2", "ExposOmix-Fed federated exposome/omics/MRI; risk stratification, no re-id"),
    "S0002": ("EXCLUDE", "EX-2", "Down-syndrome MRI defacing measured via cortical/volumetric utility; no re-id metric"),
    "S0004": ("EXCLUDE", "EX-2", "DefaceQA defacing quality assessment (AUROC on defacing success); not patient re-id"),
    "S0007": ("EXCLUDE", "EX-2", "defacing biases visual quality assessment; quality ratings, no re-id"),
    "S0008": ("EXCLUDE", "EX-5", "bioRxiv duplicate of S0007 (same IXI defacing quality study)"),
    "S0012": ("EXCLUDE", "EX-2", "ML defacing quality assessment; no re-id"),
    "S0013": ("EXCLUDE", "EX-2", "defacing impact on volumetry (ICC); utility, no re-id"),
    "S0018": ("EXCLUDE", "EX-2", "defacing impact on brain-age prediction; utility, no re-id"),
    "S0019": ("EXCLUDE", "EX-2", "defacing impact on segmentation (Dice); utility, no re-id"),
    "S0020": ("EXCLUDE", "EX-2", "mri_reface impact on AD biomarkers; utility, no re-id"),
    "S0021": ("EXCLUDE", "EX-5", "medRxiv duplicate of S0019 (same defacing/segmentation reproducibility)"),
    "S0023": ("EXCLUDE", "EX-2", "head-and-neck defacing impact on OAR segmentation; utility, no re-id"),
    "S0029": ("EXCLUDE", "EX-2", "MRI de-id impact on structural measures; utility, no re-id"),
    "S0030": ("EXCLUDE", "EX-2", "defacing impact on quality/volumetrics; utility, no re-id"),
    "S0036": ("EXCLUDE", "EX-2", "defacing degrades image analysis (ICC); utility, no re-id"),
    "S0038": ("EXCLUDE", "EX-2", "head MRI defacing pipeline (success/Dice); utility, no re-id"),
    "S0041": ("EXCLUDE", "EX-2", "defacing impact on neuroanalysis pipeline; utility, no re-id"),
    "S0043": ("EXCLUDE", "EX-2", "defacement impact on amyloid prediction; utility, no re-id"),
    "S0046": ("EXCLUDE", "EX-2", "defacing impact on BrainAGE; utility, no re-id"),
    "S0050": ("EXCLUDE", "EX-2", "SimNIBS defacing impact on e-field; utility, no re-id"),
    "S0053": ("EXCLUDE", "EX-2", "VisualQC neuroimaging QC toolkit (defacing QC use-case); tool, no re-id"),
    "S0062": ("INCLUDE", "PASS_TA", "AnonyMI defacing validated via face-recognition re-identification risk; EDGE - cover-image carrier, confirm AnonyMI primary record"),
    "S0098": ("EXCLUDE", "EX-2", "medical image anonymization fairness (CXR); fairness gaps, no re-id"),
    "S0140": ("EXCLUDE", "EX-2", "VSH-IoT DP + bloom-filter diagnostic framework; classification accuracy, no re-id"),
}


def main():
    dis = list(csv.DictReader(open(DIS, encoding="utf-8")))
    dis_ids = {r["cand_id"] for r in dis}

    # full coverage, no extras
    assert set(ADJ) == dis_ids, (
        f"ADJ mismatch: only-in-DIS={dis_ids - set(ADJ)}, only-in-ADJ={set(ADJ) - dis_ids}"
    )

    meta = {r["cand_id"]: r for r in dis}
    out = I2R_DIR / "I2_ADJUDICATION.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "cand_id", "title", "doi_or_arxiv",
            "decision_A", "reason_A", "decision_B", "reason_B",
            "adjudicated_decision", "adjudicated_reason_code", "rationale",
        ])
        w.writeheader()
        for cid in sorted(meta):
            m = meta[cid]
            dec, rc, rat = ADJ[cid]
            w.writerow({
                "cand_id": cid, "title": m["title"], "doi_or_arxiv": m["doi_or_arxiv"],
                "decision_A": m["decision_A"], "reason_A": m["reason_A"],
                "decision_B": m["decision_B"], "reason_B": m["reason_B"],
                "adjudicated_decision": dec, "adjudicated_reason_code": rc, "rationale": rat,
            })

    # summary stats
    from collections import Counter
    c = Counter(ADJ[c][0] for c in ADJ)
    rc = Counter(ADJ[c][1] for c in ADJ)
    stats = {
        "adjudication_total": len(ADJ),
        "adjudicated_include": c["INCLUDE"],
        "adjudicated_exclude": c["EXCLUDE"],
        "adjudicated_by_reason": dict(rc),
    }

    sp = I2R_DIR / "SUMMARY.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    s["status"] = "ADJUDICATION_COMPLETE_AWAITING_EXCLUSION_AUDIT"
    s["adjudication"] = stats
    s["adjudication_completed_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    s.setdefault("artifacts", {})
    s["artifacts"]["adjudication"] = "I2_ADJUDICATION.csv"
    sp.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"written: {out.name}")


if __name__ == "__main__":
    main()
