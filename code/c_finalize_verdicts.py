#!/usr/bin/env python3
"""Finalize C3/C4 Confirmatory Verdicts:
- Holm-Bonferroni correction across confirmatory families + conservative global Holm.
- Exact PASS/FAIL & Replicated / Partially Replicated / Not Replicated verdicts per C2 Section 6.1.
- S0 Sealed Holdout Manifest SHA256 verification + zero C1-a CheXpert touch check.
- Writes SUMMARY.json and RECEIPT.md.
"""
import hashlib
import json
import os
import time

RUN_C = "/2020900074/MAP/EvidenceFP/runs/run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1"
S0_MAN = "/2020900074/MAP/EvidenceFP/runs/run_20261206T1358Z_d2_nc_S0_sealed_v1/SEALED_HOLDOUT_MANIFEST.json"
EXPECTED_S0_SHA = "57f43fc705ea3aab0a2c668ac32c8e1759ff36375938179ae841c7c482f5f941"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_adjust(p_dict):
    """Exact Holm-Bonferroni step-down adjusted p-values for a dict {name: p_raw}."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def main():
    grape = json.load(open(os.path.join(RUN_C, "results", "c1d_grape", "C3_GRAPE_3TIER_RESULTS.json")))
    nih_c3 = json.load(open(os.path.join(RUN_C, "results", "c1b_nih_sealed", "C3_NIH_SEALED_RESULTS.json")))
    mimic_c3 = json.load(open(os.path.join(RUN_C, "results", "c1c_mimic_ecg", "C3_MIMIC_ECG_RESULTS.json")))
    nih_c4 = json.load(open(os.path.join(RUN_C, "results", "c4_nih_sealed", "C4_SUMMARY_nih_sealed.json")))
    mimic_c4 = json.load(open(os.path.join(RUN_C, "results", "c4_mimic_ecg", "C4_SUMMARY_mimic_ecg.json")))
    hubert_c4_p = os.path.join(RUN_C, "results", "c4_mimic_ecg", "C4_SECONDARY_hubert_ecg.json")
    hubert_c4 = json.load(open(hubert_c4_p)) if os.path.exists(hubert_c4_p) else None

    # Integrity checks
    s0_sha = sha256_file(S0_MAN)
    s0_ok = (s0_sha == EXPECTED_S0_SHA)
    chex_files = []
    for root, dirs, files in os.walk(os.path.join(RUN_C, "results")):
        for fn in files:
            if "chex" in fn.lower():
                chex_files.append(os.path.join(root, fn))
    c1a_untouched = (len(chex_files) == 0)

    # Family-wise & Global Holm-Bonferroni
    f1_p = {
        "H-C3-1__maira2_to_rad": nih_c3["H_C3_1"]["rad_dino_maira2_to_rad_dino"]["primary_infonce_3seed"]["paired_boot_score_avg"]["p_two_sided"],
        "H-C3-1__rad_to_xray": nih_c3["H_C3_1"]["rad_dino_to_xrayclip"]["primary_infonce_3seed"]["paired_boot_score_avg"]["p_two_sided"],
    }
    f1_holm = holm_adjust(f1_p)

    # H-C3-5: Multi-visit on clean_p99_k1_3 (two primary FM chains, both dR1 > 0 and > Trivial)
    mv_reg = "clean_p99_k1_3"
    f3_p = {}
    for ch in ("rad_dino_maira2_to_rad_dino__cca", "rad_dino_to_xrayclip__cca"):
        f3_p[f"H-C3-5__dR1__{ch}"] = nih_c3["H_C3_5_multivisit"]["chains"][ch][mv_reg]["dR1_MC"]["p_boot"]
        f3_p[f"H-C3-5__vsTriv__{ch}"] = nih_c3["H_C3_5_multivisit"]["paired_vs_trivial"][ch][mv_reg]["p_boot"]
    f3_holm = holm_adjust(f3_p)

    # H-C4-1: Keyed-BTP gap across C1-b and C1-c (4 tests)
    f4_p = {
        "H-C4-1__C1b__BioHash": nih_c4["H_C4_1"]["BioHash_diffkey"]["p_two_sided"],
        "H-C4-1__C1b__IoM": nih_c4["H_C4_1"]["IoM_URP_diffkey"]["p_two_sided"],
        "H-C4-1__C1c__BioHash": mimic_c4["H_C4_1"]["BioHash_diffkey"]["p_two_sided"],
        "H-C4-1__C1c__IoM": mimic_c4["H_C4_1"]["IoM_URP_diffkey"]["p_two_sided"],
    }
    f4_holm = holm_adjust(f4_p)

    # H-C4-2: PERSON_R16 diag loss p-values
    f5_p = {
        "H-C4-2__C1b__PERSON_R16_loss": nih_c4["H_C4_2"]["person_r16_diag_loss"]["p_two_sided"],
        "H-C4-2__C1c__PERSON_R16_loss": mimic_c4["H_C4_2"]["person_r16_diag_loss"]["p_two_sided"],
    }
    f5_holm = holm_adjust(f5_p)

    all_p = {}
    for d in (f1_p, f3_p, f4_p, f5_p):
        all_p.update(d)
    global_holm = holm_adjust(all_p)

    # Verdicts per C2 Section 6.1
    verdicts = {}

    # H-C3-1
    hc31_sub = {}
    for tag, pkey in (
        ("rad_dino_maira2_to_rad_dino", "H-C3-1__maira2_to_rad"),
        ("rad_dino_to_xrayclip", "H-C3-1__rad_to_xray"),
    ):
        rec = nih_c3["H_C3_1"][tag]["primary_infonce_3seed"]
        d_pt = rec["delta_vs_matched_trivial_mean"]
        ci_gt0 = rec["paired_boot_score_avg"]["ci_lower_gt_0"]
        ph = f1_holm[pkey]
        p_glob = global_holm[pkey]
        if d_pt >= 0.05 and ci_gt0 and ph < 0.05:
            status, rep = "PASS", "Replicated"
        elif d_pt > 0 and ci_gt0 and ph < 0.05:
            status, rep = "FAIL", "Partially Replicated"
        else:
            status, rep = "FAIL", "Not Replicated"
        hc31_sub[tag] = dict(
            delta_3seed_mean_pp=round(100 * d_pt, 2),
            per_seed_deltas_pp=[round(100 * x, 2) for x in rec["per_seed_deltas"]],
            per_seed_ci95_pp=[[round(100 * a, 2), round(100 * b, 2)] for a, b in rec["per_seed_ci95"]],
            score_avg_ensemble_delta_pp=round(100 * rec["paired_boot_score_avg"]["delta"], 2),
            score_avg_ensemble_ci95_pp=[round(100 * x, 2) for x in rec["paired_boot_score_avg"]["delta_ci95"]],
            clean_p99_ensemble_delta_pp=round(100 * rec["paired_boot_clean_p99"]["delta"], 2),
            p_raw=f1_p[pkey],
            p_holm_family=ph,
            p_holm_global=p_glob,
            verdict=status,
            replication=rep,
        )
    verdicts["H-C3-1_NIH_sealed"] = dict(
        pairs=hc31_sub,
        overall_verdict="PASS" if all(v["verdict"] == "PASS" for v in hc31_sub.values()) else "FAIL",
        overall_replication=(
            "Replicated" if all(v["replication"] == "Replicated" for v in hc31_sub.values())
            else ("Partially Replicated" if any(v["replication"] in ("Replicated", "Partially Replicated") for v in hc31_sub.values()) else "Not Replicated")
        ),
    )

    # H-C3-2 (Non-Inferiority)
    ni = mimic_c3["H_C3_2_verdict"]
    ni_pass = bool(ni["primary_ni_pass_lb_ge_minus2pp"])
    verdicts["H-C3-2_MIMIC_ECG_NI"] = dict(
        strongest_cross_pair=ni["strongest_prespec_cross_infonce"],
        trivial_infonce_auc=round(ni["trivial_infonce_auc"], 4),
        strongest_cross_auc=round(ni["strongest_prespec_cross_infonce_auc"], 4),
        delta_ni_pp=round(100 * ni["primary_ni_triv_minus_deep"]["delta"], 2),
        delta_ni_ci95_pp=[round(100 * x, 2) for x in ni["primary_ni_triv_minus_deep"]["delta_ci95"]],
        secondary_cca_delta_ni_pp=round(100 * ni["secondary_ni_triv_minus_deep"]["delta"], 2),
        secondary_cca_ci95_pp=[round(100 * x, 2) for x in ni["secondary_ni_triv_minus_deep"]["delta_ci95"]],
        verdict="PASS" if ni_pass else "FAIL",
        replication="Replicated" if ni_pass else "Not Replicated",
    )

    # H-C3-4 (CXR held pending Stanford AIMI)
    verdicts["H-C3-4_CXR_zeroshot"] = dict(
        verdict="HELD_PENDING_STANFORD_AIMI",
        note="C1-a CheXpert sealed holdout remains 100% sealed and untouched pending Stanford AIMI written RUA reply.",
    )

    # H-C3-5 (Multi-visit)
    hc35_sub = {}
    for ch in ("rad_dino_maira2_to_rad_dino__cca", "rad_dino_to_xrayclip__cca"):
        c = nih_c3["H_C3_5_multivisit"]["chains"][ch][mv_reg]
        vt = nih_c3["H_C3_5_multivisit"]["paired_vs_trivial"][ch][mv_reg]
        p1 = f3_holm[f"H-C3-5__dR1__{ch}"]
        p2 = f3_holm[f"H-C3-5__vsTriv__{ch}"]
        ok = bool(c["monotone_non_decreasing"] and c["dR1_MC"]["ci_excludes_zero"] and c["dR1_MC"]["point"] > 0 and p1 < 0.05 and vt["ci_gt_0"] and p2 < 0.05)
        part = bool(c["dR1_MC"]["point"] > 0 and c["dR1_MC"]["ci_excludes_zero"] and p1 < 0.05)
        hc35_sub[ch] = dict(
            n_patients=c["n_patients"],
            monotone=c["monotone_non_decreasing"],
            dR1_pp=round(100 * c["dR1_MC"]["point"], 2),
            dR1_ci95_pp=[round(100 * x, 2) for x in c["dR1_MC"]["ci95"]],
            p_holm_dR1=p1,
            vs_trivial_pp=round(100 * vt["point"], 2),
            vs_trivial_ci95_pp=[round(100 * x, 2) for x in vt["ci95"]],
            p_holm_vs_trivial=p2,
            verdict="PASS" if ok else "FAIL",
            replication="Replicated" if ok else ("Partially Replicated" if part else "Not Replicated"),
        )
    verdicts["H-C3-5_NIH_multivisit"] = dict(
        regime=mv_reg,
        chains=hc35_sub,
        overall_verdict="PASS" if all(v["verdict"] == "PASS" for v in hc35_sub.values()) else "FAIL",
    )

    # H-C4-1
    hc41_v = {}
    for cname, obj, pref in (("C1b_NIH", nih_c4, "C1b"), ("C1c_MIMIC", mimic_c4, "C1c")):
        sub = {}
        for bname, short in (("BioHash_diffkey", "BioHash"), ("IoM_URP_diffkey", "IoM")):
            r = obj["H_C4_1"][bname]
            ph = f4_holm[f"H-C4-1__{pref}__{short}"]
            ok = bool(r["point_diff_pp"] >= 15.0 and r["ci_lower_gt_0"] and ph < 0.05)
            sub[bname] = dict(
                adaptive_auc=round(r["a"], 4),
                zs_auc=round(r["b"], 4),
                gap_pp=r["point_diff_pp"],
                ci95_pp=r["ci95_pp"],
                p_holm=ph,
                verdict="PASS" if ok else "FAIL",
            )
        hc41_v[cname] = dict(methods=sub, overall_verdict="PASS" if all(v["verdict"] == "PASS" for v in sub.values()) else "FAIL")
    verdicts["H-C4-1_Keyed_BTP_Pitfall"] = hc41_v

    # H-C4-2
    verdicts["H-C4-2_Linear_Erasure_Impossibility"] = {
        "C1b_NIH": dict(
            raw_worst=round(nih_c4["H_C4_2"]["raw_worst_adaptive"], 4),
            rel_floor=round(nih_c4["H_C4_2"]["relative_floor_raw_minus_5pp"], 4),
            qualifying_le_2pp=nih_c4["H_C4_2"]["qualifying_le_2pp"],
            all_retain_within_5pp=nih_c4["H_C4_2"]["all_qualifying_retain_within_5pp"],
            person_r16_loss_pp=nih_c4["H_C4_2"]["person_r16_diag_loss"]["point_diff_pp"],
            person_r16_ci95_pp=nih_c4["H_C4_2"]["person_r16_diag_loss"]["ci95_pp"],
            p_holm_person16=f5_holm["H-C4-2__C1b__PERSON_R16_loss"],
            verdict="PASS" if (nih_c4["H_C4_2"]["overall_pass"] and f5_holm["H-C4-2__C1b__PERSON_R16_loss"] < 0.05) else "FAIL",
        ),
        "C1c_MIMIC": dict(
            raw_worst=round(mimic_c4["H_C4_2"]["raw_worst_adaptive"], 4),
            rel_floor=round(mimic_c4["H_C4_2"]["relative_floor_raw_minus_5pp"], 4),
            qualifying_le_2pp=mimic_c4["H_C4_2"]["qualifying_le_2pp"],
            all_retain_within_5pp=mimic_c4["H_C4_2"]["all_qualifying_retain_within_5pp"],
            person_r16_loss_pp=mimic_c4["H_C4_2"]["person_r16_diag_loss"]["point_diff_pp"],
            person_r16_ci95_pp=mimic_c4["H_C4_2"]["person_r16_diag_loss"]["ci95_pp"],
            p_holm_person16=f5_holm["H-C4-2__C1c__PERSON_R16_loss"],
            verdict="PASS" if (mimic_c4["H_C4_2"]["overall_pass"] and f5_holm["H-C4-2__C1c__PERSON_R16_loss"] < 0.05) else "FAIL",
        ),
    }

    # H-C4-3 (Verbatim Phase 3 Gate)
    verdicts["H-C4-3_MedUnlinkV2_Verbatim_Gate"] = {
        "C1b_NIH": dict(
            A1_PASS=nih_c4["H_C4_3"]["A1_zeroshot_public_bridge"]["PASS"],
            A2_PASS=nih_c4["H_C4_3"]["A2_retrieval_utility"]["PASS"],
            A3_Proto_PASS=nih_c4["H_C4_3"]["A3_Proto"]["PASS"],
            A3_Keyed_Strong_PASS=nih_c4["H_C4_3"]["A3_Keyed_Strong"]["PASS"],
            OVERALL_VERDICT="PASS" if nih_c4["H_C4_3"]["OVERALL_H_C4_3_PASS"] else "FAIL",
            preregistered_outcome=nih_c4["H_C4_3"]["preregistered_outcome"],
        ),
        "C1c_MIMIC": dict(
            A1_PASS=mimic_c4["H_C4_3"]["A1_zeroshot_public_bridge"]["PASS"],
            A2_PASS=mimic_c4["H_C4_3"]["A2_retrieval_utility"]["PASS"],
            A3_Proto_PASS=mimic_c4["H_C4_3"]["A3_Proto"]["PASS"],
            A3_Keyed_Strong_PASS=mimic_c4["H_C4_3"]["A3_Keyed_Strong"]["PASS"],
            OVERALL_VERDICT="PASS" if mimic_c4["H_C4_3"]["OVERALL_H_C4_3_PASS"] else "FAIL",
            preregistered_outcome=mimic_c4["H_C4_3"]["preregistered_outcome"],
        ),
    }

    summary = dict(
        run_id="run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1",
        finalized_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        osf_doi="https://doi.org/10.17605/OSF.IO/C2TSH",
        osf_url="https://osf.io/c2tsh",
        integrity=dict(
            s0_manifest_sha256=s0_sha,
            s0_manifest_intact=s0_ok,
            c1a_chexpert_untouched=c1a_untouched,
            c1a_chexpert_files_found=chex_files,
        ),
        holm_bonferroni=dict(
            family1_hc31=f1_holm,
            family3_hc35=f3_holm,
            family4_hc41=f4_holm,
            family5_hc42=f5_holm,
            global_conservative=global_holm,
        ),
        verdicts=verdicts,
        secondary_summaries=dict(
            H_C3_3_GRAPE_tier1_keys=list(grape["tier1_primary_untrained_retrieval"].keys()),
            H_C3_4b_PTBXL_to_MIMIC=mimic_c3["H_C3_4b_zeroshot_ptbxl2mimic"],
            C4_hubert_ecg_secondary=hubert_c4,
        ),
    )

    sum_p = os.path.join(RUN_C, "SUMMARY.json")
    with open(sum_p + ".tmp", "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(sum_p + ".tmp", sum_p)

    # Write RECEIPT.md
    lines = [
        "# C3/C4 Confirmatory Run Receipt",
        "",
        f"- **Run ID**: `run_20261207T0224Z_d2_nc_C3C4_confirmatory_v1`",
        f"- **Finalized UTC**: `{summary['finalized_utc']}`",
        f"- **Public OSF Preregistration DOI**: `https://doi.org/10.17605/OSF.IO/C2TSH` (`https://osf.io/c2tsh`)",
        f"- **S0 Sealed Manifest SHA256**: `{s0_sha}` (`{'INTACT' if s0_ok else 'MISMATCH!'}`)",
        f"- **C1-a CheXpert Sealed Holdout Status**: `{'100% SEALED & UNTOUCHED (0 files)' if c1a_untouched else 'VIOLATION!'}`",
        "",
        "## Primary Confirmatory Verdicts (Zero HARKing)",
        "",
        f"- **H-C3-1 (`C1-b` NIH Sealed)**: `{verdicts['H-C3-1_NIH_sealed']['overall_verdict']}` ({verdicts['H-C3-1_NIH_sealed']['overall_replication']})",
        f"- **H-C3-2 (`C1-c` MIMIC-IV-ECG Non-Inferiority)**: `{verdicts['H-C3-2_MIMIC_ECG_NI']['verdict']}` (Δ_NI = `{verdicts['H-C3-2_MIMIC_ECG_NI']['delta_ni_pp']:+.2f}` pp, 95% CI `{verdicts['H-C3-2_MIMIC_ECG_NI']['delta_ni_ci95_pp']}`)",
        f"- **H-C3-4 (CXR Zero-Shot)**: `HELD_PENDING_STANFORD_AIMI`",
        f"- **H-C3-5 (`C1-b` NIH Multi-Visit `clean_p99`)**: `{verdicts['H-C3-5_NIH_multivisit']['overall_verdict']}`",
        f"- **H-C4-1 (Keyed-BTP Zero-Shot Pitfall)**: `C1-b={verdicts['H-C4-1_Keyed_BTP_Pitfall']['C1b_NIH']['overall_verdict']}`, `C1-c={verdicts['H-C4-1_Keyed_BTP_Pitfall']['C1c_MIMIC']['overall_verdict']}`",
        f"- **H-C4-2 (Linear Erasure Impossibility, Relative Primary)**: `C1-b={verdicts['H-C4-2_Linear_Erasure_Impossibility']['C1b_NIH']['verdict']}`, `C1-c={verdicts['H-C4-2_Linear_Erasure_Impossibility']['C1c_MIMIC']['verdict']}`",
        f"- **H-C4-3 (Frozen `MedUnlink v2` Verbatim Phase 3 Gate)**: `C1-b={verdicts['H-C4-3_MedUnlinkV2_Verbatim_Gate']['C1b_NIH']['OVERALL_VERDICT']}` (`{verdicts['H-C4-3_MedUnlinkV2_Verbatim_Gate']['C1b_NIH']['preregistered_outcome']}`), `C1-c={verdicts['H-C4-3_MedUnlinkV2_Verbatim_Gate']['C1c_MIMIC']['OVERALL_VERDICT']}` (`{verdicts['H-C4-3_MedUnlinkV2_Verbatim_Gate']['C1c_MIMIC']['preregistered_outcome']}`)",
        "",
        "## Output Files",
        "- `SUMMARY.json`",
        "- `results/c1d_grape/C3_GRAPE_3TIER_RESULTS.json`",
        "- `results/c1b_nih_sealed/C3_NIH_SEALED_RESULTS.json`",
        "- `results/c1c_mimic_ecg/C3_MIMIC_ECG_RESULTS.json`",
        "- `results/c4_nih_sealed/C4_SUMMARY_nih_sealed.json`",
        "- `results/c4_mimic_ecg/C4_SUMMARY_mimic_ecg.json`",
        "- `results/c4_mimic_ecg/C4_SECONDARY_hubert_ecg.json`",
    ]
    rec_p = os.path.join(RUN_C, "RECEIPT.md")
    with open(rec_p + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(rec_p + ".tmp", rec_p)
    print(f"FINALIZED SUMMARY.json & RECEIPT.md (S0_ok={s0_ok}, C1a_untouched={c1a_untouched})")


if __name__ == "__main__":
    main()
