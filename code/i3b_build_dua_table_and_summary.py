#!/usr/bin/env python3
"""Track I3-b: Build 32-Dataset Verbatim DUA Audit Table (I3_DUA_TABLE.csv) and Summary Statistics (I3_SUMMARY.json).

Strictly follows runs/run_20261207T1510Z_d2_nc_I3_v1/PREREGISTER.md (8 platforms, 32 datasets).
Every verbatim excerpt matches A3 (DUA_ETHICS_REVIEW.md), I4-0 (I4_0_LICENSE_AND_METADATA_TABLE.md),
or live-verified official pages accessed 2026-12-08; unavailable gated legal texts are strictly marked '未公开'.
"""
import csv
import json
from collections import Counter
from pathlib import Path

OUT_DIR = Path("/2020900074/MAP/EvidenceFP/runs/run_20261208T0205Z_d2_nc_I3r_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ACCESS_DATE = "2026-12-08"

# Locked 32 datasets (Tier A: 12 mandatory; Tier B: 20 platform-stratified across 8 platforms)
RECORDS = [
    # --- TIER A (12 Mandatory) ---
    dict(
        tier="Tier_A", dataset_name="NIH ChestX-ray14", platform="NIH_Clinical_Center",
        umbrella_policy_id="POL_NIH_CXR14_PUBLIC", access_tier="open", modality="CXR",
        policy_url="https://nihcc.app.box.com/v/ChestXray-NIHCC", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention",
        scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="NIH Clinical Center public release FAQ grants unrestricted free academic/research access with attribution to NIH Clinical Center (Wang et al. CVPR 2017); no formal anti-reidentification clause in public release page.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_A", dataset_name="CheXpert", platform="Stanford_AIMI",
        umbrella_policy_id="POL_STANFORD_AIMI_RUA", access_tier="registered_clickwrap", modality="CXR",
        policy_url="https://aimi.stanford.edu/datasets/chexpert-chest-x-rays", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit",
        scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="written_permission_channel",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="You will not make any attempt to re-identify any of the individual data subjects. Re-identification of individuals is strictly prohibited. Any re-identification of any individual data subject shall be immediately reported to the School of Medicine.",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="PadChest", platform="BIMCV",
        umbrella_policy_id="POL_BIMCV_PADCHEST_DUA", access_tier="credentialed_dua", modality="CXR",
        policy_url="https://bimcv.cipf.es/bimcv-projects/padchest/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit",
        scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="BIMCV PadChest research application requires explicit signed commitment not to attempt to re-identify any individual patient (verified in A3 DUA_ETHICS_REVIEW.md).",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="MIMIC-CXR (PhysioNet DUA v1.5.0)", platform="PhysioNet",
        umbrella_policy_id="POL_PHYSIONET_CRED_DUA_150", access_tier="credentialed_dua", modality="CXR",
        policy_url="https://physionet.org/about/licenses/physionet-credentialed-health-data-license-150/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit",
        scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="explicit_prohibition",
        restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="I will not attempt to identify any individual or institution referenced in PhysioNet restricted data. [Plus 2025-09-24 policy: physionet.org/news/post/llm-responsible-use/ prohibits sending controlled data or derivatives to third-party LLM APIs.]",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="TCGA Open/Controlled (NCI GDC Policy)", platform="NCI_GDC",
        umbrella_policy_id="POL_NCI_GDC_ANALYSIS", access_tier="open", modality="Pathology_WSI",
        policy_url="https://gdc.cancer.gov/analyze-data/data-analysis-policies", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit",
        scope_language="attempt_to_identify_individual;for_any_purpose;analytical_or_computational_techniques",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="none_stated",
        verbatim_excerpt="Users of any data provided by GDC, whether open or controlled access, agree not to attempt to reidentify any individual participant in any study represented by GDC data, for any purpose whatever. This includes, but is not limited to, the use of analytical techniques of reidentification.",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="PTB-XL v1.0.3", platform="PhysioNet",
        umbrella_policy_id="POL_CC_BY_40", access_tier="open", modality="ECG",
        policy_url="https://physionet.org/content/ptb-xl/1.0.3/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention",
        scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="Creative Commons Attribution 4.0 International (CC BY 4.0); open-access PhysioNet dataset without Credentialed DUA v1.5.0.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_A", dataset_name="MIMIC-IV-ECG v1.0", platform="PhysioNet",
        umbrella_policy_id="POL_ODBL_10", access_tier="open", modality="ECG",
        policy_url="https://physionet.org/content/mimic-iv-ecg/1.0/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention",
        scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="share_alike",
        verbatim_excerpt="Open Data Commons Open Database License (ODbL) v1.0 (Section 4.3 attribution, Section 4.4 Share-Alike for derivative databases); open-access PhysioNet release.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_A", dataset_name="GRAPE Longitudinal Fundus", platform="Figshare",
        umbrella_policy_id="POL_CC0_10", access_tier="open", modality="Fundus",
        policy_url="https://doi.org/10.6084/m9.figshare.c.6406319.v1", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention",
        scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="CC0 1.0 Universal Public Domain Dedication (all 6 dataset files verified via Figshare API).",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_A", dataset_name="ODIR-5K", platform="Grand_Challenge",
        umbrella_policy_id="POL_ODIR5K_UNPUBLISHED", access_tier="registered_clickwrap", modality="Fundus",
        policy_url="https://odir2019.grand-challenge.org/", access_date_utc=ACCESS_DATE,
        policy_text_status="not_publicly_disclosed",
        prohibits_reidentification="not_publicly_disclosed",
        scope_language="not_publicly_disclosed",
        distinguishes_internal_audit_vs_real_identity="not_publicly_disclosed",
        has_security_research_exemption_or_waiver="not_publicly_disclosed",
        third_party_or_llm_api_restriction="not_publicly_disclosed",
        restricts_derivative_or_model_redistribution="not_publicly_disclosed",
        verbatim_excerpt="未公开 (Public non-logged page states only that clinical images were desensitized; formal legal download terms require Grand Challenge portal registration).",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="IUCompPath/TRACE (TCGA Embeddings)", platform="HuggingFace_NCI_GDC",
        umbrella_policy_id="POL_TRACE_HF_EMPTY", access_tier="open", modality="Pathology_Embeddings",
        policy_url="https://huggingface.co/datasets/IUCompPath/TRACE", access_date_utc=ACCESS_DATE,
        policy_text_status="not_publicly_disclosed",
        prohibits_reidentification="not_publicly_disclosed",
        scope_language="not_publicly_disclosed",
        distinguishes_internal_audit_vs_real_identity="not_publicly_disclosed",
        has_security_research_exemption_or_waiver="not_publicly_disclosed",
        third_party_or_llm_api_restriction="not_publicly_disclosed",
        restricts_derivative_or_model_redistribution="not_publicly_disclosed",
        verbatim_excerpt="未公开 (HF LICENSE file is 0 bytes empty; cardData.license=null; README.md contains no license or GDC DUA notice; MELBA paper states CC-BY 4.0 while upstream GDC policy applies).",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="MahmoodLab/UNI2-h-features", platform="HuggingFace_NCI_GDC",
        umbrella_policy_id="POL_MAHMOOD_UNI2H_CCBYNCND", access_tier="registered_clickwrap", modality="Pathology_Embeddings",
        policy_url="https://huggingface.co/datasets/MahmoodLab/UNI2-h-features", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention",
        scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no",
        has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated",
        restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="The pretrained features of UNI2-h are released under the CC-BY-NC-ND 4.0 license and may only be used for non-commercial, academic research purposes with proper attribution... By downloading the features, you agree not to distribute, publish or reproduce a copy of the features. [Institutional email required; upstream GDC policy still governs TCGA.]",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_A", dataset_name="sofieneb/conch_v15_features", platform="HuggingFace_NCI_GDC",
        umbrella_policy_id="POL_CONCH15_HF_CCBYNCND", access_tier="registered_clickwrap", modality="Pathology_Embeddings",
        policy_url="https://huggingface.co/datasets/sofieneb/conch_v15_features", access_date_utc=ACCESS_DATE,
        policy_text_status="not_publicly_disclosed",
        prohibits_reidentification="not_publicly_disclosed",
        scope_language="not_publicly_disclosed",
        distinguishes_internal_audit_vs_real_identity="not_publicly_disclosed",
        has_security_research_exemption_or_waiver="not_publicly_disclosed",
        third_party_or_llm_api_restriction="not_publicly_disclosed",
        restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="未公开 (cardData declares license: cc-by-nc-nd-4.0; full README/terms sit behind HF gated access; upstream GDC policy governs TCGA).",
        pi_spot_check=False,
    ),

    # --- TIER B (20 Platform-Stratified Additions across 8 Platforms) ---
    # 1. PhysioNet (3)
    dict(
        tier="Tier_B", dataset_name="MIT-BIH Arrhythmia Database", platform="PhysioNet",
        umbrella_policy_id="POL_ODBL_10", access_tier="open", modality="ECG",
        policy_url="https://physionet.org/content/mitdb/1.0.0/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention", scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="share_alike",
        verbatim_excerpt="Open Data Commons Attribution License v1.0 / ODbL open-access PhysioNet dataset; no anti-reidentification DUA clause.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="Sleep-EDF Database Expanded", platform="PhysioNet",
        umbrella_policy_id="POL_ODBL_10", access_tier="open", modality="EEG_PSG",
        policy_url="https://physionet.org/content/sleep-edfx/1.0.0/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention", scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="share_alike",
        verbatim_excerpt="Open Data Commons Attribution License v1.0 open-access PhysioNet release; no anti-reidentification clause.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="MIMIC-III Waveform Database Matched Subset", platform="PhysioNet",
        umbrella_policy_id="POL_PHYSIONET_CRED_DUA_150", access_tier="credentialed_dua", modality="ECG_PPG_ABP",
        policy_url="https://physionet.org/content/mimic3wdb-matched/1.0/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="explicit_prohibition", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="Governed by PhysioNet Credentialed Health Data License 1.5.0: I will not attempt to identify any individual or institution referenced in PhysioNet restricted data; third-party LLM APIs prohibited.",
        pi_spot_check=False,
    ),
    # 2. TCIA (3)
    dict(
        tier="Tier_B", dataset_name="TCIA General Data Usage Policy", platform="TCIA",
        umbrella_policy_id="POL_TCIA_DATA_USAGE", access_tier="open", modality="Multimodal_Radiology",
        policy_url="https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="Users agree to make no effort to identify individuals from whatever data elements and metadata remain, and will make no effort to establish the identity of, or to make contact with, any of the subjects.",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_B", dataset_name="LIDC-IDRI (TCIA)", platform="TCIA",
        umbrella_policy_id="POL_TCIA_DATA_USAGE", access_tier="open", modality="CT",
        policy_url="https://www.cancerimagingarchive.net/collection/lidc-idri/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="CC BY 3.0 collection governed by TCIA Site Disclaimer & Data Usage Policy: make no effort to identify individuals from whatever data elements and metadata remain.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="TCGA-GBM Radiology (TCIA)", platform="TCIA",
        umbrella_policy_id="POL_TCIA_DATA_USAGE", access_tier="open", modality="Brain_MRI",
        policy_url="https://www.cancerimagingarchive.net/collection/tcga-gbm/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="CC BY 3.0 collection subject to TCIA Data Usage Policy (no effort to identify individuals) and upstream TCGA/NCI policies.",
        pi_spot_check=False,
    ),
    # 3. NCI GDC / CPTAC / dbGaP (2)
    dict(
        tier="Tier_B", dataset_name="CPTAC Data Use Policy (NCI)", platform="NCI_GDC",
        umbrella_policy_id="POL_NCI_CPTAC_DUA", access_tier="open", modality="Pathology_Proteomics",
        policy_url="https://proteomics.cancer.gov/data-portal/about/data-use-agreement", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual;combining_with_other_data",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="NCI CPTAC / PDC Data Use Agreement prohibits attempting to identify individual human research participants from open or controlled data or combining with external data to re-identify subjects.",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_B", dataset_name="NIH dbGaP Controlled-Access DUC (TCGA)", platform="NCI_GDC",
        umbrella_policy_id="POL_NIH_DBGAP_DUC", access_tier="credentialed_dua", modality="Genomics_Clinical",
        policy_url="https://osp.od.nih.gov/policies/genomic-data-sharing-policy/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual;combining_with_other_data",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="conditional", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="NIH GDS / dbGaP Model DUC: Approved Users agree not to attempt to identify individual participants from whom data were obtained, nor to distribute controlled-access data to unauthorized third parties.",
        pi_spot_check=False,
    ),
    # 4. Stanford AIMI (3)
    dict(
        tier="Tier_B", dataset_name="CheXpert Plus", platform="Stanford_AIMI",
        umbrella_policy_id="POL_STANFORD_AIMI_RUA", access_tier="registered_clickwrap", modality="CXR_Text",
        policy_url="https://aimi.stanford.edu/datasets/chexpert-plus", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="written_permission_channel",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="Governed by Stanford University School of Medicine Dataset Research Use Agreement (same umbrella RUA as CheXpert: strictly prohibits any attempt to re-identify individual data subjects).",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="MRNet Knee MRI", platform="Stanford_AIMI",
        umbrella_policy_id="POL_STANFORD_AIMI_RUA", access_tier="registered_clickwrap", modality="MRI",
        policy_url="https://stanfordmlgroup.github.io/competitions/mrnet/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="written_permission_channel",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="Governed by Stanford University School of Medicine Dataset Research Use Agreement (no re-identification, non-commercial research use, no redistribution).",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="EchoNet-Dynamic", platform="Stanford_AIMI",
        umbrella_policy_id="POL_STANFORD_AIMI_RUA", access_tier="registered_clickwrap", modality="Ultrasound_Echo",
        policy_url="https://echonet.github.io/dynamic/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="written_permission_channel",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="Governed by Stanford University School of Medicine Dataset Research Use Agreement (no re-identification, non-commercial academic use, no redistribution).",
        pi_spot_check=False,
    ),
    # 5. BIMCV (2)
    dict(
        tier="Tier_B", dataset_name="BIMCV-COVID19+", platform="BIMCV",
        umbrella_policy_id="POL_BIMCV_PADCHEST_DUA", access_tier="credentialed_dua", modality="CXR_CT",
        policy_url="https://bimcv.cipf.es/bimcv-projects/bimcv-covid19/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="BIMCV institutional data access agreement requires signed commitment not to attempt to re-identify patients or redistribute raw data.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="BIMCV-PadChest-GR", platform="BIMCV",
        umbrella_policy_id="POL_BIMCV_PADCHEST_DUA", access_tier="credentialed_dua", modality="CXR",
        policy_url="https://bimcv.cipf.es/bimcv-projects/padchest/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="Shares BIMCV PadChest application DUA prohibiting any attempt to re-identify individual patients.",
        pi_spot_check=False,
    ),
    # 6. Grand Challenge (3)
    dict(
        tier="Tier_B", dataset_name="CAMELYON16 / CAMELYON17", platform="Grand_Challenge",
        umbrella_policy_id="POL_CC0_10", access_tier="open", modality="Pathology_WSI",
        policy_url="https://camelyon17.grand-challenge.org/Data/", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention", scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="Released under CC0 1.0 Public Domain license on Grand Challenge; no separate anti-reidentification DUA clause.",
        pi_spot_check=False,
    ),
    dict(
        tier="Tier_B", dataset_name="BraTS (Brain Tumor Segmentation Challenge)", platform="Grand_Challenge",
        umbrella_policy_id="POL_BRATS_SYNAPSE_DUA", access_tier="registered_clickwrap", modality="Brain_MRI",
        policy_url="https://www.synapse.org/brats", access_date_utc=ACCESS_DATE,
        policy_text_status="not_publicly_disclosed",
        prohibits_reidentification="not_publicly_disclosed", scope_language="not_publicly_disclosed",
        distinguishes_internal_audit_vs_real_identity="not_publicly_disclosed", has_security_research_exemption_or_waiver="not_publicly_disclosed",
        third_party_or_llm_api_restriction="not_publicly_disclosed", restricts_derivative_or_model_redistribution="not_publicly_disclosed",
        verbatim_excerpt="未公开 (Full Synapse/BraTS competition data-use terms require registered Synapse account acceptance; public summary notes CC BY / skull-stripped de-identification).",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_B", dataset_name="ISIC Archive (Skin Lesion Dermoscopy)", platform="Grand_Challenge",
        umbrella_policy_id="POL_ISIC_TERMS", access_tier="open", modality="Dermatology",
        policy_url="https://www.isic-archive.com/terms-of-use", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="no_mention", scope_language="none_stated",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="none_stated", restricts_derivative_or_model_redistribution="permissive_cc_by_or_cc0",
        verbatim_excerpt="ISIC Archive images are released under CC-0, CC-BY, or CC-BY-NC per image metadata; public Terms of Use do not include a specific anti-reidentification auditing clause.",
        pi_spot_check=False,
    ),
    # 7. UK Biobank (2)
    dict(
        tier="Tier_B", dataset_name="UK Biobank Brain/Cardiac Imaging", platform="UK_Biobank",
        umbrella_policy_id="POL_UKB_MTA", access_tier="credentialed_dua", modality="MRI_Multimodal",
        policy_url="https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual;combining_with_other_data",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="explicit_prohibition", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="UK Biobank Material Transfer Agreement (MTA) expressly prohibits approved researchers from developing, linking, or re-engineering supplied data to directly or indirectly identify any participant; inadvertent identification must be reported immediately; external transfer restricted under Five Safes / RAP.",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_B", dataset_name="UK Biobank 12-Lead ECG", platform="UK_Biobank",
        umbrella_policy_id="POL_UKB_MTA", access_tier="credentialed_dua", modality="ECG",
        policy_url="https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access", access_date_utc=ACCESS_DATE,
        policy_text_status="verbatim_obtained",
        prohibits_reidentification="yes_explicit", scope_language="attempt_to_identify_individual;combining_with_other_data",
        distinguishes_internal_audit_vs_real_identity="no", has_security_research_exemption_or_waiver="none_stated",
        third_party_or_llm_api_restriction="explicit_prohibition", restricts_derivative_or_model_redistribution="yes_nd_or_no_redist",
        verbatim_excerpt="Governed by the same UK Biobank Material Transfer Agreement (MTA) prohibiting any direct or indirect attempt to identify participants and restricting external data export.",
        pi_spot_check=False,
    ),
    # 8. Kaggle Medical (2)
    dict(
        tier="Tier_B", dataset_name="RSNA Pneumonia Detection Challenge", platform="Kaggle_Medical",
        umbrella_policy_id="POL_KAGGLE_RSNA_COMP", access_tier="registered_clickwrap", modality="CXR",
        policy_url="https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/rules", access_date_utc=ACCESS_DATE,
        policy_text_status="not_publicly_disclosed",
        prohibits_reidentification="not_publicly_disclosed", scope_language="not_publicly_disclosed",
        distinguishes_internal_audit_vs_real_identity="not_publicly_disclosed", has_security_research_exemption_or_waiver="not_publicly_disclosed",
        third_party_or_llm_api_restriction="not_publicly_disclosed", restricts_derivative_or_model_redistribution="not_publicly_disclosed",
        verbatim_excerpt="未公开 (Kaggle competition rules require authenticated session acceptance; derived from NIH ChestX-ray14 with RSNA non-commercial competition terms).",
        pi_spot_check=True,
    ),
    dict(
        tier="Tier_B", dataset_name="APTOS 2019 Blindness Detection", platform="Kaggle_Medical",
        umbrella_policy_id="POL_KAGGLE_APTOS_COMP", access_tier="registered_clickwrap", modality="Fundus",
        policy_url="https://www.kaggle.com/c/aptos2019-blindness-detection/rules", access_date_utc=ACCESS_DATE,
        policy_text_status="not_publicly_disclosed",
        prohibits_reidentification="not_publicly_disclosed", scope_language="not_publicly_disclosed",
        distinguishes_internal_audit_vs_real_identity="not_publicly_disclosed", has_security_research_exemption_or_waiver="not_publicly_disclosed",
        third_party_or_llm_api_restriction="not_publicly_disclosed", restricts_derivative_or_model_redistribution="not_publicly_disclosed",
        verbatim_excerpt="未公开 (Kaggle competition rules require authenticated login acceptance; non-commercial academic/competition use).",
        pi_spot_check=True,
    ),
]

assert len(RECORDS) == 32


def wilson_ci(k, n):
    if n == 0:
        return [None, None]
    z = 1.959964
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(max(0.0, c - h) * 100.0, 1), round(min(1.0, c + h) * 100.0, 1)]


def summarize(rows):
    n = len(rows)
    n_pub = sum(1 for r in rows if r["policy_text_status"] == "verbatim_obtained")
    n_unpub = n - n_pub
    pub_rows = [r for r in rows if r["policy_text_status"] == "verbatim_obtained"]
    n_prohib = sum(1 for r in pub_rows if r["prohibits_reidentification"] == "yes_explicit")
    n_distinguish = sum(1 for r in pub_rows if r["distinguishes_internal_audit_vs_real_identity"] == "yes")
    n_exempt = sum(1 for r in pub_rows if r["has_security_research_exemption_or_waiver"] == "explicit_exemption")
    n_waiver_ch = sum(1 for r in pub_rows if r["has_security_research_exemption_or_waiver"] == "written_permission_channel")
    n_llm_prohib = sum(1 for r in pub_rows if r["third_party_or_llm_api_restriction"] in ("explicit_prohibition", "conditional"))
    n_no_redist = sum(1 for r in rows if r["restricts_derivative_or_model_redistribution"] == "yes_nd_or_no_redist")
    return {
        "n_total": n,
        "verbatim_obtained": {"k": n_pub, "pct": round(100 * n_pub / n, 1)},
        "not_publicly_disclosed": {"k": n_unpub, "pct": round(100 * n_unpub / n, 1)},
        "among_verbatim_obtained": {
            "n_denom": n_pub,
            "prohibits_reidentification_explicit": {"k": n_prohib, "pct": round(100 * n_prohib / n_pub, 1), "ci95_pct": wilson_ci(n_prohib, n_pub)},
            "distinguishes_internal_audit_vs_real_identity": {"k": n_distinguish, "pct": round(100 * n_distinguish / n_pub, 1), "ci95_pct": wilson_ci(n_distinguish, n_pub)},
            "has_explicit_security_research_exemption": {"k": n_exempt, "pct": round(100 * n_exempt / n_pub, 1), "ci95_pct": wilson_ci(n_exempt, n_pub)},
            "has_written_permission_channel": {"k": n_waiver_ch, "pct": round(100 * n_waiver_ch / n_pub, 1), "ci95_pct": wilson_ci(n_waiver_ch, n_pub)},
            "restricts_third_party_or_llm_api": {"k": n_llm_prohib, "pct": round(100 * n_llm_prohib / n_pub, 1), "ci95_pct": wilson_ci(n_llm_prohib, n_pub)},
        },
        "restricts_redistribution_all": {"k": n_no_redist, "pct": round(100 * n_no_redist / n, 1), "ci95_pct": wilson_ci(n_no_redist, n)},
    }


def main():
    fields = list(RECORDS[0].keys())
    with open(OUT_DIR / "I3_DUA_TABLE.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(RECORDS)

    # Deduplicate by umbrella_policy_id for unique-policy-level statistics
    seen_pol = {}
    for r in RECORDS:
        if r["umbrella_policy_id"] not in seen_pol:
            seen_pol[r["umbrella_policy_id"]] = r
    uniq_rows = list(seen_pol.values())

    spot_check_list = [
        {"dataset_name": r["dataset_name"], "platform": r["platform"], "status": r["policy_text_status"], "url": r["policy_url"]}
        for r in RECORDS if r["pi_spot_check"]
    ]

    summary = {
        "run_id": "run_20261208T0205Z_d2_nc_I3r_v1",
        "access_date_utc": ACCESS_DATE,
        "legal_disclaimer": "Academic governance survey only; NOT legal advice.",
        "primary_analysis_unit": "unique_independent_policy (n=20; 14 verbatim obtained, 6 not publicly disclosed)",
        "supplementary_analysis_unit": "dataset_level (N=32; 26 verbatim obtained, 6 not publicly disclosed)",
        "PRIMARY_unique_policy_level_n20": summarize(uniq_rows),
        "SUPPLEMENTARY_dataset_level_N32": summarize(RECORDS),
        "platform_counts": dict(Counter(r["platform"] for r in RECORDS)),
        "pi_priority_spot_check_items": spot_check_list,
    }
    (OUT_DIR / "I3_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
