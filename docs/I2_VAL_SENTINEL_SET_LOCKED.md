# I2 Blind Validation Sentinel Set (LOCKED) — Track I2r

> **Status**: **LOCKED 2026-12-08 (UTC)**. Compiled by agent under PI delegation (`"你作为一个独立agent…就你来完成"`). Treat as **BLIND** for the executing agent.
> **Binding gate**: after supplemental search is locked (see `I2_SUPPLEMENTAL_SEARCH_STRINGS_LOCKED.md`), recall on **this set must be ≥ 90%**. If `Val` recall `< 90%`, execution halts immediately (per `I2_AMENDED_PROTOCOL.md` §1.2).
> **Disjointness from Dev-10**: every entry below is disjoint from `Dev-10` (cross-checked by title, DOI, and arXiv ID on 2026-12-08).
> **Eligibility**: 2018–2026; medical imaging **or** physiological signals; **empirical** re-identification / linkage / anonymization-de-identification evaluation.
> **Verification**: every DOI / arXiv ID below was live-verified via web search on 2026-12-08. No fabricated citations.

---

## Core Set (11 papers, all empirical)

| # | Study (Year) | Modality / Task | DOI / arXiv (verified 2026-12-08) |
|---|---|---|---|
| V1 | Schwarz et al. (2023), *A face-off of MRI research sequences by their need for de-facing*, NeuroImage 276:120199 | Brain MRI defacing / re-id | `https://doi.org/10.1016/j.neuroimage.2023.120199` |
| V2 | Macpherson et al. (2023), *Patient Reidentification from Chest Radiographs: An Interpretable Deep Metric Learning Approach and Its Applications*, Radiology: Artificial Intelligence 5(6):e230019 | Chest X-ray patient re-id | `https://doi.org/10.1148/ryai.230019` |
| V3 | Tian et al. (2025), *Semantic versus Identity: A Divide-and-Conquer Approach towards Adjustable Medical Image De-Identification*, ICCV 2025 | Chest X-ray de-id (defense) | `https://arxiv.org/abs/2507.21703` |
| V4 | Ghaffary & Moghaddam (2025), *Privacy-aware knowledge distillation for retinal scans de-identification through adversarial perturbations*, Image and Vision Computing | Fundus de-id (defense) | `https://doi.org/10.1016/j.imavis.2025.105849` |
| V5 | Macierzanka et al. (2025), *Siamese neural network-enhanced electrocardiography can re-identify anonymized healthcare data*, Eur Heart J Digit Health 6(3):417–426 | ECG re-id | `https://doi.org/10.1093/ehjdh/ztaf011` |
| V6 | Zhu et al. (2026), *When PPG Meets ECG: Uncovering the Risks of Cross-Modal Biometric Matching*, IEEE CHASE 2026 | ECG/PPG cross-modal linkage | `https://doi.org/10.1109/CHASE69719.2026.00030` |
| V7 | *TransECG: Leveraging Transformers for Explainable ECG Re-identification Risk Analysis* (2025) | ECG re-id | `https://arxiv.org/abs/2503.13495` |
| V8 | Aguelal & Palmieri (2025), *ECG De-Anonymization: Real-World Risks and a Privacy-by-Design Mitigation Strategy*, IEEE CBMS 2025 | ECG de-anonymization attack | `https://doi.org/10.1109/CBMS65348.2025.00095` |
| V9 | Tian et al. (2025), *Towards All-in-One Medical Image Re-Identification* (MaMI), CVPR 2025 | Multi-modality foundation-model re-id | `https://arxiv.org/abs/2503.08173` |
| V10 | Engelmann et al. (2026), *Matters Arising: Near-identical images, not foundation models, explain purported re-identification of patients from medical imaging*, npj Digit Med | FM re-id re-analysis (empirical) | `https://doi.org/10.1038/s41746-026-02440-9` |
| V11 | Holub et al. (2023), *Privacy risks of whole-slide image sharing in digital pathology*, Nat Commun 14:2577 | Pathology WSI privacy | `https://doi.org/10.1038/s41467-023-37991-y` |

## Buffer (NOT counted toward the ≥10 empirical gate)

| # | Study (Year) | Modality / Task | DOI | Note |
|---|---|---|---|---|
| B1 | Santos et al. (2026), *Cautious optimism on foundation models in medical imaging: balancing privacy and innovation*, npj Digit Med | Commentary / perspective | `https://doi.org/10.1038/s41746-026-02533-5` | Non-empirical; do NOT use in the ≥10 gate |

## Explicitly Excluded (rationale)

- Schwarz et al. (2021), *Changing the face of neuroimaging research…*, `10.1016/j.neuroimage.2021.117845` — **this DOI IS Dev-10 #5** (excluded to preserve disjointness).
- `arXiv:2508.15850` (*Linkage Attacks Expose Identity Risks in Public ECG Data Sharing*) — already cited as a comparison in the manuscript; not blind.

## Modality coverage (vs. Dev-10 gap types)

Brain MRI defacing (1) · Chest X-ray re-id + defense (2) · Fundus defense (1) · ECG (4) · Multi-modality FM (1) · FM re-analysis (1) · Pathology (1).
