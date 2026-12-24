# Dataset Access & Governance Compliance (`MedVec-LinkBench v2.0`)

No raw medical images, ECG waveforms, patient-level records, or subject identifiers are included in this repository. All five analyzed datasets are publicly released, previously de-identified cohorts available directly from their official repositories:

| Cohort | Modality | Role in Study | Official Repository / DOI | License |
|---|---|---|---|---|
| **NIH ChestX-ray14** | Chest radiography | Exploratory AP↔PA ($N=7{,}123$) & Confirmatory sealed same-view ($N=6{,}179$) | https://nihcc.app.box.com/v/ChestXray-NIHCC | Public domain / NIH CC |
| **MIMIC-IV-ECG v1.0** | 12-lead ECG | Confirmatory cross-cart ($N=10{,}000$) & Temporal-separation ($N=40{,}000$) | https://doi.org/10.13026/4nqg-sb35 | ODbL v1.0 |
| **GRAPE** | Longitudinal retinal fundus | Direct replication ($N=144$ patients, $631$ images, 3 cameras) | https://doi.org/10.6084/m9.figshare.c.6406319.v1 | CC0 1.0 |
| **PTB-XL v1.0.3** | 12-lead ECG | Exploratory ($N=2{,}111$) & Source-site FIT for zero-shot transfer | https://doi.org/10.13026/x4td-x982 | CC BY 4.0 |
| **ODIR-5K** | Bilateral retinal fundus | Exploratory ($N=3{,}034$) & Source-site FIT for Tier-2 transfer | https://odir2019.grand-challenge.org/ | Public challenge release |

### Intentionally Excluded / Governance-Held Cohorts
- **MIMIC-CXR** (PhysioNet Credentialed DUA v1.5.0) and **PadChest** (BIMCV DUA): Intentionally excluded due to explicit non-linkage and/or third-party API clauses.
- **CheXpert sealed holdout** ($N=24{,}352$ patients): Cryptographically sealed (`SEALED_HOLDOUT_MANIFEST.json`, SHA-256 `57f43fc705ea3aab0a2c668ac32c8e1759ff36375938179ae841c7c482f5f941`) and held completely untouched (`0` reads verified across `1,143` post-registration files) pending written Research Use Agreement clarification from Stanford AIMI.
