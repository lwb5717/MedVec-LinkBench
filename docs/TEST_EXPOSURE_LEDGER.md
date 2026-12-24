# A1. 测试集暴露台账（TEST Exposure Ledger）

- **生成时间（UTC）**：`2026-12-06T15:15:28Z`
- **完整逐配置明细 CSV**：`TEST_EXPOSURE_LEDGER.csv`（共 **981** 条在 TEST 集上计算过指标的配置记录）
- **扫描范围**：Pilot (`run_20261205T1247Z_d2_pilot_v1`)、Phase 2 (`run_20261206T0104Z_d2_phase2_v1`)、Phase 3 (`run_20261206T1101Z_d2_phase3_v1`) 全部结果 JSON。

## 1. 核心裁定：各队列可否作为确认性测试集

| 队列 | 攻击侧 TEST 暴露与定位 | 防御侧 TEST 暴露与定位 | 能否作为确认性测试集？ |
|---|---|---|---|
| **NIH ChestX-ray14 (7,123 患者)** | Pilot + Phase 2 + Phase 3 累计多轮评测；Pilot 结果驱动了 Phase 2 协议改动；E2 的 H0 负样本模型在看到输出后重定义两次 | **已严重污染**：Phase 3 冒烟阶段（`p3_1_nih_smoke.py` / `p3_1b` / `p3_1c`）在 `11:06:34Z–11:58:20Z` 间于 **NIH TEST（1,426 患者）** 上连续评测了 **47 个配置**，据此筛选出 `MedUnlink v2` 配方后才于 `12:12:25Z` 锁定 `PREREGISTERED_GATES_D2_P3_FULL.json` | **否（一律标为探索性/开发集）**。确认性评估必须改用 S0 封存池（6,179 名未触碰多访视患者，C1-b） |
| **CheXpert (6,000 患者)** | Phase 2 一次评测（pre-registered P2-A2/A3），但结果中多处取 best pair/best seed 且参与了 Phase 3 设计 | **配方迁移、未在 CheXpert TEST 上调参**：`MedUnlink v2` 直接迁移自 NIH 配方，但 Gate P3-A 在 CheXpert 上**未通过**（A2 检索召回损失 `+2.69~+4.60pp` 超 2.0pp 门限） | **否（按清单第 0.5 条全部标为探索性）**。确认性评估改用 S0 封存池（24,352 名未触碰患者，C1-a） |
| **PTB-XL (2,111 多访视患者)** | Phase 2 一次评测 + Phase 3 FIX-2 归一化对照（揭露信号统计量达 0.944 > 深度跨模型 0.852） | **配方迁移、未在 PTB-XL TEST 上调参**：Gate P3-A 在 PTB-XL 上**未通过**（A1 零样本、A3 DM-InfoNCE、诊断优势、降幅条款多项未过） | **否（一律标为探索性）**。外部确认改用 MIMIC-IV-ECG v1.0（C1-c） |
| **ODIR-5K (3,034 患者)** | Pilot 暴露后在 Phase 2 增补 `CropNorm`、Phase 3 增补高通滤波对照 `FIX-1` | 未跑防御 | **否（探索性）**。眼底确认改用 GRAPE（C1-d） |

## 2. 必须原样进入补充材料的关键事实（清单 v1.2 A1 硬要求）

> **Gate P3-A（MedUnlink v2 三队列门控）唯一通过全部条款的队列正是被冒烟调参污染的 NIH 队列（1/3，未达 ≥2/3 预注册门槛）；未在其 TEST 上调参的 CheXpert 与 PTB-XL 两个队列均未通过。** 这一事实证明 NIH 上的全条款通过存在配方过拟合风险，论文中绝不宣称“三队列 Pareto 支配”，并将在补充材料中原样披露本台账摘要。

## 3. 按阶段与类别统计的 TEST 暴露计数

| 阶段 | 类别 | TEST 暴露配置数 | 是否参与后续选型/设计决策 |
|---|---|---:|---|
| Phase2 | `attacks_p2` | 457 | `NO_FIXED_ATTACK` |
| Phase2 | `defense_p2` | 93 | `YES_DESIGN` |
| Phase2 | `vec2vec_p2` | 9 | `NO_FIXED_ATTACK` |
| Phase2 | `zeroshot_p2` | 96 | `NO_FIXED_ATTACK` |
| Phase3_Full | `audit_closures` | 4 | `NO_POST_LOCK` |
| Phase3_Full | `e1_openset` | 48 | `NO_POST_LOCK` |
| Phase3_Full | `e2_bayesian` | 18 | `YES_ANALYSIS_ITER` |
| Phase3_Full | `e3_multivisit` | 3 | `NO_POST_LOCK` |
| Phase3_Full | `medunlink_v2` | 40 | `NO_POST_LOCK` |
| Phase3_Smoke | `p3_1_smoke` | 47 | `YES` |
| Pilot | `attacks` | 126 | `YES_PROTOCOL` |
| Pilot | `erasure` | 40 | `YES_PROTOCOL` |

## 4. 按队列与阶段统计的 TEST 暴露计数

| 队列 | 阶段 | 配置数 |
|---|---|---:|
| `chexpert` | Phase2 | 246 |
| `chexpert` | Phase3_Full | 13 |
| `chexpert_cv` | Phase2 | 48 |
| `multi_or_unknown` | Phase3_Full | 69 |
| `nih` | Phase2 | 207 |
| `nih` | Phase3_Full | 15 |
| `nih` | Phase3_Smoke | 47 |
| `nih` | Pilot | 100 |
| `odir` | Pilot | 66 |
| `odir_cropnorm` | Phase2 | 41 |
| `odir_cropnorm` | Phase3_Full | 1 |
| `odir_raw` | Phase2 | 41 |
| `ptbxl` | Phase2 | 72 |
| `ptbxl` | Phase3_Full | 15 |

## 5. Phase 3 冒烟阶段 NIH TEST 暴露完整清单（共 47 项，均早于 `12:12:25Z` 锁门）

| # | 配置名 | 评测时间 (UTC) | 文件路径 |
|---:|---|---|---|
| 1 | `nih__raw` | `2026-12-06T11:06:34Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__raw.json` |
| 2 | `nih__Oracle_Y_True` | `2026-12-06T11:07:24Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__Oracle_Y_True.json` |
| 3 | `nih__PathLogit_14d` | `2026-12-06T11:08:26Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathLogit_14d.json` |
| 4 | `nih__PathProb_14d` | `2026-12-06T11:09:18Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathProb_14d.json` |
| 5 | `nih__PathLogit_Noise_s0.3` | `2026-12-06T11:10:09Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathLogit_Noise_s0.3.json` |
| 6 | `nih__PathLogit_Noise_s0.5` | `2026-12-06T11:11:00Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathLogit_Noise_s0.5.json` |
| 7 | `nih__PathLogit_Noise_s0.8` | `2026-12-06T11:11:53Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathLogit_Noise_s0.8.json` |
| 8 | `nih__PathProb_QBin4` | `2026-12-06T11:12:45Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathProb_QBin4.json` |
| 9 | `nih__PathProb_QBin8` | `2026-12-06T11:13:37Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__PathProb_QBin8.json` |
| 10 | `nih__MedUnlinkV2_Proto_d0_c10_p2` | `2026-12-06T11:14:30Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_Proto_d0_c10_p2.json` |
| 11 | `nih__MedUnlinkV2_Proto_d0_c20_p5` | `2026-12-06T11:15:28Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_Proto_d0_c20_p5.json` |
| 12 | `nih__MedUnlinkV2_Proto_d16_c10_p2` | `2026-12-06T11:16:30Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_Proto_d16_c10_p2.json` |
| 13 | `nih__MedUnlinkV2_VQ_PathProb14_K32_hard` | `2026-12-06T11:17:22Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_PathProb14_K32_hard.json` |
| 14 | `nih__MedUnlinkV2_VQ_PathProb14_K32_t0.25` | `2026-12-06T11:18:17Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_PathProb14_K32_t0.25.json` |
| 15 | `nih__MedUnlinkV2_VQ_PathProb14_K64_hard` | `2026-12-06T11:19:09Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_PathProb14_K64_hard.json` |
| 16 | `nih__MedUnlinkV2_VQ_PathProb14_K64_t0.25` | `2026-12-06T11:20:05Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_PathProb14_K64_t0.25.json` |
| 17 | `nih__MedUnlinkV2_VQ_PathProb14_K128_hard` | `2026-12-06T11:20:56Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_PathProb14_K128_hard.json` |
| 18 | `nih__MedUnlinkV2_VQ_PathProb14_K128_t0.25` | `2026-12-06T11:21:51Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_PathProb14_K128_t0.25.json` |
| 19 | `nih__MedUnlinkV2_VQ_ProtoD0_K32_hard` | `2026-12-06T11:22:44Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_ProtoD0_K32_hard.json` |
| 20 | `nih__MedUnlinkV2_VQ_ProtoD0_K32_t0.25` | `2026-12-06T11:23:38Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_ProtoD0_K32_t0.25.json` |
| 21 | `nih__MedUnlinkV2_VQ_ProtoD0_K64_hard` | `2026-12-06T11:24:29Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_ProtoD0_K64_hard.json` |
| 22 | `nih__MedUnlinkV2_VQ_ProtoD0_K64_t0.25` | `2026-12-06T11:25:25Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_ProtoD0_K64_t0.25.json` |
| 23 | `nih__MedUnlinkV2_VQ_ProtoD0_K128_hard` | `2026-12-06T11:26:15Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_ProtoD0_K128_hard.json` |
| 24 | `nih__MedUnlinkV2_VQ_ProtoD0_K128_t0.25` | `2026-12-06T11:27:10Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_VQ_ProtoD0_K128_t0.25.json` |
| 25 | `nih__Raw_HardSignRFF_g2` | `2026-12-06T11:28:24Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__Raw_HardSignRFF_g2.json` |
| 26 | `nih__MedUnlinkV2_KeyedSignRFF__MedUnlinkV2_Proto_d0_c10_p2` | `2026-12-06T11:29:35Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_KeyedSignRFF__MedUnlinkV2_Proto_d0_c10_p2.json` |
| 27 | `nih__MedUnlinkV2_KeyedIoM__MedUnlinkV2_Proto_d0_c10_p2` | `2026-12-06T11:31:28Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_KeyedIoM__MedUnlinkV2_Proto_d0_c10_p2.json` |
| 28 | `nih__MedUnlinkV2_KeyedSignRFF__MedUnlinkV2_VQ_ProtoD0_K64_t0.25` | `2026-12-06T11:32:36Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_KeyedSignRFF__MedUnlinkV2_VQ_ProtoD0_K64_t0.25.json` |
| 29 | `nih__MedUnlinkV2_KeyedIoM__MedUnlinkV2_VQ_ProtoD0_K64_t0.25` | `2026-12-06T11:34:26Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_KeyedIoM__MedUnlinkV2_VQ_ProtoD0_K64_t0.25.json` |
| 30 | `nih__MedUnlinkV21_K64_t0.3_c30_p10` | `2026-12-06T11:38:25Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K64_t0.3_c30_p10.json` |
| 31 | `nih__MedUnlinkV21_K64_t0.3_c30_p10_HardTop1` | `2026-12-06T11:39:17Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K64_t0.3_c30_p10_HardTop1.json` |
| 32 | `nih__MedUnlinkV21_K64_t0.2_c50_p20` | `2026-12-06T11:40:26Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K64_t0.2_c50_p20.json` |
| 33 | `nih__MedUnlinkV21_K64_t0.2_c50_p20_HardTop1` | `2026-12-06T11:41:16Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K64_t0.2_c50_p20_HardTop1.json` |
| 34 | `nih__MedUnlinkV21_K32_t0.2_c50_p20` | `2026-12-06T11:42:22Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K32_t0.2_c50_p20.json` |
| 35 | `nih__MedUnlinkV21_K32_t0.2_c50_p20_HardTop1` | `2026-12-06T11:43:11Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K32_t0.2_c50_p20_HardTop1.json` |
| 36 | `nih__MedUnlinkV21_K64_t0.15_c80_p30` | `2026-12-06T11:44:17Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K64_t0.15_c80_p30.json` |
| 37 | `nih__MedUnlinkV21_K64_t0.15_c80_p30_HardTop1` | `2026-12-06T11:45:06Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_K64_t0.15_c80_p30_HardTop1.json` |
| 38 | `nih__MedUnlinkV21_KeyedSignRFF_g3__MedUnlinkV21_K64_t0.2_c50_p20` | `2026-12-06T11:46:13Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_KeyedSignRFF_g3__MedUnlinkV21_K64_t0.2_c50_p20.json` |
| 39 | `nih__MedUnlinkV21_KeyedSignRFF_g3__MedUnlinkV21_K64_t0.15_c80_p30` | `2026-12-06T11:47:22Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV21_KeyedSignRFF_g3__MedUnlinkV21_K64_t0.15_c80_p30.json` |
| 40 | `nih__MedUnlinkV22_Proto_c10_p1.0` | `2026-12-06T11:49:53Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV22_Proto_c10_p1.0.json` |
| 41 | `nih__MedUnlinkV22_Proto_c10_p1.0_VQ64_t0.25` | `2026-12-06T11:50:47Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV22_Proto_c10_p1.0_VQ64_t0.25.json` |
| 42 | `nih__MedUnlinkV22_KeyedSignRFF_g2.5__MedUnlinkV22_Proto_c10_p1.0_VQ64_t0.25` | `2026-12-06T11:51:58Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV22_KeyedSignRFF_g2.5__MedUnlinkV22_Proto_c10_p1.0_VQ64_t0.25.json` |
| 43 | `nih__MedUnlinkV22_Proto_c25_p1.5` | `2026-12-06T11:53:02Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV22_Proto_c25_p1.5.json` |
| 44 | `nih__MedUnlinkV22_Proto_c25_p1.5_VQ64_t0.25` | `2026-12-06T11:53:57Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV22_Proto_c25_p1.5_VQ64_t0.25.json` |
| 45 | `nih__MedUnlinkV22_KeyedSignRFF_g2.5__MedUnlinkV22_Proto_c25_p1.5_VQ64_t0.25` | `2026-12-06T11:55:09Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV22_KeyedSignRFF_g2.5__MedUnlinkV22_Proto_c25_p1.5_VQ64_t0.25.json` |
| 46 | `nih__MedUnlinkV2_KeyedSignRFF_g2.5__ProtoC20_VQ64_b0.0` | `2026-12-06T11:57:05Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_KeyedSignRFF_g2.5__ProtoC20_VQ64_b0.0.json` |
| 47 | `nih__MedUnlinkV2_KeyedSignRFF_g2.5__ProtoC20_VQ96_b0.15` | `2026-12-06T11:58:20Z` | `runs/run_20261206T1101Z_d2_phase3_v1/results/p3_1_smoke/nih__MedUnlinkV2_KeyedSignRFF_g2.5__ProtoC20_VQ96_b0.15.json` |
