# A2. 门控与分析变更台账（Gate & Analysis Change Ledger）

- **Run ID**: `run_20261206T1515Z_d2_nc_A_v1`
- **生成时间（UTC）**: `2026-12-06T15:17:00Z`
- **核对源文件（只读）**：
  1. Phase 2 门控：`/2020900074/MAP/EvidenceFP/runs/run_20261206T0104Z_d2_phase2_v1/PREREGISTERED_GATES_D2_P2.json`（锁定时间 `2026-12-06T01:04:51Z`）
  2. Phase 3 冒烟门控：`/2020900074/MAP/EvidenceFP/runs/run_20261206T1101Z_d2_phase3_v1/PREREGISTERED_GATES_D2_P3.json`（锁定时间 `2026-12-06T11:02:00Z`）
  3. Phase 3 全量门控：`/2020900074/MAP/EvidenceFP/runs/run_20261206T1101Z_d2_phase3_v1/PREREGISTERED_GATES_D2_P3_FULL.json`（锁定时间 `2026-12-06T12:12:25Z`）
  4. Phase 3 工程与分析回执：`/2020900074/MAP/EvidenceFP/runs/run_20261206T1101Z_d2_phase3_v1/RECEIPT_P3.md`（生成时间 `2026-12-06T15:02:55Z`）

---

## 1. 三版门控文件逐条变更对照表

| 变更维度 | Phase 2 (`01:04:51Z`) | Phase 3 冒烟 (`11:02:00Z`) | Phase 3 全量 (`12:12:25Z`) | 变更发生前已经看到的结果 | 方法学性质与披露要求 |
|---|---|---|---|---|---|
| **诊断 AUC 损失上限（无密钥/Proto 档）** | `<= 2.0 pp`（C2） | `<= 2.0 pp`（U1，目标 `<= 1.5 pp`） | **放宽至 `<= 2.5 pp`**（A3 Proto 条款，NIH 目标 `<= 2.0 pp`） | Phase 2 C2 全败（损失 `2.7–6.8 pp`）；Phase 3 冒烟 `Proto_c20_p5` 在 NIH TEST 测得 `+1.95 pp` | **事后放宽**：必须标为探索性门槛，确认阶段（Track C2）不得继续放宽 |
| **诊断 AUC 损失上限（带密钥档）** | `<= 2.0 pp`（C1） | `<= 2.0 pp`（U1） | **放宽至 `<= 4.5 pp`**（A3 Keyed_Strong 条款） | Phase 2 C1 全败（损失 `2.5–12.2 pp`）；Phase 3 冒烟 `ProtoC20 + VQ64 + SignRFF_g2.5` 在 NIH TEST 测得 `+3.89 pp`（另种子可能达 `4.46 pp`） | **明显事后放宽（2.0 → 4.5 pp）**：在 Methods 与补充材料中明确披露为看到冒烟权衡后设定的探索性工作点 |
| **检索 Recall@10 损失上限** | `<= 3.0 pp`（C1） | 收紧至 `<= 2.0 pp`（U2） | 维持 `<= 2.0 pp`（A2） | NIH 冒烟 `R@10` 损失 `-1.23 ~ 0.00 pp`（反升） | CheXpert 最终以 `+2.69 ~ +4.60 pp` **未通过** A2，已如实记 `FAIL` |
| **检索 MAP@10 损失上限** | 未入 C1 硬门（仅要求修复 2D bug 断言 `<= 1.0`） | 新增 `<= 2.0 pp`（U3） | **放宽至 `<= 2.5 pp`**（A2） | 冒烟中个别变体 `MAP@10` 损失在 `0.6–2.3 pp` 之间 | 注意边缘单元：NIH `Keyed_Strong s20261207` 实测 `+2.52 pp`（单种子超 `2.5 pp`，3 种子均值 `+1.79 pp` 在内） |
| **带密钥隐私主指标** | **自适应跨密钥攻击**（CCA / RBF-KCCA / InfoNCE 均重训）**`<= 0.56`**（C1） | 同病匹配 `DM-Neg` 自适应最坏 **`<= 0.56`**（P1）+ 全阴性距 `Oracle_Y_True <= +0.05`（P2）+ 零样本 `<= 0.53`（P4） | **拆分并将零样本 `<= 0.54` 提为 A1 条款**；自适应条款拆为：vs `BioHash/IoM` 降 `>= 10 pp` + `DM-Neg` 仅限 **`InfoNCE <= 0.58`**（去掉了 CCA/KCCA `<= 0.56` 绝对上限！） | 冒烟中 `ProtoC20 + VQ64 + SignRFF_g2.5` 在 NIH TEST 测得：零样本 `0.509`、`DM-Neg InfoNCE = 0.540`、但 `DM-Neg CCA = 0.584`、`all-neg CCA = 0.614`；且 Phase 2 已显示 `BioHash / IoM` 自身零样本即为 `~0.51` | **严重指标弱化与替换（HARKing 风险）**：① `BioHash/IoM` 零样本本就 `0.51`，A1 不能区分方法优劣；② 去掉了自适应 CCA/KCCA 绝对上限并放宽 `DM-Neg InfoNCE` 到 `0.58`。**处置**：Track C4 恢复**自适应配对攻击（CCA / KCCA / InfoNCE 最坏值）**为主隐私指标 |
| **无密钥档 vs 基线要求** | 较全部 4 族擦除与 DP-Gaussian 降幅 `>= 0.10` 且 CI 排零（C2） | 严格支配全部 Phase 2 基线（P3） | 去掉 `>= 0.10` 固定降幅硬门槛，仅要求配对 95% CI 排零（A3 Proto） | 冒烟中 `Proto_c20_p5` 已远超 `INLP/LEACE/RLACE/PERSON_R16/DP_s0.05`（`+16.6~+24.6 pp`） | 虽实测均超 `0.15`，仍须如实记录门槛定义变动 |
| **跨队列通过数要求** | NIH 与 CheXpert 两库（全过） | `>= 2/3` 队列（NIH/CheXpert/PTB-XL） | `>= 2/3` 队列 | 仅在 NIH 跑过冒烟 | **实测仍 FAIL（1/3，仅被污染的 NIH 通过）**，未作事后放宽，如实裁定 `PARTIAL_DIAGNOSE` |
| **攻击门控（P2-A / P2-B）** | A1 margin `>= +0.18`；B1 CropNorm 降 `>= 0.05`；B2 PWCCA `rho_within >= 0.72` & `rho_pooled >= 0.75` | 未改动（Phase 2 锁定原判 `PARTIAL_PASS / FAIL`） | 未改动 | Phase 2 实测 A1 margin `+0.150` FAIL、B1 InfoNCE `-0.049` FAIL、B2 `rho=0.469/0.566` FAIL | **零事后修改**：全部原始 FAIL 保持原判，不重判、不放宽 |

---

## 2. Phase 3 执行过程中的分析自由度与工程变更记录（出处：`RECEIPT_P3.md`）

以下变更发生在 Phase 3 执行期间（已由 `RECEIPT_P3.md` 如实记录），须全部写入论文补充材料 Methods 披露节：

1. **E2 贝叶斯侧信道负样本模型（$H_0$）在看到结果后重定义两次**（`13:24–13:42Z`）：
   - **初版**：使用 5 倍匹配负样本池拟合 $H_0$ → 产生 Laplace 平滑下限伪影（性别不匹配反得 `+1.6 LLR`）；
   - **第二版**：改为 1:1 匹配负样本拟合 $H_0$ → 年龄匹配负样本生成器导致 8–15 岁年龄差出现 `+3.8 LLR` 伪影，破坏图库排序；
   - **终版**：将 $H_0$ 重定义为**一般陌生人群体随机跨患者 1:1 配对**（全量删除旧输出并重跑，元数据写入 `results/e2_bayesian/e2_llr_table_meta.json`）。
   - **影响**：属于探索性分析迭代；由于 E2 最终显示病种标签增量 `<= 0.002 AUC`、罕见病放大不成立，该迭代未制造虚假阳性，但必须在补充材料完整披露。
2. **E1b 开放集重采样随机种子变更**（`13:13–13:18Z`）：
   - 初版使用 Python 内置 `hash()`（跨进程随机化，不可复现），修复为确定性 `zlib.crc32`。
3. **边缘通过/临界单元清单（原样保留，不挑选种子）**：
   - NIH `MedUnlinkV2_Keyed_Strong s20261207`：`MAP@10` 损失 **`+2.52 pp`**（门限 `2.50 pp`，单种子越界，3 种子均值 `+1.79 pp` 在门内）；
   - CheXpert `MedUnlinkV2_Keyed_Bal s20261207`：VQ 最小簇大小 `min_fit_cluster = 4`（低于典型 k-匿名期望）；
   - PTB-XL `MedUnlinkV2_Keyed_Strong s20261208`：vs `BioHash` 降幅 `+9.7 pp`（低于 `10.0 pp` 门限），且诊断优势 `+1.0~+1.7 pp`（低于 `4.0 pp` 门限），已如实判 FAIL；
   - Phase 2 多处攻击汇总曾报告 best-seed / best-pair，清单 v1.2 Track B4 与 B8 已规定**主文全面改为 3 种子均值与预先指定模型对**。

---

## 3. 论文披露口径（供 Track G Methods 与补充材料直接引用）
- 所有 Pilot / Phase 2 / Phase 3 结果（含 NIH / CheXpert / ODIR / PTB-XL）统一明确标注为**探索性（exploratory）**；
- 明确披露 Phase 2 → Phase 3 防御门控在观察到 Phase 2 全败及 NIH 冒烟结果后的全部调整细节，以及 Gate P3-A 仅在被调参的 NIH 队列通过、在 CheXpert/PTB-XL 上均未通过的事实；
- 确认性阶段（Track C2）将在 OSF 公开预注册全部冻结配方、主指标（**自适应配对攻击**为主、零样本为次）及双重结局写作方案，**预注册之后绝不改动任何阈值或指标**。
