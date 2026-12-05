# 按 IEEE TQE 标准的审稿意见（针对本文件夹的 11/16 版本）

日期：2026-11-23
稿件：本文件夹的 `main.tex` + `hardware_section.tex`。修改前的版本在 `before_20261123/`。

## 1. 总体结论

按 TQE 标准，结论是 **Major revision（大修）**。比 11/05 版本好不少：三节点硬件实验、带噪/无噪对照、本地模拟对照都加强了硬件部分。

主要优点：
- ACOPF → 凸二次子问题 → Ising 能量，整条映射是显式的，可以核对。
- 所有结果都在原始非线性方程上检验，没有只报代理能量。
- 硬件部分有固定网格对照、无噪本地模拟、带/不带 TNC 两种闭环，也如实报告了负面结果（两节点 coarse 第 11 轮后回升）。
- 三节点的 IBM coarse 闭环在约 20 轮内与无噪模拟基本重合，不用 TNC 就到了 1.8×10⁻⁵。这是最能说明"量子采样器真的在驱动外层循环"的结果。本轮已把它作为硬件节的第一个关键结果。

## 2. 主要问题（Major）

### M1. 量子部分的贡献仍需更硬的证据
- 加 TNC 后，IBM 和本地模拟每一轮接受的点完全相同（两节点、三节点都是）。审稿人会说：最终精度和量子硬件无关。正文已明确写出这一点。
- 两节点 coarse-only 对照（均匀分布、关掉势能，各 35 轮）是现成数据：最好残差 2.2×10⁻² 和 1.4×10⁻²，比 QHD 的 6.9×10⁻⁴ 高 20 倍以上；从第 8 轮起 QHD 每轮最低。**本轮已按你的确认用蓝色加入**（摘要、硬件节、讨论、结论）。
- **三节点缺 coarse-only 对照。** 建议补跑均匀分布和关掉势能的三节点 coarse-only 闭环。这两种分布与势能无关，各提交一个大 shot 数的作业就能复用，QPU 成本很低。
- **三节点固定网格是用理想模拟筛选出来的**（正文已写明），审稿人会担心挑数据。建议在几个未经筛选的轮次上重复固定网格对比，或者说明筛选规则。
- **三节点势能只保留了 Walsh 展开的常数项和一阶项**，相对 RMS 误差 56.3%。这基本是可分离势能，审稿人会问它是否还算 QHD。建议讨论这一近似，或者再加一个保留二阶项的线路作对比。
- "26 个最低能量点"这个命中定义需要说明来源。26/256 ≈ 最低 10%，正文已写成 "about the lowest tenth"，请确认这是原本的定义。

### M2. 子问题是凸的，为什么用 Ising 求解器？（最可能决定录用）
- 由式 (24)，H_k 正定，每个子问题都是有界凸 QP。审稿人一定会要求对照："同一外层循环里，用精确 QP 求解器替换 SB"。
- 建议三组对照（5 个系统 × 5 个种子，报告轮数、残差、墙钟时间）：(a) Gurobi/OSQP 精确解 QP；(b) 盒内随机网格提议 + TNC；(c) 不要提议，直接在 x_k 上做 TNC。原文件夹的 3 节点脚本里已有 `solve_subproblem_gurobi`。
- 本轮已加一句：H_k 是增广拉格朗日 Hessian 的 Gauss–Newton 近似，丢掉的曲率由非线性修正补回。

### M3. 相关工作需要补（检索结果，需你核实）
- Kaseb 等 AQOPF：PF/OPF 转 QUBO，在 D-Wave、混合求解器和 Fujitsu Digital Annealer 上测试 4–1354 节点（arXiv 2505.15978）。规模远大于本文，必须引用并说明区别。
- RTDS 与退火的硬件在环（arXiv 2505.13356）；QAOA 与退火在 AC 潮流上的对比（arXiv 2510.13378）；VQLS/HHL 求解 OPF（arXiv 2412.06177）；变分 OPF（arXiv 2509.00341）。
- Wu 等 [17]：据新闻稿含 Texas7k 子问题（530 个变量），正文要说明与它的区别。
- 本文的独特点可以这样写：原始 AC 方程上的残差级可行性、闭式接口、门模型硬件上的闭环 QHD。

### M4. 统计设计
- 宽束比较、TNC 基线、30 节点都只有一次运行。硬件每种配置也只有一次。
- 5 个种子只改变 SB 的随机性，初始点固定；图 3 里前约 70 轮各种子几乎重合。
- 没有墙钟时间。每轮 SB 用 4096 个 agent、最多 42000 步。
- 建议：增加不同初始点；报告墙钟时间和函数评估次数；硬件闭环至少重复 3 次。

### M5. 硬件报告还缺 TQE 常见的内容
- 运行时的校准数据（各比特的 T1/T2、读出误差、两比特门误差）。三节点 plan 里只存了校准时间（2026-11-11 05:07），没有数值。
- 软件版本：三节点结果文件记录了 qiskit 2.3.1、qiskit-ibm-runtime 0.50.0、qiskit-aer 0.17.2，建议写进正文（两节点那次的版本请核对）。
- 转译设置（optimization level、layout/routing）、是否用误差缓解或动态去耦。
- 完整输出直方图与理想分布对比。本轮已用蓝色加入：两节点 QHD 命中率从理想的 36.6% 降到 24.3%，总变差距离 0.33；三节点浅线路保留了大部分理想命中率（56.2% → 50.0%）。这个"深 vs 浅"的对比是很好的工程结论。
- 对照线路比 QHD 浅（表 VII 已列），最好补深度匹配的对照。

### M6. 电力系统模型
- 支路模型没有变压器分接头和移相器，而 IEEE 14/30 节点有。建议实现完整 π 模型（直角坐标下仍是二次的，接口不变），否则算例应称为 "modified"。
- 5/9/14 节点的参考成本是存档值，没核实是否同一模型（同模型上的 TNC 基线成本略低于它）。原文写的 "numerical solutions of the same model" 已改为 "stored reference values"。
- 请写明电压幅值和线路容量限制是怎么进入的（推测是 V^sq、S^sq 的上下界）。

### M7. 新颖性表述
- 线性化增广拉格朗日加近端项是经典做法（Gauss–Newton / Levenberg–Marquardt）。建议引用标准教材，例如 Nocedal & Wright 的 *Numerical Optimization*，把新颖性放在"与离散/量子提议和残差级修正的结合，以及硬件闭环"上。
- 可以加一个关于外层收敛的讨论性 remark（盒子收缩与 inexact ALM 的关系），不要声称证明。

## 3. 图的问题（需要重画，本轮未改）
- **图 2（3 节点诊断）和表 IV 不一致**：图中的运行 max|h| 一直停在约 10⁻⁴，表 IV 中 3 节点混合方法达到 2.6×10⁻⁶。建议换成同配置的运行；同时统一 "standard"/"reference"、"Iteration"/"outer round"，并加 (a)–(d) 面板标签。
- **图 4**：可以加上两节点两个对照的 coarse-only 曲线，正好对应新加的蓝色结论。`plot_hardware_trajectories.py` 读两个 CSV 画图，加两条曲线只需在 CSV 里加对照数据。不要运行 `build_hardware_update.py`，它会覆盖 main.tex。

## 4. 本轮已改
1. **私人仓库地址**："djzts/OPF-python-SC"、commit 88d32bb、snapshot 53f28f1 全部删除。正文里所有 code font 都已去掉：`scipy.optimize.minimize`、`eps`、`maxfun` 删除或改写，ibm_marrakesh 用正体。参考文献里的 URL 是正常引用格式，保留。
2. **Overleaf 压缩包** `ACOPF_2026_Overleaf.zip` 已用新的 tex 重建，里面不再有仓库信息；旧包在 `before_20261123/`。
3. **`main.docx` 未更新**，里面仍有仓库和 commit 号。发给别人之前请重新生成或删除。
4. **符号冲突**：Ψ（波函数 vs 修正目标）→ 修正目标改为 𝓛ᵏ_μ；J/h（Jacobian/残差 vs Ising 系数）→ Ising 系数改为 β、γ；M（网格点数 vs SB 矩阵）→ SB 矩阵改为 W；硬件节的 r（每坐标点数）→ M，和一元编码的 r 区分开。
5. 硬件轮次从 1 开始，窗口公式用从 0 开始的 k → 改写为"在第 k+1 轮"。
6. 删掉了没有定义的 "88 [87,144]"。
7. 按 PaperSpine fork 3 的写法重写：
   - 简单句，句长中位数 14 词；
   - 结果段落按"引子（To test…, we…）→ 图/表展示什么 → 1–2 个关键结果 → 分析"组织；
   - 图标题只保留正文没有的信息；
   - 结论按三条贡献写，不重复数字，以 "In general…" 收尾；
   - 删掉了只重复结果的 "Interpretation of the Numerical Results" 小节。
8. 摘要：去掉了两个最终残差数字（表 IX 里有），加入两节点 coarse-only 对照结论（蓝色）。

## 5. 如果投 TQE
- 换 TQE 模板；摘要 150–250 词（现在 197 词）；按 2020 版模板，关键词是 3–4 个（现在 7 个）。
- 题目里的 "Hardware Validation" 对简化的两、三节点问题偏强，建议改成 "Hardware Demonstration"。

## 6. 建议的工作顺序
1. M2 精确 QP / 无提议对照。
2. 三节点 coarse-only 对照（M1），重画图 4 加入对照曲线，重画图 2。
3. 硬件细节：校准、版本、转译（M5）。
4. 补引用、改写定位段（M3）。
5. 支路模型加分接头，或改称 modified（M6）。
6. 不同初始点、墙钟时间、硬件重复（M4）。

## 检索来源（2026-11-23，未逐篇打开，需核实）
- AQOPF：https://arxiv.org/abs/2505.15978
- RTDS + 退火硬件在环：https://www.arxiv.org/pdf/2505.13356
- QAOA 与退火的 AC 潮流对比：https://arxiv.org/abs/2510.13378v2
- VQLS/HHL OPF：https://arxiv.org/abs/2412.06177v1
- 变分 OPF：https://arxiv.org/html/2509.00341v1
- AL-QHD 新闻稿（Texas7k）：https://quantumzeitgeist.com/quantum-hamiltonian-descent-accuracy/
- TQE 模板（2020 版）：https://arxiv.org/html/2312.04707v1
- TQE 简介：https://ieeephotonics.org/publications/transactions-on-quantum-engineering/
