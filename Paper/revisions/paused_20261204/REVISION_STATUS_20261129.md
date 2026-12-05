# 投稿修订状态（2026-11-29）

主稿是本目录的 `main.tex`。保留原稿的备份位于 `revision_ablation_20261129_*` 和 `revision_submission_20261129_*`。

## 已写入并编译的内容

- VI-F：200-run matched proposal 消融及结果表；摘要、贡献、VIII-A 和结论按“SB 没有普遍胜出，贡献是 LALM 接口及可插拔 proposal 引擎”重写。
- 2–14-bus 的 cost gap 全部改用原生直角坐标模型上的 IPOPT reference。旧 width-1 表、五种子表、硬件结果表与相关图的 gap 已从完整精度目标值重算。原始 stored-reference 结果文件未改写。
- 新增 VI-A 指标表，区分 r_inf / r2、best / final、阈值到达以及硬件命中率。
- 增加原始 ACOPF 最终点的一阶 KKT 诊断，区分 primal、stationarity 和 complementarity；它不同于子问题 QP 的 KKT 门槛。消融 200 个终点、旧五种子 25 个终点、硬件/本地 10 个选定点、30-bus 两个 continuation 终点均已审计。它使用固定 primal 点上的拟合 dual，不声称全局最优。
- VII-D：离线资源表、QHD 电路块图、voltage-reduced 14-bus（52 qubits）及 full 14-bus（344 qubits）的结构性外推。大规模 Walsh 行只是逻辑模板，不是原生 ACOPF 势能已被准确实现的证据；不包含路由或纠错成本。
- 明确当前硬件流程已经经典枚举全部 grid，经典算法能直接选出 grid 最优点；仅对采样点做 profiling 的扩展还需要另行解决势能构造及近似误差。
- 标题改成 Hardware Demonstration；摘要明确 30-bus 尚未达标；数值算法及 Fig. 1/2 改用 SB 命名。
- 删除 Discussion 中的蓝色新增句；明确 b_a 是所采用模型的每端 charging 电纳，并披露代码直接解释输入 charging 字段、不自动将 MATPOWER 的总 charging 除二。未修改残差模型或原实验。
- 增加 ACOPF 入门段落和真实量子硬件潮流工作的引用，保护 Hamiltonian、Lagrangian、CVQLS、DC、Benders 等参考文献词的大小写。
- 核对 beam 代码后，描述改为实际的“多个 primal centers、共享 multiplier vector”，避免声称未实现的每-parent 独立 dual。

## 正在补跑，不能标记为完成

原 Table III/IV（现在因新增指标表已重新编号）的五初始点重复统计，以及 wall-clock / TNC merit evaluation 数：

- TNC penalty baseline：25/25 已完成。
- 原单阶段 SB/beam：共 45 个正式 run。14-bus 五种 beam/refinement 配置各五个点，共 25 个；其余四个系统的 width-1 SB+TNC 各五个点，共 20 个。14-bus width-1 的五个 run 同时用于两张表，不重复计数。
- 根据用户明确选择，保留原表单阶段配置、rho_max=512、固定 r=25、4096 agents、42000 steps、seed=42 和原始默认数值路径。只换用消融保存的五个初始点，不加 policy C。
- 发现初始复用 loader 会启用 float64 bridge 后，已停止并排除这批预实验；结果和旧源码保留在新实验目录，不混入正式统计。修正后的原生路径已通过与原始 solver 的两轮逐位回归（78 个浮点值）。TNC baseline 不受该 loader 影响，25 个 run 保留复用。
- 正式 GPU smoke：443196；默认路径回归：443197；完整 GPU 数组：443198（最多16卡）；完成后验证报告：443199。旧预实验数组443122为主动取消，不是正式协议的失败 run。
- 完成后会自动验证历史和检查点、审计终点，收集结果并按 manuscript hash 条件更新两张表及其解释、编译并渲染 PDF。若作者在等待时编辑源文件，自动更新会停止，不覆盖作者修改；最终页面仍需人工目视检查。

## 明确未做

按用户“除第3项外”的范围，没有提交新的硬件 job，没有新增未经筛选的 grid 命中率实验，也没有增加 noisy-simulator 实验。Fig. 4 的原绘图轮数范围保留；只统一其 IPOPT gap 分母。

## 数据及程序位置

- 已完成消融：`E:/ZZQ_python_script/OPF_data/OPF-python/results/ablation_exactqp/`
- 本轮新结果：`E:/ZZQ_python_script/OPF_data/OPF-python/results/paper_revision_20261129/`
- 正式 beam 结果在 `beam_legacy/`；`beam/` 是已排除的 float64 预实验。
- 本轮论文修改、结果生成与编译脚本：`E:/ZZQ_python_script/OPF_data/OPF-python/output/paper_ablation_revision_20261129/`

当前 PDF 是包含已完成文字修改的工作稿；两张重复实验统计表需待新 run 完成后更新，不能据此宣称全部投稿修订已完成。
