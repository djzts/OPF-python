# Exact-QP 消融：最终结果解读

200/200 个 run 全部完成，无失败 run。原始历史、检查点及自动生成的 SUMMARY.md、表格和图均予以保留，本文件补充基于完整数据的判断。

## 对论文问题的直接回答

**这组实验不支持“SB 普遍优于精确 box-QP 求解器”，也不支持把 SB 作为该严格凸子问题的必要解法。** 开启相同 TNC refinement 后，SB 在部分系统的历史最佳残差或阈值到达率上有优势，但连续 exact proposal 通常以更低每轮耗时得到相近或更好的最终残差。9-bus 的优势也可由 snapped 复现，因此不能据此归因于 SB 特有的候选多样性。

以下均为每种方法相同五个初始点的统计；最终残差取最后实际迭代点，区别于历史最佳点。

| 系统 | SB 最终 r2 中位数 | exact 最终 r2 中位数 | snapped 最终 r2 中位数 | exact_perturbed 最终 r2 中位数 |
|---|---:|---:|---:|---:|
| 2 | 1.024e-6 | 1.006e-6 | 1.157e-6 | 1.006e-6 |
| 3 | 1.560e-6 | 1.004e-6 | 1.875e-6 | 1.004e-6 |
| 5 | 5.346e-6 | 1.002e-6 | 5.677e-6 | 1.002e-6 |
| 9 | 8.870e-6 | 1.280e-5 | 8.764e-6 | 1.280e-5 |
| 14 | 1.363e-5 | 1.071e-5 | 1.359e-5 | 1.071e-5 |

开启 refinement 时：

- 2、3-bus：SB 的历史最佳 r2 在与 exact 的五对比较中均较低，但 exact 的最终残差中位数较低。不能把 best 优势写成 final 优势。
- 5-bus：exact 在五对比较中均有更低的 best r2；其最终残差中位数约为 SB 的 1/5.34。
- 9-bus：SB 五个初始点均曾达到 r2≤1e-5，exact 为 0/5；SB 的最终 r2 中位数比 exact 低约 30.7%。然而 snapped 同样达到 5/5，且最终 r2 中位数略低于 SB；SB 的五个终点中只有三个仍满足 1e-5。
- 14-bus：SB、exact 各只有 1/5 曾达到 1e-5；最终仍达标的数量分别为 0/5、1/5。exact 的最终 r2 中位数较低，SB 没有显示稳定优势。
- 在相同初始点逐对计算后，SB/exact 的每轮耗时比的中位数依次约为 13.40、18.89、17.18、17.92、14.35。它们是并发运行下整轮计时的描述性比值，不能解释为孤立 QP 内核的加速比。完整中位数和 min–max、TNC 实际评估次数见主表。

## Refinement 和候选扰动

开启 refinement 的 100 个 run 全部曾达到 1e-4，其中 73 个曾达到 1e-5，68 个最终仍满足 1e-5；关闭 refinement 的 100 个 run 中，只有 5 个曾达到且最终满足 1e-5。该比较说明 TNC 对本协议下的可行性恢复有很大影响。

开启 refinement 时，各方法在 25 个 run 中“曾达到 / 最终满足 1e-5”的数量为：SB 21/17，exact 16/16，snapped 20/19，exact_perturbed 16/16。SB 到达率高于 exact，但 snapped 的最终达标数更高；不同指标的结论不能混用。

独立逐轮检查发现：开启 refinement 的全部 25 对 exact / exact_perturbed run，轮数、每轮 x、原始非线性 r2 和 objective 完全相同。加入这八个邻域候选在现有排序及单候选 refinement 规则下没有改变状态轨迹；因此本实验没有观测到该扰动策略在 refinement on 情况下的收益。这个结论不等于所有多样性策略无效。

合理的机制解释是：精确最小化线性化代理目标，并不保证最小化原非线性残差；网格取整可改变进入 TNC 的起点及其轨迹。9-bus 的 snapped 结果与这一解释相容，但当前消融没有隔离并证明具体因果机制。SB 的候选池远大于 exact_perturbed 的九个点，后者也不是等规模的多样性对照。

## 数值验收与异常

- 150 个 exact 系列 run 的所有已接受 QP 都通过原始 z 坐标的投影梯度 KKT≤1e-7；全矩阵最大值为 9.999398992155406e-8，无超标轮次。snapped/perturbed 的 KKT 针对取整或扰动之前的连续基解。
- 自动 SUMMARY 中的“unsuccessful QP terminations”表示 SciPy 最后一次 L-BFGS-B 调用的 success=False 标志，不是 run 失败，也不代表未通过 KKT 验收。共有 9870 个此类轮次；保留状态码、消息及各次继续求解记录。独立的 KKT 门槛才是本实验的 QP 数值验收依据。
- 共 5 个 run 曾达到 1e-5，但最终离开该阈值：5-bus SB/init_0、5-bus snapped/init_0、9-bus SB/init_1、9-bus SB/init_2、14-bus SB/init_4；五个 run 的 polishing 过程中均曾处于阈值内，最终又离开。保留原有固定 30 轮 policy C，未以历史最佳点替换终点。
- 11 个 run 达到搜索阶段 2000 轮上限后继续原有 30 轮 polishing。这属于既定停止协议，不是作业失败。
- 关闭 refinement 的许多终点不可行，尤其 14-bus。即使 cost gap 为负，也不能称为更好的 ACOPF 解，必须与 r2 一起报告。
- 资源上限曾按用户要求改变；减少卡数时从已接受检查点排队续跑，未改变科学配置。中断中的未完成迭代可能重算，其被丢弃的耗时不在已记录的完整轮次计时内。调度等待和检查点开销不属于主表的每轮 wall-clock。

## 参考与交付

五个原生直角坐标 IPOPT 参考解均满足 r2<1e-8；它们是已验证可行的局部参考，不是全局最优证书。2/3-bus 与 IBM 库 stored reference 的目标差分别约为 -3.33e-16、+9.21e-13，5/9-bus 与已有表值只差约 1e-9；14-bus 差 +2.58933e-5，约 +0.0005311%。只有四舍五入 stored 表值的系统不能据此比较原始参考向量的可行性。

SB 默认路径的 2-bus 原始 92 轮搜索加 30 轮 polishing 共 5260 个浮点值通过逐位回归；断点续跑也通过既有验证。FINAL_VALIDATION.json 验证了 200 个历史哈希、固定 30 轮 polishing、TNC 开关、KKT 门槛、IPOPT 可行性及 PDF；最终 PDF 已渲染并人工目视检查。

- [完整主总结](SUMMARY.md)
- [40 行完整指标表](reports/20261126_033622_408870/summary.csv)
- [LaTeX 表格](reports/20261126_033622_408870/table.tex)
- [14-bus 双面板 PDF 图](reports/20261126_033622_408870/14bus_convergence.pdf)
- [stored reference 比较](reference/STORED_COMPARISON.md)

原始结果未改写，未为任何 proposal 调参。这组结果应据实写成“精确 QP 是强且低开销的替代方案；SB 的收益依赖系统、指标和 refinement，尚无普遍优越性证据”。
