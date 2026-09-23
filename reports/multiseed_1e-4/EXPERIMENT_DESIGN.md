# 5/9/14-bus 多随机种子实验设计

## 目的

在固定算法配置下只改变随机种子，衡量 5、9、14-bus 求解的稳定性。每个 case
运行 5 个种子（101、202、303、404、505），共 15 个实验，最多并行使用 2 张 GPU。

## 固定配置

- single beam，float64 QHD；
- feasibility-first 排序，切换阈值 `1e-4`，objective 权重 `1e-3`；
- `alpha=5`、`rho=64`、`rho_max=4096`；
- 残差平台连续 6 轮后 `rho *= 2`；
- 启用 adaptive QHD stages；
- 100 轮无残差改善后停止；
- 每次最多运行 21.5 小时，保存 checkpoint 后由 Slurm 自动续跑。

## 报告口径

- 成功：任一完整迭代满足 `||h(x)||_2 <= 1e-4`；
- 达到阈值的迭代中位数：只对成功种子计算，使用从 1 开始的完成迭代数；
- 最优残差：每个种子全部完整迭代中的最小 `l2_norm_h`，再报告中位数、Q1、Q3；
- 可行解目标差距：阈值内最低 objective 减去参考 objective，同时报告百分比差距；
- 四分位数采用 NumPy `quantile(method="linear")`。

最终产物由 `analysis/summarize_multiseed.py` 从 checkpoint 的 `metric_history`
直接生成，避免依赖容易截断的控制台日志。实验完成前，最终统计表中的缺失项属于预期状态。
