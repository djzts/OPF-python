# C 方案多 seed 实验（2026-10-07）

- 2、3、5、9、14-bus；seeds 101、202、303、404、505；共 25 任务，最多 5 张 GPU 并行。
- 从头初始化，使用独立 checkpoints/multiseed_C_20261007，不读取上一轮 checkpoint。
- float64 QHD、single beam、纯 residual 排名；所有候选阶段及 best-record 均按 residual 排序，objective 不参与排序。
- rho=rho_min=rho_max=4096；alpha 初始 5，保留 adaptive alpha 和 adaptive QHD stages。
- 初始窗口为模型完整边界，沿用原缩窗规则，最小原始宽度 1/1024。
- 最多 2000 轮，保留原收敛停止及 100 轮无残差改善停止；软时限 21.5 小时，24 小时 Slurm 限制，自动 checkpoint/requeue。
- 此轮是 C 排名与 rho 策略的从头多 seed 验证；原 C 诊断是 seed202 在第 177 轮后从小窗口续跑，二者初始化不同。
- 汇总阈值为 1e-4 与 1e-5；最终目标差值与阈值内最优目标差值分开记录。
- 5/9/14-bus 参考值来自 case_data/*bus-answer.txt；2/3-bus 暂无核验参考值，留空。
- 完成标记包含 checkpoint SHA256；汇总检查全部 25 个完成标记，不把仅存在 checkpoint 当作完成。
- 源代码快照和 SHA256 见 source_snapshot/ 与 manifest.json。
