# OPF-python 文件整理说明

更新日期：2026-08-26

本文档记录 OPF-python 仓库中的算例数据整理、Python/Notebook 路径调整，以及 QrOPF 旧脚本归档情况。

## 1. 整理结果概览

- 当前工作区实际存在的 7 个 `case*.json` 已从仓库根目录移动到 `case_data/`。
- Python 和 Notebook 代码中指向这些文件的路径已更新为 `case_data/...`。
- 名称包含 `QrOPF` 的 10 个 Python 文件已集中移动到 `old_scripts/`。
- 文件名和文件内容保持不变，仅调整存放位置及引用路径。
- 文档旧版本提到的 4 个 `*answer*.txt` 在当前工作区、用户目录及 Git 历史中均未找到，因此本次没有创建或移动这些文件。
- 这些改动目前只存在于本地工作区，尚未提交或推送到 GitHub。

## 2. `case_data` 文件夹

当前目录结构如下：

```text
case_data/
├── case5_custom.json
├── case5_custom_pretty.json
├── case9_custom.json
├── case9_custom_pretty.json
├── case14_custom.json
├── case14_custom_pretty.json
└── case30_custom.json
```

文件分为两类：

| 类型 | 文件 |
|---|---|
| 紧凑算例 JSON | `case5_custom.json`、`case9_custom.json`、`case14_custom.json`、`case30_custom.json` |
| 易读格式 JSON | `case5_custom_pretty.json`、`case9_custom_pretty.json`、`case14_custom_pretty.json` |

2-bus 和 3-bus 数据仍由相关 Python 文件中的 `build_model()` 直接构建，仓库原先没有对应的 `case2_custom.json` 或 `case3_custom.json`，本次没有额外创建。

## 3. Python 路径修改

当前仓库内所有实际引用均已更新。主要变化如下：

| 原路径写法 | 新路径写法 |
|---|---|
| `case{n_bus}_custom.json` | `case_data/case{n_bus}_custom.json` |
| `case{n_bus}_custom_pretty.json` | `case_data/case{n_bus}_custom_pretty.json` |
| `case{option}_custom.json` | `case_data/case{option}_custom.json` |

修改范围包括仓库根目录、`old_LALM_scipts/`、`old_scripts/` 和 `QR_scripts/` 中实际引用算例文件的 Python 或 Notebook 代码。

多数求解脚本仍以当前工作目录为基础解析 `case_data/...`。建议始终从仓库根目录运行，例如：

```powershell
Set-Location E:\ZZQ_python_script\OPF_data\OPF-python
python Sympy_OPF_LALM_mu_final_14bus.py
```

运行已归档的 QrOPF 脚本时也应从仓库根目录启动：

```powershell
python old_scripts\Sympy_QrOPF_ALM_mu_final_14bus.py
```

## 4. QrOPF 脚本归档

以下 10 个 Python 文件已从 `QR_logs/` 和 `QR_scripts/` 集中移动到 `old_scripts/`：

```text
Sympy_QrOPF_ALM_class.py
Sympy_QrOPF_ALM_class_backup.py
Sympy_QrOPF_ALM_class_notebook_mu.py
Sympy_QrOPF_ALM_class_notebook_mu_deps.py
Sympy_QrOPF_ALM_mu_final_2bus.py
Sympy_QrOPF_ALM_mu_final_3bus.py
Sympy_QrOPF_ALM_mu_final_5bus.py
Sympy_QrOPF_ALM_mu_final_9bus.py
Sympy_QrOPF_ALM_mu_final_14bus.py
Sympy_QrOPF_simpALM_class.py
```

这些文件之间的模块依赖仍位于同一个目录。归档后已验证 `Sympy_QrOPF_ALM_class_notebook_mu_deps` 可以正常导入。

## 5. Slurm 启动脚本

仓库根目录原有的 17 个 `.sh` 启动脚本已统一移动到 `slurm/`。新的提交方式例如：

```bash
sbatch slurm/run_test_14bus.sh
sbatch slurm/run_MBtest_14bus.sh
sbatch slurm/run_14bus_improved_beam2.sh
sbatch slurm/run_30bus_improved_single.sh
sbatch slurm/run_30bus_improved_beam2.sh
```

整理时 `run_14bus_improved_beam10.sh` 和 `run_14bus_improved_coarse_only.sh` 对应的任务仍在运行。为保证当前作业在运行时限结束后能够通过 `readlink -f "$0"` 自动续投，仓库根目录暂时保留了指向 `slurm/` 实体文件的兼容软链接。当前作业完成一次续投后可安全删除这两个软链接。

## 6. 当前缺失的预期数据

旧版整理说明曾列出以下答案文件，但它们不在当前工作区、用户目录或 Git 历史中：

```text
5bus-answer.txt
9bus-answer.txt
14bus-answer.txt
30 bus-answer.txt
```

本次整理没有根据旧文档中的摘要数值反向生成数据文件，以避免引入无法核验的算例或答案。如果之后取得原始文件，可直接放入 `case_data/`，再补做 JSON、模型构建和答案一致性验证。

## 7. 已完成的验证

- `case_data/` 中共有 7 个 JSON 文件，全部通过 JSON 解析检查。
- Python 和 Notebook 中未发现仍指向仓库根目录的旧算例路径。
- 仓库内 31 个 Python 文件全部通过 AST 语法解析。
- 11 个 Notebook 全部通过 JSON 解析。
- 10 个 QrOPF Python 文件已集中归档；`Sympy_QrOPF_ALM_class_notebook_mu_deps` 模块导入测试通过。
- 14-bus `build_model(14)` 已从 `case_data/case14_custom.json` 成功构建模型。
- 30-bus `build_model(30)` 已从 `case_data/case30_custom.json` 成功构建包含 348 个变量、41 条支路和 6 台发电机的模型。

## 8. Git 状态说明

当前改动尚未提交。移动已跟踪文件后，在执行 `git add` 之前，Git 可能显示为“根目录文件已删除”和“新目录未跟踪”；执行以下命令后，Git 通常会将其识别为移动或重命名：

```powershell
git status
git add -A
git status
```

仓库中原有的日志归档、算法改动和未提交运行结果与本次整理无关，本次没有删除或重写这些内容。
