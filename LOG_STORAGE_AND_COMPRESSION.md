# OPF 日志存储、无损压缩与恢复说明

更新日期：2026-09-18

本文档供后续维护工具和开发者使用，说明 OPF-python 日志的目录含义、压缩格式、校验方法、解压方法，以及从旧 checkpoint 续跑前需要完成的准备。

## 1. 本次归档结果

2026-09-18 对所有非活跃的旧文本日志进行了 `gzip -9` 无损压缩：

| 项目 | 数值 |
|---|---:|
| 已压缩文件 | 108 个 |
| 原始文本总大小 | 1,356,883,364 bytes（约 1.3 GiB） |
| gzip 后总大小 | 142,371,806 bytes（约 136 MiB） |
| 节省空间 | 1,214,511,558 bytes（约 1.2 GiB） |
| 节省比例 | 89.51% |

压缩后的文件保留原文件名并追加 `.gz`：

```text
Buses-30_....txt      -> Buses-30_....txt.gz
slurm-123456.out      -> slurm-123456.out.gz
```

这是无损压缩。每个文件压缩后均执行了：

1. `gzip -t` 完整性检查；
2. 流式解压；
3. 对解压内容重新计算 SHA-256；
4. 与压缩前 SHA-256 比较。

所有 108 个文件均通过校验。

完整清单位于：

```text
logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv
```

## 2. 目录和数据含义

### `logs/`

算法生成的正式科学结果，包括：

- 每轮 objective、residual、alpha、rho、lambda 等指标；
- 周期性或最优解的变量、母线和支路结果；
- 收敛曲线 PNG；
- 新任务的 Slurm 摘要，位于实验目录内的 `slurm/` 子目录。

旧的完整结果文本保存为 `*.txt.gz`。正在运行、需要继续追加的结果仍保持为普通 `*.txt`。

### `QR_logs/`

旧版目录，主要保存 Slurm 标准输出和标准错误：

```text
slurm-<job-id>.out.gz
```

其中包含求解器进度、warning、exception、checkpoint 和任务重启信息。这个目录名称是历史遗留；新实验应将 Slurm 输出放在：

```text
logs/<experiment>/slurm/
```

### `checkpoints/`

保存断点续跑状态的 pickle 文件：

```text
checkpoints/<experiment>/latest.pkl
```

checkpoint 当前不压缩，因为运行过程中会被原子替换，而且续跑代码需要直接读取。checkpoint 通常包含：

- 下一次 iteration；
- 当前解和 linearization points；
- lambda、alpha、rho；
- metric/objective/candidate history；
- 当前 QHD 搜索边界；
- 历史最佳 residual 和最佳解；
- 对应正式结果日志的原始 `*.txt` 路径。

### PNG 图

`*-Obj.png` 已是压缩图像格式，不再额外 gzip，以便直接预览。

## 3. 不解压直接查看

查看整个文件：

```bash
zless logs/path/result.txt.gz
```

输出到终端：

```bash
gzip -cd logs/path/result.txt.gz
```

搜索关键字：

```bash
zgrep -n "best_residual\|early_stop\|runtime_limit" logs/path/result.txt.gz
```

查看末尾内容：

```bash
gzip -cd logs/path/result.txt.gz | tail -100
```

Python 读取：

```python
import gzip

with gzip.open("logs/path/result.txt.gz", "rt", encoding="utf-8") as stream:
    for line in stream:
        print(line.rstrip())
```

## 4. 解压和恢复

保留 `.gz`，同时恢复原始文本：

```bash
gzip -dk logs/path/result.txt.gz
```

也可以使用：

```bash
gunzip -k logs/path/result.txt.gz
```

恢复后将同时存在：

```text
result.txt
result.txt.gz
```

确认内容后，如不再需要两份副本，可以删除其中一份。不要在任务运行期间压缩、解压或替换正在追加的日志。

## 5. 从旧 checkpoint 续跑

旧 checkpoint 的 `state["log_file"]` 仍指向压缩前的 `*.txt` 路径。续跑前必须恢复这个文件，否则程序会在同一路径创建一个新的空日志，导致历史记录被拆分。

检查 checkpoint 指向的日志：

```bash
python - <<'PY'
import pickle
from pathlib import Path

checkpoint = Path("checkpoints/EXPERIMENT/latest.pkl")
with checkpoint.open("rb") as stream:
    payload = pickle.load(stream)
print(payload["state"]["log_file"])
PY
```

假设输出为：

```text
logs/example/Buses-30_....txt
```

则先恢复：

```bash
gzip -dk logs/example/Buses-30_....txt.gz
```

确认 `.txt` 已存在后再提交续跑任务。任务最终完成后，可以重新压缩该文件。

## 6. 校验压缩文件

快速检查 gzip 文件结构：

```bash
gzip -t logs/path/result.txt.gz
```

校验解压内容的 SHA-256：

```bash
gzip -cd logs/path/result.txt.gz | sha256sum
```

将结果与 `logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv` 第一列 `original_sha256` 比较。

清单列定义：

| 列 | 含义 |
|---|---|
| `original_sha256` | 压缩前原始文本的 SHA-256 |
| `original_bytes` | 原始文本字节数 |
| `mtime_epoch` | 原始文件修改时间（Unix epoch） |
| `gzip_sha256` | `.gz` 文件本身的 SHA-256 |
| `gzip_bytes` | `.gz` 文件字节数 |
| `original_path` | 原始文本路径 |
| `gzip_path` | 压缩文件路径 |

完整批量校验示例：

```bash
manifest=logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv
status=0
while IFS=$'\t' read -r original_sha original_bytes mtime gzip_sha gzip_bytes original_path gzip_path; do
    [ "$original_sha" = "original_sha256" ] && continue
    gzip -t -- "$gzip_path" || status=1
    restored_sha=$(gzip -cd -- "$gzip_path" | sha256sum | awk '{print $1}')
    [ "$restored_sha" = "$original_sha" ] || {
        echo "Mismatch: $gzip_path"
        status=1
    }
done < "$manifest"
exit "$status"
```

## 7. 本次未压缩的活跃文件

归档时以下任务仍在运行，因此相关日志保持可追加状态：

| Job | 文件类型 |
|---|---|
| `412966` | 30-bus 原 single 正式日志和当前 Slurm 输出 |
| `413006` | A escape v2 正式日志和当前 Slurm 输出 |
| `413007` | C escape v2 正式日志和当前 Slurm 输出 |

这些任务完成后可以按同样规则压缩。识别活跃输出时应以当前 `squeue` 和 `scontrol show job <job-id>` 为准，不要只依赖本文档中的历史 Job ID。

## 8. 后续推荐流程

1. 运行期间保留普通 `.txt`/`.out`，以支持追加、`tail -f` 和断点续跑。
2. 每轮只记录紧凑标量摘要：iteration、objective、residual、alpha、rho、lambda、边界和耗时。
3. 完整变量仅在新最佳、周期快照和最终结果保存；完整运行状态由 checkpoint 保存。
4. 任务确认结束且不再自动续跑后，对 `.txt` 和 `.out` 执行 `gzip -9`。
5. 压缩前记录 SHA-256、大小、mtime 和路径；压缩后执行 `gzip -t` 并校验解压内容 SHA-256。
6. PNG 和活跃 checkpoint 不做额外压缩。
7. 恢复旧实验时，先根据 checkpoint 中的 `log_file` 字段解压对应日志。

## 9. 注意事项

- 不要压缩正在被 Slurm/Python 追加的文件。
- 不要直接编辑 `.gz`；需要修改时先使用 `gzip -dk` 恢复。
- `zgrep`、`zless` 和 Python `gzip.open()` 都可以在不生成完整解压副本的情况下读取数据。
- gzip 只改变存储形式，不改变浮点文本、行顺序或数值精度。
- Git 中 `.txt` 被替换为 `.txt.gz` 时会表现为旧文件删除、新文件新增，这是预期行为。

## 10. 自动收尾与 GitHub 上传

当前三个实验任务结束后，Slurm 收尾任务会自动完成以下操作：

1. 等待所有 `opf*` 计算任务及其自动续跑链结束，再压缩全部最终日志；
2. 将校验信息追加到 `logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv`；
3. 验证所有 gzip 流、Python 语法和 Slurm shell 语法；
4. 提交当前仓库全部改动并推送到 `OPF-python-SC/main`。

自动收尾执行时间：2026-09-22T16:53:22-04:00

## 11. 多随机种子实验归档（2026-09-28）

5、9、14-bus 多随机种子实验全部结束后，对
`logs/multiseed_1e-4/` 和 `QR_logs/multiseed_1e-4/` 中的最终文本日志进行了同样的
`gzip -9` 无损归档：

| 项目 | 数值 |
|---|---:|
| 已压缩文件 | 31 个 |
| 原始文本总大小 | 21,132,469 bytes |
| gzip 后总大小 | 2,437,041 bytes |
| 节省空间 | 18,695,428 bytes（88.47%） |

所有文件均通过 `gzip -t` 和解压内容 SHA-256 对比。逐文件校验值已追加到
`logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv`。最终汇总报告和可直接预览的 PNG
位于 `reports/multiseed_1e-4/`，不额外压缩。
