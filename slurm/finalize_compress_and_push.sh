#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --time=01:00:00
#SBATCH --job-name=opf-finalize-push
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/.git/finalize-upload-%j.out
#SBATCH --open-mode=append

set -euo pipefail

repo=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
manifest=logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv
cd "$repo"

# A run can submit another continuation immediately before it exits. Re-submit
# this finalizer behind every live OPF compute job until the continuation chain
# is empty, so compression/commit never races an active log writer.
mapfile -t active_job_ids < <(
  squeue -h -u "$USER" -o '%i|%j' |
    awk -F '|' '$2 ~ /^opf/ && $2 != "opf-finalize-push" {print $1}'
)
if (( ${#active_job_ids[@]} )); then
  dependency=$(IFS=:; echo "${active_job_ids[*]}")
  replacement=$(sbatch --dependency="afterany:${dependency}" "$(readlink -f "$0")")
  echo "[wait] OPF jobs still active: ${active_job_ids[*]}"
  echo "[wait] scheduled replacement finalizer: $replacement"
  exit 0
fi

# At this point no OPF process is writing logs. Include all remaining plaintext
# experiment logs, including files created by continuation jobs after this
# finalizer was originally submitted.
mapfile -d '' files < <(
  find logs QR_logs -type f \( -name '*.txt' -o -name '*.out' -o -name '*.log' \) \
    -print0 | sort -z
)

archive_one() {
  local path=$1
  local gzip_path="${path}.gz"
  if [[ ! -f "$path" ]]; then
    if [[ -f "$gzip_path" ]]; then
      gzip -t -- "$gzip_path"
      echo "[archive] already compressed: $gzip_path"
      return
    fi
    echo "[archive] expected file is missing: $path" >&2
    return 1
  fi

  local original_sha original_bytes mtime_epoch restored_sha gzip_sha gzip_bytes
  original_sha=$(sha256sum -- "$path" | awk '{print $1}')
  original_bytes=$(stat -c %s -- "$path")
  mtime_epoch=$(stat -c %Y -- "$path")
  gzip -9 -- "$path"
  gzip -t -- "$gzip_path"
  restored_sha=$(gzip -cd -- "$gzip_path" | sha256sum | awk '{print $1}')
  if [[ "$restored_sha" != "$original_sha" ]]; then
    echo "[archive] SHA-256 mismatch: $gzip_path" >&2
    return 1
  fi
  gzip_sha=$(sha256sum -- "$gzip_path" | awk '{print $1}')
  gzip_bytes=$(stat -c %s -- "$gzip_path")

  if ! awk -F '\t' -v target="$path" 'NR > 1 && $6 == target {found=1} END {exit !found}' "$manifest"; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$original_sha" "$original_bytes" "$mtime_epoch" "$gzip_sha" \
      "$gzip_bytes" "$path" "$gzip_path" >> "$manifest"
  fi
  echo "[archive] $path -> $gzip_path ($original_bytes -> $gzip_bytes bytes)"
}

for path in "${files[@]}"; do
  archive_one "$path"
done

while IFS= read -r -d '' gzip_path; do
  gzip -t -- "$gzip_path"
done < <(find logs QR_logs -type f -name '*.gz' -print0)

if ! grep -q '^## 10\. 自动收尾与 GitHub 上传' LOG_STORAGE_AND_COMPRESSION.md; then
  {
    printf '\n## 10. 自动收尾与 GitHub 上传\n\n'
    printf '当前三个实验任务结束后，Slurm 收尾任务会自动完成以下操作：\n\n'
    printf '1. 等待所有 `opf*` 计算任务及其自动续跑链结束，再压缩全部最终日志；\n'
    printf '2. 将校验信息追加到 `logs/LOG_ARCHIVE_MANIFEST_2026-09-18.tsv`；\n'
    printf '3. 验证所有 gzip 流、Python 语法和 Slurm shell 语法；\n'
    printf '4. 提交当前仓库全部改动并推送到 `OPF-python-SC/main`。\n\n'
    printf '自动收尾执行时间：%s\n' "$(date --iso-8601=seconds)"
  } >> LOG_STORAGE_AND_COMPRESSION.md
fi

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
python -m py_compile Sympy_OPF_LALM_mu_final_14bus.py opf_beam_selection.py \
  slurm/opf30_escape_runner.py slurm/opf30_feasibility_b_r40_runner.py \
  slurm/opf30_float64_feasibility_runner.py
bash -n slurm/*.sh

if find . -path './.git' -prune -o -type f -size +95M -print | grep -q .; then
  echo "[git] refusing upload: a working-tree file exceeds 95 MiB" >&2
  find . -path './.git' -prune -o -type f -size +95M -printf '%s %p\n' >&2
  exit 1
fi

git add -A
git diff --cached --check
git commit -m "Finalize OPF escape experiments and compress logs"
git fetch sc main
if ! git merge-base --is-ancestor sc/main HEAD; then
  git rebase sc/main
fi
git push sc HEAD:main

echo "[done] pushed $(git rev-parse HEAD) to sc/main at $(date --iso-8601=seconds)"
