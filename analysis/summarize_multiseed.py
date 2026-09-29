#!/usr/bin/env python3
"""Summarize the 5/9/14-bus multi-seed benchmark from checkpoints."""

from __future__ import annotations

import argparse
import csv
import math
import pickle
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BUSES = (5, 9, 14)
SEEDS = (101, 202, 303, 404, 505)
THRESHOLD = 1e-4
REFERENCE_FILES = {
    5: ROOT / "case_data/5bus-answer.txt",
    9: ROOT / "case_data/9bus-answer.txt",
    14: ROOT / "case_data/14bus-answer.txt",
}


def reference_objective(path: Path) -> float:
    match = re.search(
        r"Objective Function Value:\s*([-+0-9.eE]+)",
        path.read_text(encoding="utf-8"),
    )
    if match is None:
        raise ValueError(f"No reference objective in {path}")
    return float(match.group(1))


def load_payload(path: Path) -> dict:
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if payload.get("checkpoint_version") != 1:
        raise ValueError(f"Unsupported checkpoint version: {path}")
    return payload


def summarize_seed(n_bus: int, seed: int, checkpoint: Path) -> dict:
    try:
        checkpoint_label = str(checkpoint.relative_to(ROOT))
    except ValueError:
        checkpoint_label = str(checkpoint)
    base = {
        "n_bus": n_bus,
        "seed": seed,
        "checkpoint": checkpoint_label,
        "status": "missing",
        "completed_iterations": 0,
        "success": False,
        "first_hit_iteration": None,
        "iterations_to_threshold": None,
        "best_residual": None,
        "best_residual_iteration": None,
        "best_feasible_objective": None,
        "reference_objective": reference_objective(REFERENCE_FILES[n_bus]),
        "objective_gap": None,
        "objective_gap_percent": None,
    }
    if not checkpoint.is_file():
        return base

    payload = load_payload(checkpoint)
    if int(payload.get("n_bus", -1)) != n_bus:
        raise ValueError(f"Bus mismatch in {checkpoint}")
    config = payload.get("config", {})
    if int(config.get("simbi_seed", -1)) != seed:
        raise ValueError(f"Seed mismatch in {checkpoint}")
    history = payload["state"].get("metric_history", [])
    base["status"] = "checkpointed"
    base["completed_iterations"] = len(history)
    if not history:
        return base

    residuals = np.asarray([float(row["l2_norm_h"]) for row in history])
    objectives = np.asarray([float(row["objective"]) for row in history])
    if not np.all(np.isfinite(residuals)) or not np.all(np.isfinite(objectives)):
        raise ValueError(f"Non-finite metric history in {checkpoint}")
    best_index = int(np.nanargmin(residuals))
    base["best_residual"] = float(residuals[best_index])
    base["best_residual_iteration"] = int(history[best_index]["iter"])
    feasible_rows = [row for row in history if float(row["l2_norm_h"]) <= THRESHOLD]
    if feasible_rows:
        first = feasible_rows[0]
        best_objective_row = min(feasible_rows, key=lambda row: float(row["objective"]))
        objective = float(best_objective_row["objective"])
        reference = float(base["reference_objective"])
        base["success"] = True
        base["first_hit_iteration"] = int(first["iter"])
        base["iterations_to_threshold"] = int(first["iter"]) + 1
        base["best_feasible_objective"] = objective
        base["objective_gap"] = objective - reference
        base["objective_gap_percent"] = 100.0 * (objective - reference) / abs(reference)
    return base


def quantile(values: list[float], q: float) -> float | None:
    return float(np.quantile(values, q, method="linear")) if values else None


def aggregate(rows: list[dict]) -> list[dict]:
    summaries = []
    for n_bus in BUSES:
        case_rows = [row for row in rows if row["n_bus"] == n_bus]
        available = [row for row in case_rows if row["best_residual"] is not None]
        successes = [row for row in case_rows if row["success"]]
        residuals = [float(row["best_residual"]) for row in available]
        iterations = [float(row["iterations_to_threshold"]) for row in successes]
        gaps = [float(row["objective_gap"]) for row in successes]
        gap_pcts = [float(row["objective_gap_percent"]) for row in successes]
        summaries.append(
            {
                "n_bus": n_bus,
                "planned_seeds": len(case_rows),
                "available_seeds": len(available),
                "successful_seeds": len(successes),
                "success_rate": len(successes) / len(case_rows),
                "median_iterations_to_threshold": quantile(iterations, 0.5),
                "best_residual_q1": quantile(residuals, 0.25),
                "best_residual_median": quantile(residuals, 0.5),
                "best_residual_q3": quantile(residuals, 0.75),
                "objective_gap_q1": quantile(gaps, 0.25),
                "objective_gap_median": quantile(gaps, 0.5),
                "objective_gap_q3": quantile(gaps, 0.75),
                "objective_gap_percent_median": quantile(gap_pcts, 0.5),
            }
        )
    return summaries


def fmt(value, scientific: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    if scientific:
        return f"{float(value):.3e}"
    return f"{float(value):.6g}"


def fmt_percent(value) -> str:
    return "—" if value is None else f"{float(value):.6g}%"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_figures(output: Path, rows: list[dict], summaries: list[dict]) -> None:
    complete = [row for row in rows if row["best_residual"] is not None]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    grouped = [
        [row["best_residual"] for row in complete if row["n_bus"] == n_bus]
        for n_bus in BUSES
    ]
    if all(grouped):
        boxes = ax.boxplot(grouped, tick_labels=[f"{n}-bus" for n in BUSES], patch_artist=True)
        for box in boxes["boxes"]:
            box.set(facecolor="#DCEAF7", edgecolor="#24557A")
        for median in boxes["medians"]:
            median.set(color="#D9822B", linewidth=2)
        ax.set_yscale("log")
        ax.axhline(THRESHOLD, color="#444444", linestyle="--", linewidth=1.2)
        ax.text(0.99, THRESHOLD, "  threshold 1e-4", transform=ax.get_yaxis_transform(), va="bottom", ha="right")
    ax.set_title("Best residual distribution across random seeds")
    ax.set_ylabel(r"Best $||h(x)||_2$ (log scale)")
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(output / "best_residual_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    rates = [100.0 * row["success_rate"] for row in summaries]
    bars = ax.bar([f"{n}-bus" for n in BUSES], rates, color="#3978A8", edgecolor="#24557A")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title(r"Runs reaching $||h(x)||_2 \leq 10^{-4}$")
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7)
    for bar, value in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.0f}%", ha="center")
    fig.tight_layout()
    fig.savefig(output / "success_rate.png", dpi=180)
    plt.close(fig)


def write_report(output: Path, rows: list[dict], summaries: list[dict]) -> None:
    all_available = all(row["available_seeds"] == row["planned_seeds"] for row in summaries)
    lines = [
        "# 5/9/14-bus 多随机种子实验报告",
        "",
        f"- 成功阈值：`||h(x)||_2 <= {THRESHOLD:.0e}`。",
        "- 每个 case 使用 5 个种子：101、202、303、404、505。",
        "- 迭代中位数只对成功种子计算；计数从 1 开始。",
        "- 最优残差的中位数和 IQR 对已有的全部种子计算。",
        "- 可行解目标差距 = 阈值内最低 objective − 参考 objective；负值表示低于参考值。",
        f"- 数据完整性：{'15/15 个 checkpoint 均可用' if all_available else '实验仍在运行或存在缺失 checkpoint'}。",
        "",
        "## 汇总结果",
        "",
        "| Case | 成功率 | 达阈值迭代中位数 | 最优残差中位数 [Q1, Q3] | 可行目标差距中位数 [Q1, Q3] | 相对差距中位数 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['n_bus']}-bus | {row['successful_seeds']}/{row['planned_seeds']} "
            f"({100 * row['success_rate']:.1f}%) | {fmt(row['median_iterations_to_threshold'])} | "
            f"{fmt(row['best_residual_median'], True)} "
            f"[{fmt(row['best_residual_q1'], True)}, {fmt(row['best_residual_q3'], True)}] | "
            f"{fmt(row['objective_gap_median'], True)} "
            f"[{fmt(row['objective_gap_q1'], True)}, {fmt(row['objective_gap_q3'], True)}] | "
            f"{fmt_percent(row['objective_gap_percent_median'])} |"
        )
    lines.extend(
        [
            "",
            "![成功率](success_rate.png)",
            "",
            "![最优残差分布](best_residual_distribution.png)",
            "",
            "## 逐种子结果",
            "",
            "| Case | Seed | 状态 | 完成迭代 | 首次达阈值迭代数 | 最优残差 | 最优可行目标 | 目标差距 | 相对差距 |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['n_bus']}-bus | {row['seed']} | "
            f"{'成功' if row['success'] else row['status']} | {row['completed_iterations']} | "
            f"{fmt(row['iterations_to_threshold'])} | {fmt(row['best_residual'], True)} | "
            f"{fmt(row['best_feasible_objective'])} | {fmt(row['objective_gap'], True)} | "
            f"{fmt_percent(row['objective_gap_percent'])} |"
        )
    lines.extend(
        [
            "",
            "## 实验设计与可复现性",
            "",
            "所有运行均采用 single beam、float64 QHD、feasibility-first 候选排序，"
            "`alpha=5`、`rho=64`、`rho_max=4096`、平台窗口 6、平台时 rho×2，"
            "并启用按残差分阶段的 resolution/agents/max_steps。每个任务在约 21.5 小时"
            "软停止并保存 checkpoint，Slurm 在 24 小时硬上限前重排队续跑。",
            "",
            "参考目标来自 `case_data/{5,9,14}bus-answer.txt`。原始逐迭代证据位于"
            " `checkpoints/multiseed_1e-4/`；汇总 CSV 是从 checkpoint 的 `metric_history`"
            " 直接重算，而不是从控制台文本解析。",
            "",
            "## 限制",
            "",
            "每个 case 只有 5 个种子，因此成功率的分辨率为 20%，IQR 也会受小样本影响。"
            "目标差距只在达到残差阈值的种子中报告；失败种子不会被强行赋予目标差距。"
            "参考答案文本的数值精度有限，极小的目标差距不应解释为严格优于全局最优。",
            "",
            "## 证据置信度",
            "",
            (
                "中高：15 个运行均有可读取的逐迭代 checkpoint，统计值经过程序化重算；"
                "主要不确定性来自每组仅 5 个随机种子。"
                if all_available
                else "低（临时状态）：尚未取得全部 15 个运行的 checkpoint，不能据此下最终结论。"
            ),
        ]
    )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=ROOT / "checkpoints/multiseed_1e-4",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/multiseed_1e-4"
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for n_bus in BUSES:
        for seed in SEEDS:
            checkpoint = args.checkpoint_root / f"{n_bus}bus/seed_{seed}/latest.pkl"
            rows.append(summarize_seed(n_bus, seed, checkpoint))
    summaries = aggregate(rows)
    write_csv(args.output / "seed_results.csv", rows)
    write_csv(args.output / "case_summary.csv", summaries)
    write_figures(args.output, rows, summaries)
    write_report(args.output, rows, summaries)

    missing = [row for row in rows if row["status"] == "missing"]
    incomplete = [row for row in rows if row["best_residual"] is None]
    validation_lines = [
        "# Validation",
        "",
        f"- Expected seed rows: 15; observed: {len(rows)}.",
        f"- Readable, non-empty checkpoints: {len(rows) - len(incomplete)}/15.",
        f"- Missing checkpoint paths: {len(missing)}.",
        "- Residuals and objectives in every readable history were checked finite.",
        "- Success flags were recomputed from metric_history using l2_norm_h <= 1e-4.",
        "- Reference objectives were parsed directly from the three answer files.",
        "- Aggregate denominators remain the five planned seeds per case.",
    ]
    (args.output / "VALIDATION.md").write_text(
        "\n".join(validation_lines) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {args.output / 'REPORT.md'}; "
        f"missing={len(missing)} incomplete={len(incomplete)}"
    )
    if args.require_complete and incomplete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
