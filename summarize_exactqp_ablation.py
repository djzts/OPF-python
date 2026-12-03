# HANDOVER-NOTE: Ablation execution or reporting with matched configurations, initial points, and refinement budgets.
# Reading entry points: formatted, summarize, plot14, fmt.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Source-backed median/range tables and a 14-bus IEEE-sized PDF figure."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from datetime import datetime
import numpy as np
from ablation_experiment import OUT, BUSES, sha, write_json
from exact_qp_ablation import PROPOSALS

METRICS = ("rounds_to_0.0001", "rounds_to_1e-05", "best_r2", "final_r2",
           "cost_gap_pct", "seconds_per_round", "tnc_nfev_per_round", "max_kkt")
HEADERS = (r"$k_{10^{-4}}$", r"$k_{10^{-5}}$", r"Best $r_2$", r"Final $r_2$",
           r"Gap (\%)", r"s/round", r"TNC eval./round", r"Max PG KKT")


def formatted(values, *, censored=False):
    if not values or all(v is None for v in values) and not censored:
        return "--"
    arr = np.array([math.inf if v is None else v for v in values], dtype=float)
    def fmt(v):
        if not np.isfinite(v): return "NR"
        if v == 0: return "0"
        if abs(v) < .001 or abs(v) >= 1e4: return f"{v:.3e}"
        return f"{v:.4g}"
    return f"{fmt(np.median(arr))} ({fmt(arr.min())} -- {fmt(arr.max())})"


def summarize(root=OUT):
    rows = []
    anomalies = []
    for path in sorted((root / "runs").glob("*bus/*/init_*/result.json")):
        row = json.loads(path.read_text())
        history_path = path.with_name("history.json")
        if sha(history_path) != row["history_sha256"]:
            raise ValueError(f"History checksum changed: {path}")
        ref_path = root / "reference" / f"{row['bus']}bus.json"
        reference = json.loads(ref_path.read_text()) if ref_path.exists() else None
        row["cost_gap_pct"] = (100*(row["final_objective"]-reference["objective"])/abs(reference["objective"])) if reference and reference["validated"] else None
        row["path"] = str(path.relative_to(root))
        rows.append(row)
        if row["max_kkt"] is not None and row["max_kkt"] > 1e-7:
            anomalies.append(f"{row['path']}: max PG KKT={row['max_kkt']:.3e}; {row['kkt_above_1e7']} rounds >1e-7")
        if row["qp_unsuccessful_rounds"]:
            anomalies.append(f"{row['path']}: {row['qp_unsuccessful_rounds']} unsuccessful QP terminations")
        if row["final_r2"] > max(1e-4, row["best_r2"] * 10):
            anomalies.append(f"{row['path']}: final r2={row['final_r2']:.3e}, best={row['best_r2']:.3e}")
    failures = sorted((root / "runs").glob("*bus/*/init_*/failure_*.json"))
    anomalies += [str(p.relative_to(root)) for p in failures]
    # Every report generation is versioned, retaining all previous artifacts.
    report = root / "reports" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report.mkdir(parents=True)
    groups = []
    for bus in BUSES:
        for proposal in PROPOSALS:
            for refine in ("on", "off"):
                members = [r for r in rows if (r["bus"], r["proposal"], r["refine"]) == (bus, proposal, refine)]
                group = dict(bus=bus, proposal=proposal, refine=refine, completed=len(members))
                for metric in METRICS:
                    group[metric] = formatted([r[metric] for r in members], censored=metric.startswith("rounds_to"))
                group["hits_1e4"] = sum(r["rounds_to_0.0001"] is not None for r in members)
                group["hits_1e5"] = sum(r["rounds_to_1e-05"] is not None for r in members)
                groups.append(group)
    with (report / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader(); writer.writerows(groups)
    write_json(report / "run_metrics.json", rows, exclusive=True)
    write_json(report / "group_metrics.json", groups, exclusive=True)
    tex = [r"% Requires \usepackage{booktabs,graphicx}", r"\begin{table*}[t]", r"\centering",
           r"\caption{Proposal ablation: median (minimum--maximum) across five paired initial points. NR denotes not reached; it is retained as $+\infty$ in threshold statistics.}",
           r"\label{tab:exactqp-ablation}", r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{rllr" + "r"*len(METRICS) + "}", r"\toprule",
           "Bus & Proposal & Refine & $n$ & " + " & ".join(HEADERS) + r" \\", r"\midrule"]
    for group in groups:
        tex.append(f"{group['bus']} & {group['proposal'].replace('_', ' ')} & {group['refine']} & {group['completed']}/5 & " +
                   " & ".join(group[k] for k in METRICS) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (report / "table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    plot14(root, report, rows)
    lines = ["# Exact-QP proposal ablation", "", f"Completed {len(rows)}/200 runs; {len(failures)} failed attempts.", "",
             "Baseline: archived two_stage_C_20261012. SB seed=101; five paired starts, uniform ±5% engineering-width perturbations, initial RNG seed=20261123. Original search termination followed by exactly 30 C rounds. No sampler, TNC, penalty, dual, shrinking or ranking hyperparameters tuned.", "",
             "r2 is the Euclidean norm of the unchanged native residual. Final means the last actual round, not the solver's returned best point. Threshold counts are one-based, cumulative across both stages; NR is not silently dropped from medians. Gap is signed 100*(final cost-IPOPT cost)/abs(IPOPT cost), including infeasible endpoints, and must be read together with feasibility.", "",
             "Wall time includes original per-round construction, proposal, ranking, TNC and iteration logging, and excludes checkpoint serialization and final plots. Concurrent-run timings are throughput measurements, not isolated latency benchmarks. TNC evaluations are the sum of actual OptimizeResult.nfev per round.", "",
             "## IPOPT references", "", "| Bus | IPOPT cost | r2 | Stored cost | Difference |", "|---|---:|---:|---:|---:|"]
    for bus in BUSES:
        path = root / "reference" / f"{bus}bus.json"
        if path.exists():
            ref = json.loads(path.read_text())
            lines.append(f"| {bus} | {ref['objective']:.12g} | {ref['r2']:.3e} | {ref['stored_cost']} | {ref['difference_to_stored']} |")
    lines += ["", "IPOPT supplies a validated feasible local reference, not a global optimality certificate.", "",
              "## Median (minimum–maximum)", "", "| Bus | Proposal | Refine | n | k(1e-4) | k(1e-5) | best r2 | final r2 | gap % | s/round | TNC nfev/round | max KKT |",
              "|---|---|---|---:|---|---|---|---|---|---|---|---|"]
    for g in groups:
        lines.append(f"| {g['bus']} | {g['proposal']} | {g['refine']} | {g['completed']}/5 | " + " | ".join(g[k] for k in METRICS) + " |")
    lines += ["", "## Paired comparisons with SB", "",
              "Differences below use the same initial point; ratios are comparator/SB (values above one favor SB for residual and time). These are descriptive results from five starts, without a significance or speedup claim."]
    for bus in BUSES:
        for refine in ("on", "off"):
            sb = {r["initial_index"]: r for r in rows if (r["bus"], r["proposal"], r["refine"]) == (bus, "sb", refine)}
            for method in PROPOSALS[1:]:
                pairs = [(sb[r["initial_index"]], r) for r in rows if (r["bus"], r["proposal"], r["refine"]) == (bus, method, refine) and r["initial_index"] in sb]
                if not pairs: continue
                parts = []
                for metric in ("best_r2", "final_r2", "seconds_per_round", "tnc_nfev_per_round"):
                    ratios = [b[metric]/a[metric] for a,b in pairs if a[metric] != 0]
                    if ratios: parts.append(f"{metric} ratio {np.median(ratios):.4g}")
                gaps = [b["cost_gap_pct"]-a["cost_gap_pct"] for a,b in pairs if a["cost_gap_pct"] is not None and b["cost_gap_pct"] is not None]
                if gaps: parts.append(f"gap difference {np.median(gaps):+.4g} percentage points")
                wins = sum(a["best_r2"] < b["best_r2"] for a,b in pairs)
                ties = sum(a["best_r2"] == b["best_r2"] for a,b in pairs)
                lines.append(f"- {bus}-bus, refine {refine}, {method}, {len(pairs)} pairs: SB has lower best r2 in {wins}/{len(pairs)} pairs ({ties} ties); " + "; ".join(parts) + ".")
    lines += ["", "## Interpretation", "",
              "The table compares numerical L-BFGS-B solutions of the same surrogate with sampled proposals; a small surrogate objective alone does not guarantee a smaller original nonlinear residual. Linearization error and residual-based ranking can therefore change which proposal is useful. Snapping isolates grid resolution, and exact_perturbed adds the prescribed eight ±one-cell coordinate perturbations to the continuous solution before the unchanged ranking. Refinement on/off shows how much of the observed result depends on TNC. These mechanisms are hypotheses; differences alone do not establish causation.", "",
              "L-BFGS-B is labeled exact by the requested CLI convention. Its PG KKT residual and termination status are retained; large residuals prevent interpreting it as a certified exact-QP comparator. No parameters were adjusted to conceal such rounds.", "",
              "The user approved a uniform PG KKT <=1e-7 acceptance gate after the attachment-only tolerance stopped early with residuals near 0.003. Failed accuracy checks continue the same QP with an anchored, algebraically identical objective and ftol=0, up to four continuations. If still insufficient, user-approved diagonal variable equilibration z=anchor+S*w continues L-BFGS-B over exactly transformed bounds; acceptance remains in the original z coordinates. This conditional fallback leaves already accepted solves unchanged. All attempts are recorded. Preliminary attachment-tolerance runs and failed validation attempts are preserved separately and excluded from this matrix. Only inner numerical accuracy changes; outer-loop and TNC settings do not.", "",
              "## Anomalies", ""]
    lines += ["- " + a for a in anomalies] or ["No flagged anomalies among completed runs."]
    if len(rows) < 200:
        lines += ["", "The matrix is incomplete. No final SB-superiority conclusion is justified yet."]
    lines += ["", f"Artifacts: `{report.relative_to(root)}`. Full histories and checkpoints remain under `runs/`."]
    summary = "\n".join(lines) + "\n"
    (report / "SUMMARY.md").write_text(summary, encoding="utf-8")
    # Never replace a previous top-level summary; newest report is explicit.
    if not (root / "SUMMARY.md").exists():
        (root / "SUMMARY.md").write_text(summary, encoding="utf-8")
    write_json(report / "artifact_manifest.json", {p.name: sha(p) for p in report.iterdir() if p.is_file()}, exclusive=True)
    print(report)
    return report


def plot14(root, report, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True, constrained_layout=True)
    for ax, refine in zip(axes, ("on", "off")):
        for method, color in zip(PROPOSALS, ("#0072B2", "#D55E00", "#009E73", "#CC79A7")):
            members = [r for r in rows if (r["bus"], r["proposal"], r["refine"]) == (14, method, refine)]
            if not members: continue
            histories = [json.loads((root / r["path"]).with_name("history.json").read_text()) for r in members]
            values = [np.array([v["l2_norm_h"] for v in h]) for h in histories]
            length = max(map(len, values))
            data = np.array([np.pad(v, (0, length-len(v)), mode="edge") for v in values])
            x = np.arange(1, length+1)
            ax.fill_between(x, data.min(axis=0), data.max(axis=0), color=color, alpha=.14, linewidth=0)
            ax.plot(x, np.median(data, axis=0), color=color, linewidth=1.3, label=f"{method.replace('_', ' ')} ({len(members)}/5)")
        for threshold in (1e-4, 1e-5):
            ax.axhline(threshold, color=".55", linestyle="--", linewidth=.6)
        ax.set(yscale="log", xlabel="Outer round (search + C polishing)", title=f"TNC refinement {refine}")
        ax.grid(True, which="major", alpha=.2)
        if ax.lines and ax.get_legend_handles_labels()[1]: ax.legend(loc="best", frameon=False)
    axes[0].set_ylabel(r"Original-model residual $r_2=\|h(x)\|_2$")
    if not any(r["bus"] == 14 for r in rows):
        for ax in axes: ax.text(.5, .5, "14-bus runs pending", transform=ax.transAxes, ha="center")
    fig.savefig(report / "14bus_convergence.pdf", bbox_inches="tight")
    fig.savefig(report / "14bus_convergence.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    (report / "figure_note.txt").write_text("Lines: median; shading: min–max across paired initial points. Completed trajectories are held at their actual endpoint after termination for visualization only. No interpolation or best-so-far replacement.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    summarize(parser.parse_args().root)
