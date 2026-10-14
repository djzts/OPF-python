#!/usr/bin/env python3
"""Checkpoint-backed C benchmark summary; done markers prove full runs finished."""
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
NAME = 'multiseed_C_20261007'
OUT = ROOT / 'reports' / NAME
BUSES = (2, 3, 5, 9, 14)
SEEDS = (101, 202, 303, 404, 505)

def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, traces = [], []
    for bus in BUSES:
        ref_file = ROOT / 'case_data' / f'{bus}bus-answer.txt'
        ref = float(re.search(r'Objective Function Value:\s*([-+0-9.eE]+)', ref_file.read_text())[1]) if ref_file.exists() else None
        for seed in SEEDS:
            path = ROOT / 'checkpoints' / NAME / f'{bus}bus/seed_{seed}/latest.pkl'
            row = dict(n_bus=bus, seed=seed, status='missing', iterations=0, reference_objective=ref)
            rows.append(row)
            if not path.exists():
                continue
            raw = path.read_bytes()
            payload = pickle.loads(raw)
            config, state = payload['config'], payload['state']
            assert payload['n_bus']==bus and config['simbi_seed']==seed
            assert config['candidate_ranking_mode']=='residual_only'
            assert config['rho']==config['rho_min']==config['rho_max']==4096.0
            history = state['metric_history']
            row.update(status='checkpointed', iterations=len(history))
            done = path.with_suffix('.done.json')
            if done.exists():
                marker = json.loads(done.read_text())
                assert marker['checkpoint_sha256']==hashlib.sha256(raw).hexdigest()
                assert marker['next_iteration']==state['next_iteration']
                row['status']='complete'
            if not history:
                continue
            assert all(np.isfinite(m['l2_norm_h']) and np.isfinite(m['objective']) and m['rho']==4096.0 for m in history)
            best=min(history,key=lambda m:m['l2_norm_h'])
            final=history[-1]
            row.update(best_residual=best['l2_norm_h'], final_residual=final['l2_norm_h'],
                final_objective=final['objective'], objective_at_best_residual=best['objective'])
            for label, threshold in [('1e4',1e-4),('1e5',1e-5)]:
                feasible=[m for m in history if m['l2_norm_h']<=threshold]
                row[f'success_{label}']=bool(feasible)
                row[f'first_hit_{label}']=feasible[0]['iter']+1 if feasible else None
                row[f'best_feasible_objective_{label}']=min((m['objective'] for m in feasible),default=None)
            row['final_objective_gap']=final['objective']-ref if ref is not None else None
            row['final_objective_gap_pct']=100*(final['objective']-ref)/abs(ref) if ref is not None else None
            feasible_obj=row['best_feasible_objective_1e4']
            row['best_feasible_gap_pct']=100*(feasible_obj-ref)/abs(ref) if ref is not None and feasible_obj is not None else None
            traces.extend(dict(n_bus=bus,seed=seed,iteration=m['iter']+1,residual=m['l2_norm_h'],objective=m['objective'],rho=m['rho']) for m in history)
    summaries=[]
    for bus in BUSES:
        rs=[r for r in rows if r['n_bus']==bus]
        s=dict(n_bus=bus, completed=sum(r['status']=='complete' for r in rs), planned=5)
        for label in ['1e4','1e5']:
            s[f'success_count_{label}']=sum(bool(r.get(f'success_{label}')) for r in rs)
        for key in ['best_residual','final_residual','first_hit_1e4','best_feasible_gap_pct']:
            vals=[r[key] for r in rs if r.get(key) is not None]
            for stat,q in [('q1',.25),('median',.5),('q3',.75)]:
                s[f'{key}_{stat}']=float(np.quantile(vals,q)) if vals else None
        summaries.append(s)
    write_csv(OUT/'seed_results.csv',rows)
    write_csv(OUT/'case_summary.csv',summaries)
    write_csv(OUT/'iterations.csv',traces)
    (OUT/'results.json').write_text(json.dumps(dict(seeds=rows,cases=summaries),indent=2)+'\n')
    complete=sum(r['status']=='complete' for r in rows)
    fmt=lambda x:'—' if x is None else f'{x:.9g}'
    lines=['# C 方案五种 bus × 五 seeds 实验','',f'已完整结束 {complete}/25 个任务。未完成时所有统计均为临时结果。',
      '','配置：float64、single beam、纯 residual 排名、固定 rho=4096；从头初始化，沿用原缩窗机制（最小宽度 1/1024）、alpha=5 与 adaptive QHD。',
      'Seeds：101、202、303、404、505。最多 2000 轮；保留原收敛判据及 100 轮无残差改善停止。',
      '','| bus | 完成 | 达到 1e-4 | 达到 1e-5 | 最优残差中位数 | 最终残差中位数 |',
      '|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f'| {s["n_bus"]} | {s["completed"]}/5 | {s["success_count_1e4"]}/5 | {s["success_count_1e5"]}/5 | {fmt(s["best_residual_median"])} | {fmt(s["final_residual_median"])} |')
    lines += ['', '| bus | seed | 状态 | 轮数 | 最优残差 | 最终 objective | 最终 objective 差距 % |', '|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["n_bus"]} | {r["seed"]} | {r["status"]} | {r["iterations"]} | {fmt(r.get("best_residual"))} | {fmt(r.get("final_objective"))} | {fmt(r.get("final_objective_gap_pct"))} |')
    lines += ['', '参考目标取自 case_data 中对应 answer 文件；2/3-bus 暂无已核验参考最优值，目标差距留空。',
      '最终 objective 差距是数值比较，需结合最终残差判断可行性；阈值内最优目标及差距另存 seed_results.csv。',
      '每个 case 仅五 seeds。此轮从头运行，不能直接等同于此前 seed202 checkpoint 后续 30 轮实验。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(f'Wrote {OUT / "REPORT.md"}; completed={complete}/25')
    return 0 if complete==25 else 2

if __name__=='__main__':
    raise SystemExit(main())
