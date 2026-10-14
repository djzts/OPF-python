#!/usr/bin/env python3
"""Report new rounds only; distinguish incomplete jobs from completed evidence."""
import csv
import json
import pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/14bus_threshold_seed202_20261005'
source = pickle.loads((OUT / 'source.pkl').read_bytes())['state']
start = source['next_iteration']
rows = []
traces = []
for variant in 'ABC':
    path = OUT / variant / 'latest.pkl'
    if not path.exists():
        rows.append(dict(variant=variant, rounds=0, status='missing'))
        continue
    state = pickle.loads(path.read_bytes())['state']
    metrics = [m for m in state['metric_history'] if start <= m['iter'] < start+30]
    if not metrics:
        rows.append(dict(variant=variant, rounds=0, status='no new rounds'))
        continue
    best = min(metrics, key=lambda m:m['l2_norm_h'])
    feasible = [m for m in metrics if m['l2_norm_h'] <= 1e-4]
    row = dict(variant=variant, rounds=len(metrics), status='complete' if len(metrics)==30 else 'incomplete',
        best_residual=best['l2_norm_h'], final_residual=metrics[-1]['l2_norm_h'],
        improvement_vs_source_best_pct=100*(source['best_residual']-best['l2_norm_h'])/source['best_residual'],
        objective_at_best=best['objective'], final_objective=metrics[-1]['objective'],
        rounds_le_1e4=len(feasible), rounds_le_1e5=sum(m['l2_norm_h']<=1e-5 for m in metrics),
        first_le_1e4_round=feasible[0]['iter']-start+1 if feasible else None,
        best_objective_le_1e4=min((m['objective'] for m in feasible),default=None),
        rho_min=min(m['rho'] for m in metrics),rho_max=max(m['rho'] for m in metrics),
        shrink_rounds=sum(m['bound_shrink_applied'] for m in metrics))
    rows.append(row)
    traces.extend(dict(variant=variant, round=m['iter']-start+1, **m) for m in metrics)
(OUT/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
for filename, data in [('comparison.csv',rows),('iterations.csv',traces)]:
    keys=list(dict.fromkeys(k for row in data for k in row))
    with (OUT/filename).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(data)
lines=['# 14-bus seed202 阈值平台验证','',f'共同起点：已完成 {start} 轮；历史最优 residual={source["best_residual"]:.12g}；末轮 residual={source["metric_history"][-1]["l2_norm_h"]:.12g}。',
'','A：原配置；B：全局窗口宽度恢复为原始的 1/32，暂停缩窗；C：原小窗口、纯 residual 排名、固定 rho=4096。',
'三组均关闭收敛及耐心提前停止，各新增 30 轮；其余状态继承同一冻结 checkpoint。以下仅统计新增轮次。','',
'| 组 | 完成轮数 | 状态 | 最优 residual | 最终 residual | ≤1e-4 轮数 | ≤1e-5 轮数 | 最优 residual 对应目标 |',
'|---|---:|---|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append(f'| {r["variant"]} | {r["rounds"]} | {r["status"]} | '+ ' | '.join(f'{r[k]:.9g}' if isinstance(r.get(k),(float,int)) else '—' for k in ['best_residual','final_residual','rounds_le_1e4','rounds_le_1e5','objective_at_best'])+' |')
if all(r['status']=='complete' for r in rows):
    winner=min(rows,key=lambda r:r['best_residual'])
    lines.extend(['',f'新增 30 轮中最小 residual 来自 {winner["variant"]} 组：{winner["best_residual"]:.12g}。',
    '单 checkpoint、单 seed 的短程对照只提供机制线索；C 同时改变排名与 rho，不能拆分两者各自贡献。'])
else:
    lines.extend(['','实验尚未全部完成；不作最终优劣判断。'])
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
