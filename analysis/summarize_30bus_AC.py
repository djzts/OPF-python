#!/usr/bin/env python3
"""Compare two fixed-budget 30-bus continuations from one frozen checkpoint."""
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/30bus_AC_20261013'

def main():
    payload=pickle.loads((OUT/'source.pkl').read_bytes());s=payload['state'];start=s['next_iteration']
    ref=float(re.search(r'Objective Function Value:\s*([-+0-9.eE]+)',(ROOT/'case_data/30 bus-answer.txt').read_text())[1])
    rows=[];traces=[]
    for v in 'AC':
        r=dict(variant=v,rounds=0,status='pending');rows.append(r)
        p=OUT/v/'latest.pkl'
        if not p.exists():continue
        raw=p.read_bytes();d=pickle.loads(raw);state=d['state'];h=[m for m in state['metric_history'] if start<=m['iter']<start+30]
        r.update(rounds=len(h),status='incomplete')
        done=p.with_suffix('.done.json')
        if done.exists():
            assert json.loads(done.read_text())['checkpoint_sha256']==hashlib.sha256(raw).hexdigest()
            assert len(h)==30 and state['next_iteration']==start+30
            r['status']='complete'
        if not h:continue
        best=min(h,key=lambda m:m['l2_norm_h']);last=h[-1]
        r.update(best_residual=best['l2_norm_h'],final_residual=last['l2_norm_h'],final_objective=last['objective'],
            objective_at_best=best['objective'],final_objective_gap=last['objective']-ref,
            final_objective_gap_pct=100*(last['objective']-ref)/abs(ref),
            improvement_vs_source_best_pct=100*(s['best_residual']-best['l2_norm_h'])/s['best_residual'])
        for label,t in [('1e4',1e-4),('1e5',1e-5)]:
            f=[m for m in h if m['l2_norm_h']<=t];r[f'rounds_le_{label}']=len(f)
            r[f'first_hit_{label}']=f[0]['iter']-start+1 if f else None
            r[f'best_feasible_objective_{label}']=min((m['objective'] for m in f),default=None)
        traces.extend(dict(variant=v,**m) for m in h)
    for filename,data in [('comparison.csv',rows),('iterations.csv',traces)]:
        with (OUT/filename).open('w') as f:
            wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));wr.writeheader();wr.writerows(data)
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    fmt=lambda v:'—' if v is None else f'{v:.10g}'
    lines=['# 30-bus A/C 后期精修验证','',f'共同起点：seed303 float64 原配置，已完成 {start} 轮；当前 residual={s["metric_history"][-1]["l2_norm_h"]:.12g}，历史最优={s["best_residual"]:.12g}，rho={s["rho"]}。',
      'A 延续 checkpoint 配置；C 改为纯 residual 排名、固定 rho=4096。保留当前点/乘子/alpha/窗口，各新增 30 轮，关闭提前停止。',
      '源 checkpoint 已经 rho=4096，因此主要区别是候选排名。未加入旧 escape 实验的额外修复操作。','',
      '| 组 | 状态 | 轮数 | 最优 residual | 最终 residual | 最终 objective | 目标差距 % | ≤1e-4 轮数 |',
      '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["variant"]} | {r["status"]} | {r["rounds"]} | '+' | '.join(fmt(r.get(k)) for k in ['best_residual','final_residual','final_objective','final_objective_gap_pct','rounds_le_1e4'])+' |')
    lines+=['',f'参考 objective={ref}；残差不达标时，目标差距不能作为可行解最优性证据。只统计新增轮次；单 checkpoint 对照不代表多 seed 稳定性。']
    if not all(r['status']=='complete' for r in rows):lines+=['','尚未全部完成，不作最终判断。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return 0 if all(r['status']=='complete' for r in rows) else 2
if __name__=='__main__':raise SystemExit(main())
