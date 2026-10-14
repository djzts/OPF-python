#!/usr/bin/env python3
"""Compare warmup and C-only rounds without crediting inherited history to C."""
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
NAME='two_stage_C_20261012'
OUT=ROOT/'reports'/NAME

def read(path):return pickle.loads(path.read_bytes())
def verified(path):
    marker=path.with_suffix('.done.json')
    if not marker.exists():return False
    assert json.loads(marker.read_text())['checkpoint_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    return True

def main():
    rows=[]
    for bus in (2,3,5,9,14):
        ref_path=ROOT/'case_data'/f'{bus}bus-answer.txt'
        ref=float(re.search(r'Objective Function Value:\s*([-+0-9.eE]+)',ref_path.read_text())[1]) if ref_path.exists() else None
        for seed in (101,202,303,404,505):
            folder=ROOT/'checkpoints'/NAME/f'{bus}bus/seed_{seed}'
            warm,latest=folder/'warmup.pkl',folder/'latest.pkl'
            r=dict(bus=bus,seed=seed,status='warmup pending',polish_rounds=0,reference_objective=ref);rows.append(r)
            if not warm.exists():continue
            wp=read(warm);w=wp['state'];wh=w['metric_history']
            assert wp['n_bus']==bus and wp['config']['simbi_seed']==seed
            done=verified(warm)
            r.update(status='polish pending' if done else 'warmup running',warmup_rounds=len(wh))
            if not wh:continue
            r.update(warmup_best=min(m['l2_norm_h'] for m in wh),warmup_final=wh[-1]['l2_norm_h'],warmup_objective=wh[-1]['objective'])
            for tag,t in [('1e4',1e-4),('1e5',1e-5)]:
                r[f'warmup_hit_{tag}']=any(m['l2_norm_h']<=t for m in wh)
                r[f'combined_hit_{tag}']=r[f'warmup_hit_{tag}']
            if not latest.exists():continue
            assert done
            pp=read(latest);ps=pp['state'];c=pp['config']
            assert pp['n_bus']==bus and c['simbi_seed']==seed
            assert c['candidate_ranking_mode']=='residual_only' and c['rho']==c['rho_min']==c['rho_max']==4096
            start=w['next_iteration'];h=[m for m in ps['metric_history'] if m['iter']>=start]
            assert all(np.isfinite(m['l2_norm_h']) and np.isfinite(m['objective']) and m['rho']==4096 for m in h)
            r.update(status='polish running',polish_rounds=len(h))
            if verified(latest):
                assert len(h)==30 and ps['next_iteration']==start+30
                r['status']='complete'
            if not h:continue
            best=min(h,key=lambda m:m['l2_norm_h']);last=h[-1]
            r.update(polish_best=best['l2_norm_h'],polish_final=last['l2_norm_h'],polish_objective=last['objective'],
                best_improvement_pct=100*(r['warmup_best']-best['l2_norm_h'])/r['warmup_best'],
                final_objective_gap_pct=100*(last['objective']-ref)/abs(ref) if ref is not None else None)
            for tag,t in [('1e4',1e-4),('1e5',1e-5)]:
                f=[m for m in h if m['l2_norm_h']<=t]
                r[f'polish_hit_{tag}']=bool(f)
                r[f'combined_hit_{tag}']=r[f'warmup_hit_{tag}'] or bool(f)
                r[f'polish_first_hit_{tag}']=f[0]['iter']-start+1 if f else None
                r[f'polish_best_feasible_objective_{tag}']=min((m['objective'] for m in f),default=None)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'seed_results.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));wr.writeheader();wr.writerows(rows)
    (OUT/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    completed=sum(r['status']=='complete' for r in rows)
    fmt=lambda v:'—' if v is None else f'{v:.8g}'
    lines=['# 原配置 → C 后期精修','',f'完成 {completed}/25；未完成时统计为临时结果。',
      '原配置按原收敛、100 轮无改善或 2000 轮上限停止后切换；C 保留当前点/乘子/alpha/窗口，纯 residual 排名、固定 rho=4096，追加 30 轮。',
      '5/9/14-bus 复用已核验完成的原配置实验；2/3-bus 补跑。五种 bus × seeds 101/202/303/404/505；最多五张 GPU。','',
      '| bus | 完成 | 原配置达 1e-4 | C 阶段达 1e-4 | 两阶段累计达 1e-4 | C 阶段达 1e-5 |',
      '|---|---:|---:|---:|---:|---:|']
    for bus in (2,3,5,9,14):
        rs=[r for r in rows if r['bus']==bus]
        vals=[sum(r['status']=='complete' for r in rs)]+[sum(bool(r.get(k)) for r in rs) for k in ['warmup_hit_1e4','polish_hit_1e4','combined_hit_1e4','polish_hit_1e5']]
        lines.append(f'| {bus} | '+' | '.join(f'{v}/5' for v in vals)+' |')
    lines+=['','| bus | seed | 状态 | C 轮数 | 原配置最优残差 | C 最优残差 | C 最终残差 | C 最终 objective | 目标差距 % |',
      '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {r["bus"]} | {r["seed"]} | {r["status"]} | {r["polish_rounds"]} | '+' | '.join(fmt(r.get(k)) for k in ['warmup_best','polish_best','polish_final','polish_objective','final_objective_gap_pct'])+' |')
    lines+=['','C 指标只统计切换后新增的轮次。2/3-bus 暂无核验参考最优值，目标差距留空；目标差距必须结合残差理解。',
      '未设置额外原配置续跑对照，因此前后改善不能单独归因于切换策略。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(f'Wrote {OUT / "REPORT.md"}; completed={completed}/25')
    return 0 if completed==25 else 2
if __name__=='__main__':raise SystemExit(main())
