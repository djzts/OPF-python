from pathlib import Path
import os,sys,json,hashlib
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(r'C:/Users/zzhao3/.codex/visualizations/2026/11/23/01a20ac7-105f-7c61-b395-16810f9190f2/paused_repo_upload_20261204/repo');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
from paper_stationarity import audit,CACHE
from paper_revision_benchmarks import native_functions
from ablation_experiment import jsonable
DATA=ROOT/'results/paper_revision_20261129/paused_20261205T001451Z'
rows=[]
for kind in ('beam_legacy','tnc'):
 for p in sorted((DATA/kind).rglob('result.json')):
  row=json.loads(p.read_text());digest=hashlib.sha256(p.read_bytes()).hexdigest()
  history=json.loads(p.with_name('history.json').read_text())
  assert hashlib.sha256(p.with_name('history.json').read_bytes()).hexdigest()==row['history_sha256']
  assessment=audit(row['bus'],row['final_x'])
  np.testing.assert_allclose(assessment['primal_r2'],row['final_r2'],rtol=1e-9,atol=1e-11)
  np.testing.assert_allclose(assessment['objective'],row['final_objective'],rtol=1e-10,atol=1e-11)
  _,f,g,h,j,bounds=CACHE[row['bus']]
  bh=np.asarray(h(np.asarray(row['best_x']))).reshape(-1)
  np.testing.assert_allclose(float(f(np.asarray(row['best_x']))),row['best_objective'],rtol=1e-10,atol=1e-11)
  np.testing.assert_allclose(np.max(abs(bh)),row['best_rinf'],rtol=1e-8,atol=1e-11)
  if kind=='beam_legacy':
   assert row['seed']==42
   assert len(history)==row['rounds']
   assert sum(v['tnc_nfev'] for v in history)==row['tnc_nfev']
   np.testing.assert_allclose(sum(v['wall_seconds'] for v in history),row['solve_seconds'])
  else:
   assert len(history)==row['iterations']
   assert sum(v['nfev'] for v in row['stages'])==row['tnc_nfev']
  ref=json.loads((ROOT/'results/ablation_exactqp/reference'/f'{row["bus"]}bus.json').read_text())
  assert ref['validated'] and ref['r2']<1e-8
  row.update(kind='beam' if kind=='beam_legacy' else 'tnc',source=str(p),source_sha256=digest,
    final_kkt_inf=assessment['kkt_inf'],final_stationarity_inf=assessment['stationarity_inf'],
    final_complementarity_inf=assessment['complementarity_inf'],
    best_gap_pct=100*(row['best_objective']-ref['objective'])/abs(ref['objective']),
    final_gap_pct=100*(row['final_objective']-ref['objective'])/abs(ref['objective']),reference_cost=ref['objective'])
  folder=OUT/'audits';folder.mkdir(exist_ok=True)
  (folder/(digest+'.json')).write_text(json.dumps(dict(source_sha256=digest,assessment=assessment),default=jsonable,indent=2))
  rows.append(row)
  print(kind,row['bus'],row['initial_index'],'KKT',assessment['kkt_inf'],flush=True)
assert len(rows)==54
(OUT/'run_metrics.json').write_text(json.dumps(rows,default=jsonable,indent=2))
print('ALL54 validated; no science run resumed',flush=True)
