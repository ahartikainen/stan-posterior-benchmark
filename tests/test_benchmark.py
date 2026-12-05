import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from stanbench.accuracy import analyze, comparison, holm_rejected, summarize
from stanbench.aggregate import aggregate
from stanbench.catalog import canonical, discover, load_case, load_reference
from stanbench.common import read_json, stable_seed, write_json
from stanbench.engines import ENGINES, cmdstan_args, normalize_draws, read_cmdstan_csv
from stanbench.plan import make_plan
from stanbench.supervisor import supervised
from stanbench.worker import execute

CONFIG = read_json(Path(__file__).parents[1] / 'config.json')
CONFIG['paired'] = False
THRESHOLDS = CONFIG['thresholds']


def zip_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(path.name.removesuffix('.zip'), json.dumps(obj))


def iid(seed, n=500):
    rng = np.random.default_rng(seed)
    return {'theta[1]': rng.normal(size=(4, n)), 'divergent__': np.zeros((4, n)),
            'treedepth__': np.full((4, n), 4.), 'energy__': rng.normal(size=(4, n))}


@pytest.fixture
def fixture_db(tmp_path):
    root = tmp_path / 'posterior_database'
    (root / 'models/stan').mkdir(parents=True)
    (root / 'models/stan/model.stan').write_text('parameters { real theta; } model { theta ~ normal(0, 1); }')
    zip_json(root / 'data/data/data.json.zip', {'N': 1})
    arr = iid(123, 1000)['theta[1]']
    zip_json(root / 'reference_posteriors/draws/draws/shared.json.zip', [{'theta[1]': x.tolist()} for x in arr])
    for case in ['fixture-centered', 'fixture-noncentered']:
        write_json(root / f'posteriors/{case}.json', {'model_name':'model','data_name':'data','reference_posterior_name':'shared','dimensions':{'theta':1}})
    write_json(root / 'posteriors/no-ref.json', {'model_name':'model','data_name':'data'})
    return root


def plan_for(root, **kwargs):
    sources = {k:{**v,'sha':'a'*40} for k,v in CONFIG['sources'].items()}
    return make_plan(CONFIG, discover(root), sources, 'smoke', **kwargs)


def test_catalog_shared_reference_and_integrity(fixture_db):
    cases = discover(fixture_db)
    assert len(cases) == 3
    case = cases[0]
    assert case['reference'] == 'shared'
    assert load_case(fixture_db, case)[1] == {'N':1}
    assert load_reference(fixture_db, case)['theta[1]'].shape == (4,1000)
    (fixture_db / 'models/stan/model.stan').write_text('corrupt')
    with pytest.raises(ValueError,match='hash mismatch'):
        load_case(fixture_db,case)


def test_draw_order_and_normalization():
    a = np.arange(4*6*2).reshape(4,6,2)
    out = normalize_draws(['x.1.2','lp__'],a,4,6)
    assert canonical('x.1.2') == 'x[1,2]'
    np.testing.assert_array_equal(out['x[1,2]'],a[:,:,0])
    with pytest.raises(ValueError,match='shape'):
        normalize_draws(['x','lp__'],a,6,4)
    with pytest.raises(ValueError,match='Duplicate'):
        normalize_draws(['x.1','x[1]'],a,4,6)


def test_plan_repeat_seed_shards(fixture_db):
    p = plan_for(fixture_db,repeats=2,shard_size=1)
    assert len(p['matrix']) == 36
    tasks = [t for b in p['shards'] for t in b]
    assert len(tasks) == len({t['task_id'] for t in tasks}) == 4
    assert len({t['seed'] for t in tasks}) == 4
    assert any(x['case']=='no-ref' for x in p['excluded'])
    assert all(t['seed']==stable_seed(CONFIG['seed'],t['case'],t['repeat']) for t in tasks)
    assert len(plan_for(fixture_db,pattern='no-ref')['matrix']) == 9


def test_arviz_accuracy_and_missing_reference():
    a = iid(42,1000)
    b = iid(43,2000)
    s = {'chains':4,'draws':1000,'max_treedepth':10,'max_parameters':10}
    r = analyze(a,{'theta[1]': b['theta[1]']},s,THRESHOLDS)
    assert r['status'] == 'pass',r
    assert r['parameters'][0]['rhat'] < 1.01
    assert r['parameters'][0]['ref_mean'] == pytest.approx(b['theta[1]'].mean())
    assert 'mean_effect' in r['parameters'][0]
    assert analyze(a,{},s,THRESHOLDS)['status']=='no_reference'
    a['theta[1]'] += 2
    assert analyze(a,{'theta[1]':b['theta[1]']},s,THRESHOLDS)['status']=='accuracy_mismatch'
    assert analyze(a,{'missing':b['theta[1]']},s,THRESHOLDS)['status']=='accuracy_mismatch'
    a['theta[1]'][0,0]=np.nan
    assert analyze(a,{'theta[1]':b['theta[1]']},s,THRESHOLDS)['status']=='accuracy_mismatch'


def test_holm_and_constant():
    assert holm_rejected({'a':.001,'b':.02,'c':.03},.05)=={'a','b','c'}
    a = summarize({'x':np.ones((4,50))})
    b = summarize({'x':np.zeros((4,50))})
    assert comparison(a,b,THRESHOLDS)['status']=='mismatch'
    assert comparison(a,a,THRESHOLDS)['status']=='pass'


def test_native_csv_and_args(tmp_path, fixture_db):
    p=tmp_path/'draw.csv';p.write_text('# metadata\nlp__,theta.1\n-1,2\n-3,4\n# time\n')
    names,a=read_cmdstan_csv(p)
    assert names==('lp__','theta.1') and a.shape==(2,2)
    task=plan_for(fixture_db)['shards'][0][0]
    cmd=cmdstan_args('test.exe','data.json','draw.csv',task,2)
    assert 'id=2' in cmd and 'sig_figs=18' in cmd and 'save_warmup=0' in cmd


def test_worker_recovery_and_aggregate(tmp_path, fixture_db, monkeypatch):
    plan=plan_for(fixture_db)
    task=plan['shards'][0][0]
    job=next(j for j in plan['matrix'] if j['engine']=='pystan2')
    class Fake:
        def compile(self,*a): pass
        def sample(self,*a): return {}
        def extract(self,task): return iid(99,task['settings']['draws'])
    monkeypatch.setitem(ENGINES,'pystan2',Fake)
    artifacts=tmp_path/'artifacts'
    folder=artifacts/job['job_id']
    task_folder=folder/'tasks'/task['task_id']
    task_folder.mkdir(parents=True)
    write_json(folder/'job.json',{**job,'run_id':plan['run_id'],'run_attempt':plan['run_attempt'],'setup_status':'pass'})
    r=execute(task,plan,'pystan2',fixture_db,task_folder,task_folder/'result.json')
    assert r['compile_status']=='pass' and r['sampling_status']=='pass'
    assert r['stage']=='complete' and r['ess_bulk_min_per_s']>0
    r.update(job_id=job['job_id'],runner=job['runner'],run_id=plan['run_id'],run_attempt=plan['run_attempt'])
    write_json(task_folder/'result.json',r)
    class Broken(Fake):
        def compile(self,*a): raise RuntimeError('syntax error')
    monkeypatch.setitem(ENGINES,'pystan2',Broken)
    bad=tmp_path/'bad';bad.mkdir()
    r2=execute(task,plan,'pystan2',fixture_db,bad,bad/'result.json')
    assert r2['status']=='compile_error' and r2['compile_status']=='fail'
    output=tmp_path/'docs/data'
    m=aggregate(plan,artifacts,output)
    assert m['received']==1 and m['expected']==18 and m['status_counts']['missing']==17
    o=read_json(output/'overview.json')
    assert len(o['models'])==2 and len(o['groups'])==18
    assert (output/'parameters.csv').read_text().count('theta[1]')==1
    assert all((output/x).is_file() for x in ['results.csv','model_summary.csv','peer_comparisons.csv','summary.md','plan.json'])
    assert all((output/m['detail']).is_file() for m in o['models'])


def test_supervisor_timeout(tmp_path):
    r=supervised([sys.executable,'-c','import time; time.sleep(20)'],tmp_path/'worker.log',.4)
    assert r['timed_out'] and r['process_wall_s']<20
    r=supervised([sys.executable,'-c','print(123)'],tmp_path/'ok.log',10)
    assert not r['timed_out'] and r['exit_code']==0
    assert '123' in (tmp_path/'ok.log').read_text()
