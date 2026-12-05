"""Exercise the new planner, whole-shard retry contract and timing estimands."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from stanbench.aggregate import aggregate, paired_speedups, speedup_summary
from stanbench.artifacts import check_shard, select_results
from stanbench.catalog import load_reference
from stanbench.common import read_json, write_json
from stanbench.paired import ENGINES, order, preflight_ok, result_folder, synthetic_cases
from stanbench.plan import make_plan
from stanbench.supervisor import empty_result

ROOT = Path(__file__).resolve().parents[1]


def fixture_plan(**kwargs):
    cfg = read_json(ROOT / 'config.json')
    cfg['reference_selection'] = str(ROOT / 'reference50.json')
    cases = read_json(cfg['reference_selection'])['cases']
    catalog = [dict(c, available=True, has_reference=True, dimension=c['previous_scalar_outputs'], data_bytes=100) for c in cases]
    sources = {k: dict(v, sha='a'*40) for k, v in cfg['sources'].items()}
    return make_plan(cfg, catalog, sources, 'full', **kwargs), cfg, catalog, sources


def test_fixed_selection_and_rotation():
    p, cfg, catalog, sources = fixture_plan(repeats=3)
    assert len(p['matrix']) == 15
    assert sum(map(len, p['shards'])) == 150
    assert all(j['engine'] == 'paired' for j in p['matrix'])
    cases = [set(t['case'] for t in s) for s in p['shards']]
    assert sum(map(len, cases)) == len(set.union(*cases)) == 50
    for case in set.union(*cases):
        seq = [order(case, rep) for rep in range(1, 4)]
        assert all(set(s) == set(ENGINES) for s in seq)
        assert all(set(s[i] for s in seq) == set(ENGINES) for i in range(3))
    p2 = make_plan(cfg, catalog, sources, 'full', repeats=3, shard_size=50)
    assert len(p2['matrix']) == 3
    catalog[0]['has_reference'] = False
    with pytest.raises(ValueError, match='Required case'):
        make_plan(cfg, catalog, sources, 'full')
    with pytest.raises(ValueError, match='No eligible'):
        make_plan(cfg, catalog, sources, 'full', pattern='nonexistent')


def test_actual_nested_reference_and_gate(tmp_path):
    cases = synthetic_cases(tmp_path, {'chains': 4, 'draws': 1000})
    assert len(cases) == 2
    ref = load_reference(tmp_path, next(c for c in cases if c['case'] == 'analytic_normal'))
    assert len(ref) == 8 and ref['m[1,2]'].shape == (4,4000)
    np.testing.assert_allclose(ref['theta']+1, ref['shifted'])
    r = dict(compile_status='pass', sampling_status='pass', status='pass', analytic=True,
             accuracy=dict(reference_parameters=8, compared=8, missing=[], omitted=[]))
    assert preflight_ok(r)
    assert not preflight_ok(dict(r, status='accuracy_warning'))
    assert preflight_ok(dict(r, status='diagnostic_warning', analytic=False))
    assert not preflight_ok(dict(r, accuracy=dict(r['accuracy'], compared=7)))


def test_ratio_is_paired_not_ratio_of_medians():
    rows = []
    for rep, baseline, test in [(1, 2, 1), (2, 100, 25), (3, 10, 10)]:
        for engine, seconds in [('cmdstan',baseline), ('pystan2',test)]:
            rows.append(dict(case='a', runner='linux', engine=engine, job_id='j', runner_session_id='uuid', repeat=rep,
                             seed=rep, execution_attempt=2, sampling_status='pass', status='pass' if rep != 3 else 'diagnostic_warning', sample_s=seconds))
    results = paired_speedups(rows)
    a = next(r for r in results if r['quality']=='all')
    b = next(r for r in results if r['quality']=='pass')
    assert (a['speedup'], a['pairs']) == (2,3)
    assert (b['speedup'], b['pairs']) == (3,2)
    assert speedup_summary(results)[0]['geometric_mean_speedup'] == pytest.approx(2)
    # One engine from a different host, attempt, or seed cannot form a pair.
    for change in ({'runner_session_id':'other'}, {'execution_attempt':3}, {'seed':999}):
        changed = [rows[0], dict(rows[1], **change)]
        assert paired_speedups(changed) == []


def test_paired_aggregation_and_retry(tmp_path):
    p, _, _, _ = fixture_plan(pattern='Rate_1_data-Rate_1_model', repeats=1)
    p['run_id']='123'
    job = p['matrix'][0]
    task = p['shards'][0][0]
    folder = tmp_path / 'artifacts' / job['job_id']
    state = dict(job, run_id='123', run_attempt=p['run_attempt'], execution_attempt='2', runner_session_id='one',
                 setup_status='pass', tasks_completed=3, finished_at='done', artifact_run_attempt=2, engine_setups={})
    write_json(folder/'job.json',state)
    for i, engine in enumerate(ENGINES, 1):
        dest = folder/'tasks'/result_folder(task,engine)
        row = empty_result(task,engine,'pass','',stage='complete')
        row.update(compile_status='pass', sampling_status='pass', job_id=job['job_id'], runner=job['runner'], run_id='123',
                   run_attempt=p['run_attempt'], execution_attempt='2', runner_session_id='one', timings={'sample_s': i})
        write_json(dest/'result.json',row)
        write_json(dest/'parameters.json',[{'parameter':'theta','mean':0,'sd':1}])
    plan_path = tmp_path/'plan.json'
    write_json(plan_path,p)
    check_shard(plan_path,job['job_id'],folder)
    output = tmp_path/'data'
    meta = aggregate(p,folder.parent,output)
    assert meta['expected']==9 and meta['received']==3
    assert len(read_json(output/'overview.json')['paired_speedups'])==4
    f = folder/'tasks'/result_folder(task,'pystan2')/'result.json'
    r = read_json(f);r['runner_session_id']='wrong';write_json(f,r)
    with pytest.raises(RuntimeError,match='infrastructure failure'):
        check_shard(plan_path,job['job_id'],folder)
    meta=aggregate(p,folder.parent,output)
    assert meta['artifact_errors'] and meta['received']==2
    items=[{'name':f'result-123-{i}-{job["job_id"]}', 'id':i} for i in [1,2]]
    items += [{'name':f'draws-123-2-{job["job_id"]}','id':3}]
    selected, missing = select_results(items,p,2)
    assert selected[job['job_id']][1]['id']==2 and len(missing)==2


def test_checkout_disables_global_autocrlf(tmp_path, monkeypatch):
    import subprocess
    from stanbench.common import checkout, sha256
    source = tmp_path / 'source'
    source.mkdir()
    global_config = tmp_path / 'gitconfig'
    global_config.write_text('[core]\n\tautocrlf = true\n', encoding='utf-8')
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', str(global_config))
    def git(*args):
        return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()
    git('init')
    (source/'example.stan').write_bytes(b'parameters {real x;}\nmodel {x ~ normal(0,1);}\n')
    git('add', 'example.stan')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', 'fixture')
    dest = checkout({'url':source.as_uri(), 'sha':git('rev-parse','HEAD')}, tmp_path/'checkout')
    assert sha256(dest/'example.stan') == sha256(source/'example.stan')
    assert b'\r\n' not in (dest/'example.stan').read_bytes()


def test_worker_saves_numeric_draws_and_separate_build_phases(tmp_path, monkeypatch):
    from stanbench.engines import ENGINES as adapters
    from stanbench.worker import execute
    p, _, _, _ = fixture_plan()
    settings = {'chains':4, 'draws':1000, 'warmup':1000, 'max_treedepth':10, 'max_parameters':125}
    db = tmp_path/'synthetic'
    task = next(c for c in synthetic_cases(db, settings) if c['case']=='analytic_beta')
    task.update(preflight=False, reuse_model=True)
    class Fake:
        def compile(self, *args): pass
        def sample(self, *args): return {}
        def extract(self, task):
            rng = np.random.default_rng(42)
            shape=(4,1000)
            return {'p':rng.beta(6,9,shape), 'divergent__':np.zeros(shape), 'treedepth__':np.ones(shape),
                    'energy__':rng.normal(size=shape), 'n_leapfrog__':np.full(shape,3.)}
    monkeypatch.setitem(adapters,'pystan2',Fake)
    folder = tmp_path/'worker';folder.mkdir()
    r=execute(task,p,'pystan2',db,folder,folder/'result.json')
    assert r['sampling_status']=='pass' and r['stage']=='complete'
    assert r['raw_draws_status']=='saved' and r['leapfrog_total']==12000
    assert 'cached_build_s' in r['timings'] and 'cached_pipeline_s' in r['timings']
    assert 'compile_s' not in r['timings'] and 'cold_pipeline_s' not in r['timings']
    with np.load(folder/'draws.npz',allow_pickle=False) as z:
        assert z['draws'].shape==(4,1000,5)
    assert len(read_json(folder/'draw_names.json'))==5
