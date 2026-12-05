"""Offline regression tests for the CI artifact protocol (no Stan builds)."""
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest
from stanbench import artifacts as a
from stanbench.aggregate import aggregate
from stanbench.plan import make_plan
from stanbench.supervisor import empty_result


CONFIG = a.read_json(Path(__file__).parents[1] / 'config.json')
CONFIG['paired'] = False
CONFIG['profiles']['full'].update(limit=None, reference_only=False)
RUN = '12345'
REPO = 'example/stan-posterior-benchmark'
SHA = 'a' * 40


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setenv('GITHUB_RUN_ID', RUN)
    monkeypatch.setenv('GITHUB_REPOSITORY', REPO)
    monkeypatch.setenv('GITHUB_RUN_ATTEMPT', '1')
    monkeypatch.setenv('GITHUB_SHA', SHA)
    sources = {k: {**v, 'sha': SHA} for k, v in CONFIG['sources'].items()}
    catalog = [dict(case=f'case-{i:03d}', model=f'model-{i:03d}', dataset='data', reference=None,
                    available=True, has_reference=False, dimension=1, data_bytes=10) for i in range(26)]
    return make_plan(CONFIG, catalog, sources, 'full', shard_size=1)


class FakeAPI:
    def __init__(self):
        self.items = []
        self.paths = {}
        self.downloads = []
        self.latest = 3

    def list(self, run_id):
        assert run_id == RUN
        return list(self.items)

    def json(self, path):
        if path == f'/runs/{RUN}':
            return {'path': '.github/workflows/benchmark.yml', 'status': 'completed',
                    'run_attempt': self.latest, 'head_sha': SHA}
        return next(x for x in self.items if str(x['id']) == path.rsplit('/', 1)[-1])

    def add(self, name, path):
        artifact = {'name': name, 'id': len(self.items) + 1, 'expired': False}
        self.items.append(artifact)
        self.paths[artifact['id']] = path
        return artifact

    def download(self, artifact, folder):
        self.downloads.append(artifact['name'])
        shutil.copytree(self.paths[artifact['id']], folder)


def add_plan(api, tmp_path, plan):
    root = tmp_path / 'locked'
    a.write_json(root / 'plan.json', plan)
    return api.add(f'plan-{RUN}', root)


def add_shard(api, tmp_path, plan, job, attempt=1, status='compile_error'):
    name = f'result-{RUN}-{attempt}-{job["job_id"]}'
    root = tmp_path / 'original' / name
    tasks = plan['shards'][job['shard']]
    actual = {**job, 'run_id': RUN, 'run_attempt': plan['run_attempt'], 'setup_status': 'pass',
              'finished_at': 'now', 'tasks_completed': len(tasks)}
    a.write_json(root / 'job.json', actual)
    for t in tasks:
        r = empty_result(t, job['engine'], status, 'Synthetic result')
        r.update(job_id=job['job_id'], runner=job['runner'], run_id=RUN, run_attempt=plan['run_attempt'])
        folder = root / 'tasks' / t['task_id']
        if status == 'no_reference':
            r.update(compile_status='pass', sampling_status='pass', stage='complete', timings={'sample_s': 2.0})
            a.write_json(folder / 'parameters.json', [{'parameter': 'theta', 'mean': 0.0, 'sd': 1.0, 'mcse_mean': 0.01}])
        a.write_json(folder / 'result.json', r)
    return api.add(name, root)


def test_234_shards_three_attempts(tmp_path, plan, monkeypatch):
    api = FakeAPI()
    add_plan(api, tmp_path, plan)
    jobs = plan['matrix']
    assert len(jobs) == 234
    # One failed shard initially absent; one later job has been rerun twice.
    for job in jobs[1:]:
        add_shard(api, tmp_path, plan, job)
    add_shard(api, tmp_path, plan, jobs[0], attempt=2, status='no_reference')
    add_shard(api, tmp_path, plan, jobs[1], attempt=2)
    latest = add_shard(api, tmp_path, plan, jobs[1], attempt=3, status='no_reference')
    monkeypatch.setenv('GITHUB_RUN_ATTEMPT', '3')
    dest = tmp_path / 'collected'
    assert a.collect(api, RUN, REPO, 0, dest) == SHA
    gathered = a.read_json(dest / 'work/plan.json')
    assert gathered['run_attempt'] == '1'
    assert gathered['sources'] == plan['sources']
    assert gathered['shards'] == plan['shards']
    selected = gathered['artifact_collection']['selected']
    assert len(selected) == 234
    assert gathered['artifact_collection']['missing_jobs'] == []
    assert next(j for j in selected if j['job_id'] == jobs[1]['job_id'])['artifact_id'] == latest['id']
    assert sorted(j['artifact_run_attempt'] for j in selected) == [1]*232 + [2, 3]
    assert len(api.downloads) == 235  # Plan plus exactly one result per shard.
    meta = aggregate(gathered, dest / 'artifacts', tmp_path / 'docs')
    a.check_results(tmp_path / 'docs')
    assert meta['received'] == meta['expected'] == 234
    assert meta['status_counts'] == {'no_reference': 2, 'compile_error': 232}
    assert 'Artifact collection' in (tmp_path / 'docs/summary.md').read_text(encoding='utf-8')
    # The original snapshot remains reproducible; future artifacts not selected.
    first, missing = a.select_results(api.items, plan, 1)
    assert len(first) == 233 and missing == [jobs[0]['job_id']]


def test_reuse_plan_and_direct_id(tmp_path, plan):
    api = FakeAPI()
    assert a.restore_plan(api, RUN, REPO, SHA, 1, tmp_path / 'absent') is None
    artifact = add_plan(api, tmp_path, plan)
    assert a.restore_plan(api, RUN, REPO, SHA, 3, tmp_path / 'restored') == artifact
    a.fetch_plan(api, artifact['id'], RUN, REPO, SHA, 3, tmp_path / 'direct')
    assert a.read_json(tmp_path / 'direct/plan.json') == plan
    with pytest.raises(ValueError, match='does not match'):
        a.restore_plan(api, RUN, REPO, 'b'*40, 3, tmp_path / 'bad')
    api.items.clear()
    add_shard(api, tmp_path, plan, plan['matrix'][0])
    with pytest.raises(RuntimeError, match='refusing to relock'):
        a.restore_plan(api, RUN, REPO, SHA, 3, tmp_path / 'unsafe')


def test_missing_vs_invalid(tmp_path, plan):
    api = FakeAPI()
    add_plan(api, tmp_path, plan)
    dest = tmp_path / 'collected'
    a.collect(api, RUN, REPO, 1, dest)
    meta = aggregate(a.read_json(dest / 'work/plan.json'), dest / 'artifacts', tmp_path / 'docs')
    assert meta['received'] == 0 and meta['status_counts']['missing'] == 234
    a.check_results(tmp_path / 'docs')
    artifact = add_shard(api, tmp_path, plan, plan['matrix'][0], attempt=2)
    folder = api.paths[artifact['id']]
    job = a.read_json(folder / 'job.json')
    job['run_attempt'] = '2'  # Incompatible plan, not merely a different execution attempt.
    a.write_json(folder / 'job.json', job)
    with pytest.raises(ValueError, match='wrong locked plan'):
        a.collect(api, RUN, REPO, 2, tmp_path / 'invalid')


def test_setup_failure_is_rerunnable_but_compile_failure_is_data(tmp_path, plan):
    api = FakeAPI()
    add_plan(api, tmp_path, plan)
    job = plan['matrix'][0]
    artifact = add_shard(api, tmp_path, plan, job)
    folder = api.paths[artifact['id']]
    plan_path = tmp_path / 'locked/plan.json'
    a.check_shard(plan_path, job['job_id'], folder)
    actual = a.read_json(folder / 'job.json')
    actual['setup_status'] = 'fail'
    a.write_json(folder / 'job.json', actual)
    with pytest.raises(RuntimeError, match='setup failed'):
        a.check_shard(plan_path, job['job_id'], folder)


def test_pagination(monkeypatch):
    items = [{'id': i} for i in range(237)]
    api = a.Artifacts(REPO, 'test-token')
    pages = []
    def response(path, per_page, page):
        pages.append(page)
        return {'total_count': len(items), 'artifacts': items[(page-1)*per_page:page*per_page]}
    monkeypatch.setattr(api, 'json', response)
    assert api.list(RUN) == items and pages == [1, 2, 3]
    monkeypatch.setattr(api, 'json', lambda *args, **kwargs: {'total_count': 237, 'artifacts': items[:99]})
    with pytest.raises(RuntimeError, match='Incomplete'):
        api.list(RUN)


class Response:
    def __init__(self, status, headers=None, data=b'', text=''):
        self.status_code, self.headers, self.data, self.text = status, headers or {}, data, text
    def __enter__(self): return self
    def __exit__(self, *exc): pass
    def iter_content(self, chunk_size): yield self.data


def test_serial_download_rate_limit_checksum_and_safe_zip(tmp_path, monkeypatch):
    api = a.Artifacts(REPO, 'test-token')
    sleeps = []
    monkeypatch.setattr(a.time, 'sleep', sleeps.append)
    response = Response(403, {'Retry-After': '65'}, text='secondary rate limit')
    redirect = Response(302, {'Location': 'https://storage.example/file'})
    calls = iter([response, redirect, redirect])
    monkeypatch.setattr(api, 'get', lambda path: next(calls))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as archive:
        archive.writestr('plan.json', '{"ok": true}')
    valid = buf.getvalue()
    blobs = iter([Response(200, data=b'corrupt'), Response(200, data=valid)])
    monkeypatch.setattr(api.blob, 'get', lambda *args, **kwargs: next(blobs))
    item = {'id': 42, 'name': 'plan-12345', 'digest': 'sha256:'+hashlib.sha256(valid).hexdigest()}
    api.download(item, tmp_path / 'download')
    assert a.read_json(tmp_path / 'download/plan.json') == {'ok': True}
    assert sleeps[0] >= 65 and len(sleeps) == 2
    malicious = io.BytesIO()
    with zipfile.ZipFile(malicious, 'w') as archive:
        archive.writestr('../outside', 'bad')
    monkeypatch.setattr(api, 'get', lambda *args: redirect)
    monkeypatch.setattr(api.blob, 'get', lambda *args, **kwargs: Response(200, data=malicious.getvalue()))
    with pytest.raises(RuntimeError, match='Unsafe archive'):
        api.download({'id': 43, 'name': 'unsafe'}, tmp_path / 'unsafe')
    assert not (tmp_path / 'outside').exists()
