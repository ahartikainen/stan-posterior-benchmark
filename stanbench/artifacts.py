"""Immutable run plans and serial, attempt-aware GitHub artifact collection."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath

import requests


class TransientError(Exception):
    def __init__(self, message, delay=0):
        super().__init__(message)
        self.delay = delay


def rate_delay(response):
    """Honor GitHub's rate-limit headers, with a conservative minimum."""
    h = response.headers
    delay = 60.0
    try:
        delay = max(delay, float(h.get('Retry-After', '0')) + 1)
    except ValueError:
        pass
    if h.get('X-RateLimit-Remaining') == '0':
        try:
            delay = max(delay, float(h['X-RateLimit-Reset']) - time.time() + 2)
        except (KeyError, ValueError):
            pass
    return delay


def check_api(response):
    status = response.status_code
    if status == 429 or (status == 403 and (
        'rate limit' in response.text.lower()
        or 'Retry-After' in response.headers
        or response.headers.get('X-RateLimit-Remaining') == '0'
    )):
        raise TransientError(f'GitHub API rate limit (HTTP {status})', rate_delay(response))
    if status in (408, 500, 502, 503, 504):
        raise TransientError(f'GitHub API HTTP {status}')
    if status not in (200, 302):
        raise RuntimeError(f'GitHub API HTTP {status}: {response.text[:400]}')


def retry(label, operation):
    for i in range(8):
        try:
            return operation()
        except (TransientError, requests.exceptions.RequestException, zipfile.BadZipFile) as exc:
            if i == 7:
                raise RuntimeError(f'{label}: exhausted retries ({type(exc).__name__})') from None
            detail = str(exc) if isinstance(exc, TransientError) else type(exc).__name__
            delay = max(min(300, 5 * 2**i), getattr(exc, 'delay', 0) * (2**min(i, 2)))
            print(f'{label}: {detail}; retry {i+1}/7 in {delay:.0f}s', flush=True)
            time.sleep(delay)


class Artifacts:
    def __init__(self, repo, token):
        self.root = f'https://api.github.com/repos/{repo}/actions'
        self.api = requests.Session()
        self.api.headers.update({
            'Authorization': f'Bearer {token}',
            'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28',
        })
        self.blob = requests.Session()  # No GitHub token on signed storage URLs.

    def get(self, path, **kwargs):
        # Serial requests with a minimum interval; never fan out 200 downloads.
        time.sleep(1.0)
        return self.api.get(self.root + path, timeout=(20, 90), allow_redirects=False, **kwargs)

    def json(self, path, **params):
        def operation():
            with self.get(path, params=params) as r:
                check_api(r)
                if r.status_code != 200:
                    raise RuntimeError(f'Unexpected HTTP {r.status_code} listing metadata')
                return r.json()
        return retry(path, operation)

    def list(self, run_id):
        out = []
        page = 1
        while True:
            data = self.json(f'/runs/{run_id}/artifacts', per_page=100, page=page)
            items = data['artifacts']
            out.extend(items)
            if len(items) < 100:
                break
            page += 1
        ids = {x['id'] for x in out}
        if len(ids) != len(out) or len(out) != data['total_count']:
            raise RuntimeError(f'Incomplete/duplicate artifact listing for run {run_id}: {len(ids)} unique, API reports {data["total_count"]}')
        print(f'Run {run_id}: listed all {len(out)} artifacts across {page} pages', flush=True)
        return out

    def download(self, artifact, destination):
        name, aid = artifact['name'], artifact['id']
        if artifact.get('expired'):
            raise RuntimeError(f'Artifact has expired: {name}')
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        archive = destination.with_name(destination.name + '.download.zip')
        staging = destination.with_name(destination.name + '.extracting')

        def operation():
            try:
                with self.get(f'/artifacts/{aid}/zip') as r:
                    check_api(r)
                    if r.status_code != 302 or not r.headers.get('Location', '').startswith('https://'):
                        raise RuntimeError(f'Expected an HTTPS artifact redirect for {name}')
                    url = r.headers['Location']
                # Fetch the signed URL immediately and without the API credentials.
                with self.blob.get(url, stream=True, timeout=(20, 120)) as r:
                    if r.status_code in (403, 404, 408, 429, 500, 502, 503, 504):
                        raise TransientError(f'Artifact storage HTTP {r.status_code}', rate_delay(r) if r.status_code == 429 else 0)
                    if r.status_code != 200:
                        raise RuntimeError(f'Artifact storage HTTP {r.status_code} for {name}')
                    digest = hashlib.sha256()
                    with archive.open('wb') as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            f.write(chunk)
                            digest.update(chunk)
                expected = artifact.get('digest')
                if expected and expected != 'sha256:' + digest.hexdigest():
                    raise TransientError(f'SHA-256 mismatch for {name}')
                staging.mkdir()
                with zipfile.ZipFile(archive) as z:
                    for entry in z.infolist():
                        p = PurePosixPath(entry.filename)
                        if (not entry.filename or p.is_absolute() or '..' in p.parts
                            or '\\' in entry.filename or ':' in entry.filename
                            or stat.S_ISLNK(entry.external_attr >> 16)):
                            raise RuntimeError(f'Unsafe archive member in {name}')
                    z.extractall(staging)  # CRC checked as each member is read.
                staging.rename(destination)
            finally:
                archive.unlink(missing_ok=True)
                if staging.exists():
                    shutil.rmtree(staging)
        retry(name, operation)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))



def positive(value):
    value = str(value)
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError(f"Expected a positive integer, got {value!r}")
    return value


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def output(**values):
    with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as f:
        for k, v in values.items():
            f.write(f'{k}={v}\n')


def plan_name(run_id):
    return f'plan-{positive(run_id)}'


def validate_plan(plan, run_id, repo, sha, cutoff):
    if (str(plan['run_id']) != str(run_id)
            or plan['repository'].lower() != repo.lower()
            or not re.fullmatch(r'[0-9a-f]{40}', sha)
            or plan['benchmark_sha'] != sha
            or int(positive(plan['run_attempt'])) > int(cutoff)):
        raise ValueError('Locked plan does not match the benchmark run/commit')
    jobs = {j['job_id']: j for j in plan['matrix']}
    if len(jobs) != len(plan['matrix']) or not jobs:
        raise ValueError('Empty or duplicate plan job IDs')
    if any(not re.fullmatch(r'[A-Za-z0-9._-]+', j) for j in jobs):
        raise ValueError('Unsafe job ID in plan')
    return jobs


def select_results(items, plan, cutoff):
    """One latest available whole shard per job, never duplicate or merge tasks."""
    run = positive(plan['run_id'])
    start = int(positive(plan['run_attempt']))
    prefix = f'result-{run}-'
    expected = {j['job_id'] for j in plan['matrix']}
    chosen, seen = {}, set()
    for artifact in items:
        name = artifact['name']
        if not name.startswith(prefix):
            continue
        attempt, sep, job = name[len(prefix):].partition('-')
        if not sep or job not in expected:
            raise ValueError(f'Unexpected result artifact {name}')
        attempt = int(positive(attempt))
        if attempt < start or attempt > int(cutoff):
            continue
        key = (job, attempt)
        if key in seen:
            raise ValueError(f'Duplicate result artifact {name}')
        seen.add(key)
        if job not in chosen or attempt > chosen[job][0]:
            chosen[job] = (attempt, artifact)
    return chosen, sorted(expected - chosen.keys())


def find_plan(items, run_id):
    matches = [a for a in items if a['name'] == plan_name(run_id)]
    if len(matches) > 1:
        raise RuntimeError('Duplicate immutable plan artifacts')
    return matches[0] if matches else None


def restore_plan(api, run_id, repo, sha, attempt, folder):
    items = api.list(run_id)
    artifact = find_plan(items, run_id)
    if artifact is None:
        if any(a['name'].startswith((f'result-{run_id}-', f'plan-{run_id}-')) for a in items):
            raise RuntimeError('Existing results or legacy plans without the immutable plan; refusing to relock sources')
        return None
    api.download(artifact, folder)
    plan = read_json(Path(folder) / 'plan.json')
    validate_plan(plan, run_id, repo, sha, attempt)
    return artifact


def fetch_plan(api, artifact_id, run_id, repo, sha, attempt, folder):
    artifact = api.json(f'/artifacts/{positive(artifact_id)}')
    if artifact['name'] != plan_name(run_id):
        raise ValueError('Wrong plan artifact name')
    api.download(artifact, folder)
    validate_plan(read_json(Path(folder) / 'plan.json'), run_id, repo, sha, attempt)


def collect(api, run_id, repo, cutoff, base):
    """Download a snapshot from a completed source run, or the current run."""
    run_id = positive(run_id)
    run = api.json(f'/runs/{run_id}')
    if run.get('path', '').split('@', 1)[0] != '.github/workflows/benchmark.yml':
        raise RuntimeError('Source run must be the PosteriorDB benchmark workflow')
    if run_id != os.environ.get('GITHUB_RUN_ID') and run.get('status') != 'completed':
        raise RuntimeError('Source benchmark is still running; aggregate after it finishes')
    latest = int(positive(run['run_attempt']))
    cutoff = latest if int(cutoff) == 0 else int(positive(cutoff))
    if cutoff > latest:
        raise ValueError('Requested attempt does not exist')
    sha = run['head_sha']
    items = api.list(run_id)
    artifact = find_plan(items, run_id)
    if artifact is None:
        raise RuntimeError('No immutable plan; use the legacy recovery workflow for runs created before this update')
    base = Path(base)
    base.mkdir(parents=True, exist_ok=False)
    api.download(artifact, base / 'work')
    plan_path = base / 'work' / 'plan.json'
    plan = read_json(plan_path)
    jobs = validate_plan(plan, run_id, repo, sha, cutoff)
    selected, missing = select_results(items, plan, cutoff)
    if plan.get("paired") and not selected:
        raise RuntimeError("No paired benchmark shards; native preflight may have failed")
    results = base / 'artifacts'
    results.mkdir()
    report = []
    for i, (job_id, (attempt, artifact)) in enumerate(sorted(selected.items()), 1):
        print(f'[{i}/{len(selected)}] {job_id} from execution attempt {attempt}', flush=True)
        folder = results / artifact['name']
        api.download(artifact, folder)
        job_path = folder / 'job.json'
        if not job_path.exists():
            raise RuntimeError(f'{artifact["name"]}: no job.json; invalid shard artifact')
        job = read_json(job_path)
        for key in ('job_id', 'runner', 'engine', 'shard'):
            if job.get(key) != jobs[job_id][key]:
                raise ValueError(f'{artifact["name"]}: wrong {key}')
        for key in ('run_id', 'run_attempt'):
            if str(job.get(key)) != str(plan[key]):
                raise ValueError(f'{artifact["name"]}: wrong locked plan {key}')
        job.update(artifact_run_attempt=attempt, artifact_id=artifact['id'], artifact_name=artifact['name'])
        write_json(job_path, job)
        report.append({'job_id': job_id, 'artifact_run_attempt': attempt, 'artifact_id': artifact['id'], 'artifact_name': artifact['name']})
    plan['artifact_collection'] = {
        'attempt_cutoff': cutoff,
        'aggregation_run_id': os.environ.get('GITHUB_RUN_ID'),
        'aggregation_run_attempt': os.environ.get('GITHUB_RUN_ATTEMPT'),
        'selected': report,
        'missing_jobs': missing,
    }
    write_json(plan_path, plan)
    print(f'Collected {len(report)}/{len(jobs)} planned shards; absent: {missing}', flush=True)
    return sha


def check_shard(plan_path, job_id, folder):
    """Flag infrastructure errors for GitHub's failed-job rerun; not model errors."""
    plan = read_json(plan_path)
    job = next(j for j in plan['matrix'] if j['job_id'] == job_id)
    folder = Path(folder)
    actual = read_json(folder / 'job.json')
    tasks = plan['shards'][job['shard']]
    expected = ({f"{t['task_id']}-{e}" for t in tasks for e in plan['engines']}
                if plan.get('paired') else {t['task_id'] for t in tasks})
    received = {p.parent.name for p in (folder / 'tasks').glob('*/result.json')}
    if (actual.get('setup_status') != 'pass' or not actual.get('finished_at')
            or actual.get('tasks_completed') != len(expected) or received != expected):
        raise RuntimeError(f'{job_id}: setup failed or shard incomplete; see preserved artifact')
    if plan.get("paired"):
        for path in (folder / "tasks").glob("*/result.json"):
            r = read_json(path)
            if r.get("status") in ("supervisor_error", "budget_exceeded") or r.get("runner_session_id") != actual.get("runner_session_id"):
                raise RuntimeError(f"{job_id}: runner infrastructure failure in {path.parent.name}")


def check_results(directory):
    """Missing tasks are reportable; invalid artifacts must not be published."""
    directory = Path(directory)
    meta = read_json(directory / 'metadata.json')
    if meta['artifact_errors']:
        raise RuntimeError(f'Invalid benchmark artifacts: {meta["artifact_errors"]}')
    collection = meta['artifact_collection']
    expected = {j['job_id'] for j in meta['jobs']}
    present = {j['job_id'] for j in meta['jobs'] if j['artifact_status'] == 'present'}
    selected = {j['job_id'] for j in collection['selected']}
    if present != selected or expected - present != set(collection['missing_jobs']):
        raise RuntimeError('Aggregation does not match the artifact selection')
    from collections import Counter
    counts = Counter(j['artifact_run_attempt'] for j in collection['selected'])
    report = '\n\n### Artifact collection\n\n'
    report += f'Execution attempts through **{collection["attempt_cutoff"]}**. '
    report += f'Shards received: **{len(present)}/{len(expected)}**.\n\n'
    report += '\n'.join(f'- Attempt {k}: {v} shards' for k, v in sorted(counts.items())) + '\n'
    if collection['missing_jobs']:
        report += '\nMissing shards (reported as missing, not discarded):\n'
        report += '\n'.join(f'- `{j}`' for j in collection['missing_jobs']) + '\n'
    with (directory / 'summary.md').open('a', encoding='utf-8') as f:
        f.write(report)
    write_json(directory / 'artifact-selection.json', collection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    restore = sub.add_parser('restore-plan')
    restore.add_argument('--folder', default='work')
    emit = sub.add_parser('plan-output')
    emit.add_argument('--plan', default='work/plan.json')
    fetch = sub.add_parser('fetch-plan')
    fetch.add_argument('--artifact-id', required=True)
    fetch.add_argument('--folder', default='work')
    gather = sub.add_parser('collect')
    gather.add_argument('--run-id', required=True)
    gather.add_argument('--attempt', type=int, default=0)
    gather.add_argument('--directory', required=True)
    shard = sub.add_parser('check-shard')
    shard.add_argument('--plan', default='work/plan.json')
    shard.add_argument('--job', required=True)
    shard.add_argument('--folder', default='results/shard')
    check = sub.add_parser('check-results')
    check.add_argument('--directory', required=True)
    args = parser.parse_args()
    if args.command == 'check-shard':
        check_shard(args.plan, args.job, args.folder)
        return
    if args.command == 'check-results':
        check_results(args.directory)
        return
    repo = os.environ['GITHUB_REPOSITORY']
    if args.command == 'plan-output':
        plan = read_json(args.plan)
        validate_plan(plan, os.environ['GITHUB_RUN_ID'], repo, os.environ['GITHUB_SHA'], os.environ['GITHUB_RUN_ATTEMPT'])
        output(matrix=json.dumps({'include': plan['matrix']}, separators=(',', ':')), preflight_matrix=json.dumps({'include': plan.get('preflight_matrix', [])}, separators=(',', ':')), artifact_id=positive(os.environ['PLAN_ARTIFACT_ID']))
        return
    api = Artifacts(repo, os.environ['GH_TOKEN'])
    if args.command == 'collect':
        sha = collect(api, args.run_id, repo, args.attempt, args.directory)
        output(sha=sha)
        return
    run_id, sha, attempt = (os.environ[k] for k in ('GITHUB_RUN_ID', 'GITHUB_SHA', 'GITHUB_RUN_ATTEMPT'))
    if args.command == 'restore-plan':
        artifact = restore_plan(api, run_id, repo, sha, attempt, args.folder)
        output(found='true' if artifact else 'false', artifact_id=artifact['id'] if artifact else '')
    elif args.command == 'fetch-plan':
        fetch_plan(api, args.artifact_id, run_id, repo, sha, attempt, args.folder)


if __name__ == '__main__':
    main()
