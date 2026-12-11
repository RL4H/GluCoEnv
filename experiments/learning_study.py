"""Admit and execute source-bound learning designs with an atomic local budget.

This program never rents/stops a provider instance. Its cost meter uses the
supplied USD quote and declared expenses; actual provider billing is external.
An open session remains metered across study restarts and idle periods.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import fcntl
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

from experiments.learning_plan import ALGORITHMS, canonical, digest, seal, source_identity, verify

ROOT = Path(__file__).resolve().parents[1]
ALLOCATIONS = {'engineering_pilot': '5', 'core_trial_compute': '70', 'second_gpu_confirmation': '5', 'reserve': '20'}
CPU_CHECKS = ('bounded_policy', 'optimizer_updates', 'evaluation', 'checkpoint_resume')
QUANTUM = Decimal('0.00000001')


def decimal(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError) as error:
        raise ValueError('Invalid decimal quantity') from error
    if not number.is_finite() or number < 0:
        raise ValueError('Costs and elapsed quantities must be finite and nonnegative')
    return number


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + value)))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def save_state(path, state):
    payload = deepcopy(state)
    studies = payload.pop('_project_studies', None)
    if state.get('project_ledger'):
        study = {key: value for key, value in payload.items() if key not in ('sessions', 'expenses', 'audit', 'balance', 'integrity')}
        studies[state['study_id']] = study
        project = dict(schema_version=1, project_id=state['project_id'], studies=studies,
                       sessions=state['sessions'], expenses=state['expenses'], audit=state['audit'])
        project['integrity'] = digest(project)
        atomic_json(state['project_ledger'], project)  # authoritative transaction first
        state['_project_studies'] = studies
    payload.pop('integrity', None)
    payload['integrity'] = digest(payload)
    atomic_json(path, payload)


def load_state(path):
    state = read_json(path)
    integrity = state.pop('integrity', None)
    if integrity != digest(state):
        raise ValueError('Study ledger checksum mismatch; preserve evidence and investigate')
    return state


def host_identity():
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        boot = None
    return dict(hostname=socket.gethostname(), boot_id=boot, uid=os.getuid())


def attach_project(state, path):
    path = Path(path).resolve()
    if path.is_file():
        project = load_state(path)
        original = project['studies'].get(state['study_id'])
        if original is not None and original['plan_sha256'] != state['plan_sha256']:
            raise ValueError('Global project ledger disagrees with the frozen study identity')
        if original:
            state.update(original)
        state.update(sessions=project['sessions'], expenses=project['expenses'], audit=project['audit'],
                     project_id=project['project_id'], _project_studies=project['studies'])
    else:
        state.update(project_id=uuid.uuid4().hex, _project_studies={})
    state['project_ledger'] = str(path)
    return state


@contextmanager
def exclusive_study(output):
    """A kernel lock is released on process death, without stale-lock deletion."""
    with (Path(output) / '.study.lock').open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another executor holds this study; no concurrent budget admission') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def checked_artifacts(proof, proof_path):
    artifacts = proof.get('artifacts')
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError('Validation proof must retain at least one hashed evidence artifact')
    for item in artifacts:
        path = Path(item['path'])
        path = path if path.is_absolute() else Path(proof_path).parent / path
        if not path.is_file() or file_hash(path) != item['sha256']:
            raise ValueError('Validation artifact is missing or changed: ' + str(path))


def passed_check(checks, name):
    item = checks.get(name)
    return item == 'passed' or isinstance(item, dict) and item.get('status') == 'passed'


def validate_cpu_proof(path, algorithms, identity=None):
    proof = read_json(path)
    identity = identity or source_identity(ROOT)
    if proof.get('schema_version') != 1 or proof.get('proof_type') != 'learning-cpu-validation' or proof.get('status') != 'passed':
        raise ValueError('A typed, passed CPU learning validation proof is required')
    if proof.get('source_sha256') != identity['learning_pipeline_sha256']:
        raise ValueError('CPU proof does not match the current learning pipeline source')
    if not set(algorithms).issubset(set(proof.get('algorithms', []))):
        raise ValueError('CPU proof does not cover every selected algorithm')
    if any(not passed_check(proof.get('checks', {}), key) for key in CPU_CHECKS):
        raise ValueError('CPU proof lacks bounded-policy, optimizer, evaluation or resume checks')
    checked_artifacts(proof, path)
    return proof


def apply_cpu_proof(plan, path):
    """Amend an unsealed design only after validating actual source-bound proof."""
    validate_cpu_proof(path, plan['algorithms'])
    amended = deepcopy(plan)
    amended['source_identity'] = source_identity(ROOT)
    amended['readiness'] = 'cpu-validated-gpu-unrun'
    amended['cpu_validation'] = dict(proof_sha256=file_hash(path), source_sha256=amended['source_identity']['learning_pipeline_sha256'])
    resolved = {'bounded_action_likelihood', 'learning_runner', 'evaluation_trace_recorder', 'checkpoint_reload'}
    for key in resolved:
        amended['readiness_gates'][key] = 'CPU validated by source-bound evidence; GPU execution remains separate'
    for job in amended['jobs']:
        job['execution']['blocked_by'] = [key for key in job['execution']['blocked_by']
                                            if key not in resolved and not key.startswith('algorithm_implementation:')]
        if job.get('ppo'):
            job['ppo']['normalized_action_distribution'] = 'tanh-transformed Normal with exact log-Jacobian; CPU source-bound proof attached, GPU qualification separate'
        if job.get('off_policy'):
            job['off_policy']['implementation_status'] = 'CPU source-bound proof attached; GPU qualification separate'
    # A design remains a design. Runtime admission is recorded independently.
    return amended


def validate_gpu_proof(path, plan, identity=None, actual_cuda=None):
    proof = read_json(path)
    identity = identity or source_identity(ROOT)
    if proof.get('schema_version') != 1 or proof.get('proof_type') != 'learning-gpu-qualification' or proof.get('status') != 'passed':
        raise ValueError('CUDA research requires a typed passed GPU qualification, never a CPU result')
    patient_hash = file_hash(ROOT / 'glucoenv/env/patient.py')
    if proof.get('source_sha256') != identity['learning_pipeline_sha256'] or proof.get('patient_source_sha256') != patient_hash:
        raise ValueError('GPU qualification source differs from the admitted learning/physics code')
    if proof.get('simulation') != plan['simulation']:
        raise ValueError('GPU qualification does not match the frozen solver/precision/device/compile configuration')
    if not set(plan['algorithms']).issubset(proof.get('algorithms', [])):
        raise ValueError('GPU qualification lacks selected algorithm device execution')
    required = ['cuda_tests', 'training_device_smoke'] + (['compiled_execution'] if plan['simulation'].get('compile') else [])
    if any(not passed_check(proof.get('checks', {}), name) for name in required):
        raise ValueError('GPU qualification is missing actual CUDA/device checks')
    checked_artifacts(proof, path)
    reference_path = Path(proof['reference_result'])
    if not reference_path.is_absolute():
        reference_path = Path(path).parent / reference_path
    if file_hash(reference_path) != proof.get('reference_result_sha256'):
        raise ValueError('GPU reference result changed')
    result = read_json(reference_path)
    config, metadata = result.get('config', {}), result.get('metadata', {})
    if result.get('status') != 'passed' or not str(config.get('device', '')).startswith('cuda'):
        raise ValueError('A passed CUDA reference result is required')
    for name in ('solver', 'substeps', 'dtype', 'compile'):
        if config.get(name, False if name == 'compile' else None) != plan['simulation'][name]:
            raise ValueError('GPU reference physics configuration mismatch: ' + name)
    subjects = {f'{age}#{number:03d}' for age in ('adolescent', 'adult', 'child') for number in range(1, 11)}
    if config.get('minutes', 0) < 1440 or set(result.get('subjects', [])) != subjects:
        raise ValueError('GPU reference must cover all 30 subjects for a full day')
    if {row.get('protocol') for row in result.get('results', []) if row.get('passed')} != {'basal', 'meal', 'challenge'}:
        raise ValueError('GPU reference must pass every prescribed protocol')
    if config.get('reference_rtol', 1) > 1e-10 or config.get('reference_atol', 1) > 1e-12:
        raise ValueError('GPU qualification must use the converged native reference')
    for row in result['results']:
        metrics = row.get('metrics', {})
        bg, state = metrics.get('bg_max_abs_mg_dl'), metrics.get('state_normalized_max')
        if (metrics.get('finite') is not True or not isinstance(bg, (float, int)) or not math.isfinite(bg)
                or not isinstance(state, (float, int)) or not math.isfinite(state) or bg > .5 or state > .002):
            raise ValueError('GPU qualification cannot relax the fixed numerical acceptance gates')
    if metadata.get('patient_source_sha256') != patient_hash or not metadata.get('cuda_device'):
        raise ValueError('GPU reference lacks matching physics source or observed CUDA hardware')
    if actual_cuda is not None:
        if any(proof.get('cuda', {}).get(key) != value for key, value in actual_cuda.items()):
            raise ValueError('Qualification was collected on different CUDA hardware/runtime')
        if metadata.get('cuda_device') != actual_cuda['name'] or metadata.get('torch') != actual_cuda['torch_version']:
            raise ValueError('Reference result belongs to different observed GPU/PyTorch runtime')
    return proof


def check_source(plan, identity=None):
    identity = identity or source_identity(ROOT)
    if (plan.get('source_identity') or {}).get('learning_pipeline_sha256') != identity['learning_pipeline_sha256']:
        raise ValueError('Generate a new sealed design after source changes; never mix pipeline versions')
    return identity


def cuda_identity(python, device):
    code = ("import json,torch; d=torch.device(" + repr(device) + "); "
            "assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "p=torch.cuda.get_device_properties(d); "
            "x=torch.ones(1,device=d); torch.cuda.synchronize(d); "
            "print(json.dumps(dict(name=p.name,total_memory_bytes=p.total_memory,"
            "capability=list(torch.cuda.get_device_capability(d)),cuda_runtime=torch.version.cuda,"
            "torch_version=torch.__version__,python_version=__import__('platform').python_version())))")
    result = subprocess.run([str(python), '-c', code], capture_output=True, text=True, check=True, timeout=30)
    return json.loads(result.stdout)


def check_debug_limits(plan):
    if plan.get('research') is not False or plan.get('profile') != 'cpu-debug' or len(plan['jobs']) > 2:
        raise ValueError('CPU execution is restricted to explicit tiny, nonresearch cpu-debug designs')
    if plan['simulation']['device'] != 'cpu':
        raise ValueError('cpu-debug must use CPU')
    for job in plan['jobs']:
        if job['n_envs'] > 18 or job['budget']['hard_wall_cap_seconds'] > 60 or job['budget']['target'] > 4096:
            raise ValueError('CPU debug limits exceeded')
    if plan['evaluation']['validation_burnin_days'] or plan['evaluation']['final_test_burnin_days']:
        raise ValueError('CPU debug must not silently run multi-day evaluation')
    if max(plan['evaluation']['validation_scored_days_per_replica'], plan['evaluation']['final_test_scored_days_per_replica']) * 288 > 4:
        raise ValueError('CPU debug evaluation exceeds four control steps')


def study_config(plan, job):
    return dict(schema_version=1, study_plan_sha256=plan['integrity']['canonical_payload_sha256'],
                research=plan.get('research', True), job=job, population=plan['population'], evaluation=plan['evaluation'],
                simulation=plan['simulation'], task=plan['task'], logging=plan['logging'], analysis=plan['analysis'], source_identity=plan['source_identity'])


def training_command(plan, job, config_path, output, python=sys.executable, attempt_seconds=None, resume=False):
    simulation = plan['simulation']
    command = [str(python), '-m', 'glucoenv.learning.train', '--study-config', str(config_path),
               '--algorithm', job['algorithm'], '--patients', ','.join(plan['population']['training_patients']),
               '--n-envs', str(job['n_envs']), '--seed', str(job['seed']), '--device', simulation['device'],
               '--solver', simulation['solver'], '--substeps', str(simulation['substeps']), '--dtype', simulation['dtype'],
               '--eval-patients', ','.join(plan['population']['validation_patients']),
               '--eval-seeds', ','.join(str(seed) for seed in plan['evaluation']['validation_protocol_seeds']),
               '--hard-wall-cap-seconds', str(job['budget']['hard_wall_cap_seconds']), '--output', str(output)]
    if job['horizon_steps'] is not None:
        command += ['--horizon', str(job['horizon_steps'])]
    if simulation.get('compile'):
        command.append('--compile')
    command += ['--total-transitions' if job['budget']['kind'] == 'interactions' else '--wall-seconds', str(job['budget']['target'])]
    if attempt_seconds is not None:
        command += ['--attempt-wall-cap-seconds', str(attempt_seconds)]
    if resume:
        if isinstance(resume, bool):
            raise ValueError('Resume requires an immutable checkpoint path, never a boolean alias')
        command += ['--resume', str(resume)]
    return command


def meter(state, now):
    for session in state['sessions']:
        end = session.get('stopped_at') if session.get('stopped_at') is not None else now
        if end < session['started_at'] or session.get('stopped_at') is None and end < session.get('last_metered_at', session['started_at']):
            raise ValueError('Billing clock moved backwards; no new budget admission')
        session['last_metered_at'] = end
        session['elapsed_seconds'] = end - session['started_at']
        quanta = (decimal(session['elapsed_seconds']) / decimal(session['billing_quantum_seconds'])).to_integral_value(rounding=ROUND_CEILING)
        cost = quanta * decimal(session['billing_quantum_seconds']) / Decimal(3600) * decimal(session['hourly_rate_usd'])
        session['committed_estimated_usd'] = str(cost.quantize(QUANTUM, rounding=ROUND_CEILING))
    return balance(state)


def balance(state):
    rows = {key: dict(cap_usd=amount, committed_usd=Decimal(0), reserved_usd=Decimal(0)) for key, amount in ALLOCATIONS.items()}
    for event in state['expenses']:
        field = 'committed_usd' if event['status'] == 'committed' else 'reserved_usd'
        if event['status'] != 'cancelled':
            rows[event['allocation']][field] += decimal(event['amount_usd'])
    for session in state['sessions']:
        rows[session['allocation']]['committed_usd'] += decimal(session['committed_estimated_usd'])
    records = list(state['jobs'].values())
    for key, study in state.get('_project_studies', {}).items():
        if key != state['study_id']:
            records.extend(study['jobs'].values())
    for record in records:
        if record.get('reservation_usd'):
            rows['core_trial_compute']['reserved_usd'] += decimal(record['reservation_usd'])
    total_committed = total_reserved = Decimal(0)
    for row in rows.values():
        total_committed += row['committed_usd']
        total_reserved += row['reserved_usd']
        row['available_usd'] = str(decimal(row['cap_usd']) - row['committed_usd'] - row['reserved_usd'])
        row['committed_usd'], row['reserved_usd'] = str(row['committed_usd']), str(row['reserved_usd'])
    result = dict(total_budget_usd='100', committed_usd=str(total_committed), reserved_usd=str(total_reserved),
                  available_usd=str(Decimal(100) - total_committed - total_reserved), allocations=rows,
                  billing_open=any(session.get('stopped_at') is None for session in state['sessions']),
                  accounting_scope='Supplied quote/calendar meter plus declared expenses; not a remotely verified provider invoice')
    state['balance'] = result
    return result


def merge_expenses(state, events):
    if not isinstance(events, list):
        raise ValueError('Expenses must be a list of unique identified USD commitments/reservations')
    previous = {event['id']: event for event in state['expenses']}
    seen = set()
    for item in events:
        event = deepcopy(item)
        if not isinstance(event.get('id'), str) or not event['id'] or event['id'] in seen:
            raise ValueError('Expense IDs must be nonempty and unique')
        seen.add(event['id'])
        if event.get('allocation') not in ALLOCATIONS or event.get('status') not in ('committed', 'reserved', 'cancelled'):
            raise ValueError('Unknown expense allocation/status')
        event['amount_usd'] = str(decimal(event['amount_usd']))
        old = previous.get(event['id'])
        if old and old == event:
            continue
        if old and old['status'] != 'reserved':
            raise ValueError('Committed expenses cannot be edited/removed; add an identified additional charge')
        if event['status'] == 'cancelled' and decimal(event['amount_usd']) != 0:
            raise ValueError('A cancelled reservation must have amount zero')
        previous[event['id']] = event
        state['audit'].append(dict(event='expense_update', before=old, after=event))
    state['expenses'] = list(previous.values())
    return balance(state)


def new_state(plan, now):
    return dict(schema_version=1, study_id=uuid.uuid4().hex, plan=plan,
                plan_sha256=plan['integrity']['canonical_payload_sha256'], source_sha256=plan['source_identity']['learning_pipeline_sha256'],
                created_at=now, sessions=[], expenses=[], audit=[],
                jobs={job['id']: dict(status='pending', attempts=[], reservation_usd='0') for job in plan['jobs']})


def open_session(state, now, hourly_rate, quote_id, started_at=None, billing_quantum=1):
    if any(session.get('stopped_at') is None for session in state['sessions']):
        raise ValueError('Close the previous allocated billing session before opening another')
    rate = decimal(hourly_rate)
    if rate > Decimal('.5') or billing_quantum < 1 or not quote_id:
        raise ValueError('Supply a quote ID, <=US$0.50/hour and positive billing quantum')
    start = now if started_at is None else started_at
    if not math.isfinite(start) or start > now:
        raise ValueError('Billing start must be an actual past/current allocation timestamp')
    session = dict(id=uuid.uuid4().hex, allocation='core_trial_compute', hourly_rate_usd=str(rate), quote_id=quote_id,
                   host=host_identity(),
                   started_at=start, stopped_at=None, billing_quantum_seconds=billing_quantum,
                   committed_estimated_usd='0', elapsed_seconds=0)
    state['sessions'].append(session)
    meter(state, now)
    return session


def reservation_cost(session, now, seconds):
    rate = decimal(session['hourly_rate_usd'])
    quantum = decimal(session['billing_quantum_seconds'])
    before = (decimal(now - session['started_at']) / quantum).to_integral_value(rounding=ROUND_CEILING)
    after = (decimal(now + seconds - session['started_at']) / quantum).to_integral_value(rounding=ROUND_CEILING)
    return ((after - before) * quantum * rate / Decimal(3600)).quantize(QUANTUM, rounding=ROUND_CEILING)


def reserve_job(state, job_id, now, seconds):
    current = meter(state, now)
    session = next((row for row in reversed(state['sessions']) if row.get('stopped_at') is None), None)
    if session is None:
        raise ValueError('A metered allocation session is required')
    amount = reservation_cost(session, now, seconds)
    if amount > Decimal(current['available_usd']) or amount > Decimal(current['allocations']['core_trial_compute']['available_usd']):
        return False
    # Any already exceeded allocation stops admission, including external costs.
    if any(Decimal(row['available_usd']) < 0 for row in current['allocations'].values()):
        return False
    state['jobs'][job_id]['reservation_usd'] = str(amount)
    balance(state)
    return True


def process_start(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
        return text[text.rfind(')') + 2:].split()[19]
    except (OSError, IndexError):
        return None


def resumable_checkpoint(output):
    """Only accept a hashed immutable checkpoint inside this trial directory."""
    output = Path(output).resolve()
    pointer = output / 'checkpoint.json'
    if not pointer.is_file():
        return None
    item = read_json(pointer)
    checkpoint = Path(item['path'])
    checkpoint = (checkpoint if checkpoint.is_absolute() else output / checkpoint).resolve()
    if not checkpoint.is_relative_to(output) or not checkpoint.is_file() or not item.get('sha256'):
        raise ValueError('Invalid immutable checkpoint pointer')
    if file_hash(checkpoint) != item['sha256']:
        raise ValueError('Checkpoint pointer digest mismatch')
    return checkpoint


def terminate_group(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(.01)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def group_exists(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


def run_process(command, log, timeout, on_start):
    with Path(log).open('a') as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            on_start(process.pid, process_start(process.pid))
            return process.wait(timeout=timeout)
        except BaseException:
            terminate_group(process.pid)
            process.wait()
            raise


def validate_result(path, config_hash, job, source_hash):
    result = read_json(path)
    if not isinstance(result, dict) or result.get('study_config_sha256') != config_hash:
        raise ValueError('Learner result does not match the canonical study contract')
    if result.get('source_identity', {}).get('learning_pipeline_sha256') != source_hash:
        raise ValueError('Learner result source does not match the admitted pipeline')
    status = result.get('status')
    if status not in ('completed', 'incomplete', 'failed'):
        raise ValueError('Unknown learner outcome')
    if status == 'completed':
        if not result.get('completion', {}).get('target_reached') or result.get('updates', 0) < 1:
            raise ValueError('A completed trial must reach its target and perform an update')
        if job['budget']['kind'] == 'interactions' and result.get('interactions') != job['budget']['target']:
            raise ValueError('An interaction trial must complete the exact frozen sample target')
        if (result.get('actor_updates', 0) < 1 or result.get('critic_updates', 0) < 1
                or any(result.get(key) is not True for key in ('weights_finite', 'actor_weights_changed', 'critic_weights_changed'))):
            raise ValueError('Completion requires finite, changed actor and critic weights and real updates')
        elapsed = result.get('elapsed_seconds_total')
        if not isinstance(elapsed, (float, int)) or not math.isfinite(elapsed) or elapsed < 0 or elapsed > job['budget']['hard_wall_cap_seconds']:
            raise ValueError('Completed result exceeded the original inclusive wall cap')
        if job['budget']['kind'] == 'wall_seconds':
            if (result['completion'].get('wall_protocol') != 'inclusive-cap-reserved-finalization-v1'
                    or result['completion'].get('reason') != 'wall_training_boundary_reserved_for_final_evaluation'
                    or elapsed > job['budget']['target']):
                raise ValueError('Wall trial must respect the inclusive cap/finalization protocol without idle padding')
        evaluation = Path(result.get('final_evaluation', ''))
        evaluation = evaluation if evaluation.is_absolute() else Path(path).parent / evaluation
        if not evaluation.resolve().is_relative_to(Path(path).parent.resolve()) or not evaluation.is_file():
            raise ValueError('Completed result lacks its own retained final evaluation')
        metrics = read_json(evaluation)
        if metrics.get('status') != 'complete' or metrics.get('coverage', {}).get('status') != 'complete':
            raise ValueError('Final evaluation bank did not complete')
    return result


def require_heldout_reservation(state, plan):
    if plan.get('profile') == 'report-core' and not any(
            event.get('allocation') == 'reserve' and event.get('purpose') == 'heldout_evaluation_export'
            and event.get('status') == 'reserved' and decimal(event['amount_usd']) > 0 for event in state['expenses']):
        raise ValueError('Before core admission, reserve the pilot-forecast whole held-out evaluation/export cost inside the US$20 reserve')


def parse_timestamp(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('Billing timestamps require a timezone')
    return stamp.timestamp()


def termination_guard(function):
    """SIGTERM must traverse the same child cleanup/ledger-finally path as Ctrl-C."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        previous = signal.getsignal(signal.SIGTERM)
        def interrupted(signum, frame):
            raise KeyboardInterrupt('Study received SIGTERM')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            return function(*args, **kwargs)
        finally:
            signal.signal(signal.SIGTERM, previous)
    return wrapped


def produce_cpu_proof(output, python=sys.executable):
    """Execute real CPU component tests and all-family continuation before sealing evidence."""
    import xml.etree.ElementTree as ET
    output = Path(output).resolve()
    output.mkdir(parents=True)  # new evidence only
    before = source_identity(ROOT)
    tests = ['test_learning_distribution.py', 'test_learning_policy.py', 'test_learning_train.py', 'test_learning_ppo.py', 'test_learning_offpolicy.py',
             'test_learning_checkpoint.py', 'test_learning_evaluation.py', 'test_learning_study.py', 'test_learning_plan.py']
    junit = output / 'component-tests.xml'
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (output / 'component-tests.log').open('w') as stream:
        subprocess.run([str(python), '-m', 'pytest', *['tests/' + name for name in tests],
                        '-k', 'not test_cuda_replay_and_agent_update_remain_on_device', '-q', '--junitxml=' + str(junit)],
                       cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180)
    suites = ET.parse(junit).getroot().findall('.//testsuite')
    if not suites or sum(int(s.get('tests', 0)) for s in suites) < 1 or any(int(s.get(key, 0)) for s in suites for key in ('failures', 'errors', 'skipped')):
        raise ValueError('CPU component tests did not all execute and pass')
    artifacts = [junit, output / 'component-tests.log']

    def checkpoint_payload(attempt):
        checkpoint = resumable_checkpoint(attempt)
        if checkpoint is None:
            raise ValueError('Validation attempt lacks a hashed immutable checkpoint')
        import torch
        return torch.load(checkpoint, map_location='cpu', weights_only=True)

    def equal(left, right):
        import torch
        if isinstance(left, torch.Tensor):
            return isinstance(right, torch.Tensor) and torch.equal(left, right)
        if isinstance(left, dict):
            return isinstance(right, dict) and left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)):
            return type(left) is type(right) and len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        return left == right

    results = []
    for algorithm in ALGORITHMS:
        base = [str(python), '-m', 'glucoenv.learning.train', '--algorithm', algorithm, '--patients', 'adolescent#001',
                '--n-envs', '2', '--horizon', '8', '--total-transitions', '64', '--hard-wall-cap-seconds', '120',
                '--hidden', '8', '--epochs', '1', '--minibatch-size', '8', '--replay-capacity', '128',
                '--learning-starts', '3', '--replay-batch-size', '4', '--utd-numerator', '1', '--utd-denominator', '2',
                '--eval-patients', 'adolescent#007', '--eval-seeds', '10000', '--eval-burnin-minutes', '0',
                '--eval-score-minutes', '5', '--eval-interval-transitions', '64', '--device', 'cpu',
                '--solver', 'rk4', '--substeps', '32', '--threads', '1']
        for mode in ('full', 'paused', 'resumed'):
            attempt = output / (algorithm + '-' + mode)
            command = base + ['--output', str(attempt)]
            if mode == 'paused':
                command += ['--stop-after-transitions', '18']
            elif mode == 'resumed':
                command += ['--resume', str(output / (algorithm + '-paused') / 'checkpoint.json')]
            log = output / (algorithm + '-' + mode + '.log')
            # The subprocess is a fresh CPU training attempt; timeout kills descendants.
            code = run_process(command, log, 126, lambda pid, stamp: None)
            result_path = attempt / 'result.json'
            result = read_json(result_path)
            expected = 'incomplete' if mode == 'paused' else 'completed'
            if code != (2 if mode == 'paused' else 0) or result.get('status') != expected:
                raise ValueError('Real CPU learner validation failed: ' + algorithm + '/' + mode)
            if result.get('source_identity', {}).get('learning_pipeline_sha256') != before['learning_pipeline_sha256']:
                raise ValueError('Source changed while CPU learner evidence was collected')
            if mode != 'paused' and (result.get('interactions') != 64 or min(result.get('actor_updates', 0), result.get('critic_updates', 0)) < 1):
                raise ValueError('CPU proof requires actual actor/critic learning, not warmup')
            artifacts += [result_path, attempt / 'checkpoint.json', log]
        full = checkpoint_payload(output / (algorithm + '-full'))
        resumed = checkpoint_payload(output / (algorithm + '-resumed'))
        for component in ('agent', 'environment', 'replay', 'rng'):
            if not equal(full[component], resumed[component]):
                raise ValueError('CPU continuation is not bitwise identical: ' + algorithm + '/' + component)
        results.append(dict(algorithm=algorithm, full_and_resumed='completed', interactions=64,
                            continuation_components=['agent', 'environment', 'replay', 'rng'], bitwise_equal=True))
    if source_identity(ROOT)['learning_pipeline_sha256'] != before['learning_pipeline_sha256']:
        raise ValueError('Source changed while validation ran; artifacts retained without a passed proof')
    summary = output / 'continuation-comparison.json'
    atomic_json(summary, dict(status='passed', results=results, scope='CPU software validation; no learning-quality or GPU claim'))
    # Retain the actual state and evaluation evidence, not only pointers to it.
    # Relative entries keep validation usable after a verified archive transfer.
    artifacts = sorted(path for path in output.rglob('*') if path.is_file() and not path.is_symlink())
    proof = dict(schema_version=1, proof_type='learning-cpu-validation', status='passed',
                 excluded_cuda_checks=['test_cuda_replay_and_agent_update_remain_on_device (both off-policy algorithms)'],
                 source_sha256=before['learning_pipeline_sha256'], source_identity=before,
                 algorithms=list(ALGORITHMS), checks={key: dict(status='passed') for key in CPU_CHECKS},
                 artifacts=[dict(path=str(path.relative_to(output)), sha256=file_hash(path)) for path in artifacts],
                 scope='Actual bounded CPU tests and train/eval/pause/resume; GPU and five-seed learning outcomes remain unrun')
    atomic_json(output / 'cpu-proof.json', proof)
    validate_cpu_proof(output / 'cpu-proof.json', ALGORITHMS, before)
    print(json.dumps(dict(status='passed', proof=str(output / 'cpu-proof.json'), source_sha256=before['learning_pipeline_sha256'])))
    return 0


@termination_guard
def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--plan', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--cpu-proof', type=Path)
    cli.add_argument('--gpu-proof', type=Path)
    cli.add_argument('--python', default=sys.executable)
    cli.add_argument('--dry-run', action='store_true')
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--hourly-rate', type=str)
    cli.add_argument('--quote-id')
    cli.add_argument('--billing-started-at')
    cli.add_argument('--billing-stopped-at')
    cli.add_argument('--billing-quantum-seconds', type=int, default=1)
    cli.add_argument('--new-session', action='store_true')
    cli.add_argument('--settle-only', action='store_true')
    cli.add_argument('--expenses', type=Path, help='Identified USD expense/reservation events; never credentials')
    cli.add_argument('--project-ledger', type=Path, help='One shared authoritative budget file across all funded study output directories')
    cli.add_argument('--reconcile-interrupted', action='store_true', help='Settle-only: preserve interrupted trials as incomplete and release their reservations after process cleanup')
    cli.add_argument('--max-jobs', type=int, help='Pause after this many attempts; remaining seeds stay explicitly pending')
    cli.add_argument('--produce-cpu-proof', action='store_true', help='Run real bounded CPU component/train/eval/resume validation into a new evidence directory')
    args = cli.parse_args(argv)
    args.output = args.output.resolve()
    if args.produce_cpu_proof:
        return produce_cpu_proof(args.output, args.python)
    plan_path = args.plan or args.output / 'plan.json'
    plan = read_json(plan_path)
    verify(plan)
    identity = source_identity(ROOT) if args.settle_only else check_source(plan)
    if args.max_jobs is not None and args.max_jobs < 1:
        cli.error('max-jobs must be positive')
    if args.dry_run:
        payload = dict(status='dry_run', research=plan.get('research', True), actual_execution=False,
                       cpu_proof_supplied=bool(args.cpu_proof), gpu_proof_supplied=bool(args.gpu_proof),
                       commands=[training_command(plan, job, args.output / 'configs' / (job['id'] + '.json'), args.output / 'jobs' / job['id'], args.python) for job in plan['jobs']])
        print(json.dumps(payload, indent=2))
        return 0
    if not args.settle_only and not args.cpu_proof:
        cli.error('Actual execution requires a source-bound --cpu-proof')
    if not args.settle_only:
        validate_cpu_proof(args.cpu_proof, plan['algorithms'], identity)
        if any(job['n_envs'] % (len(plan['population']['training_patients']) * len(plan['population']['training_scenarios'])) for job in plan['jobs']):
            raise ValueError('This design does not balance all patient/scenario replicas; amend it before admission')
    if not args.settle_only and plan.get('research', True):
        if not str(plan['simulation']['device']).startswith('cuda') or not args.gpu_proof:
            cli.error('Research designs require actual CUDA qualification; CPU is debug-only')
        validate_gpu_proof(args.gpu_proof, plan, identity, cuda_identity(args.python, plan['simulation']['device']))
    elif not args.settle_only:
        check_debug_limits(plan)
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / 'study_state.json'
    if plan.get('research', True) and not args.project_ledger:
        raise ValueError('Funded studies require a shared --project-ledger; a new output cannot reset the US$100 budget')
    with ExitStack() as stack:
        if args.project_ledger:
            args.project_ledger = args.project_ledger.resolve()
            args.project_ledger.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(exclusive_study(args.project_ledger.parent))
        if not args.project_ledger or args.project_ledger.parent != args.output:
            stack.enter_context(exclusive_study(args.output))
        now = time.time()
        if state_path.exists():
            if not args.resume and not args.settle_only:
                raise ValueError('Existing studies require --resume; prior evidence is never overwritten')
            state = load_state(state_path)
            if state['plan_sha256'] != plan['integrity']['canonical_payload_sha256']:
                raise ValueError('Resume cannot replace the frozen study design')
        else:
            if args.resume or args.settle_only:
                raise ValueError('There is no persisted study to resume/settle')
            unrelated = [p for p in args.output.iterdir() if p.name != '.study.lock' and not (p.name == 'plan.json' and read_json(p) == plan)]
            if unrelated:
                raise ValueError('A new study needs an empty output directory; preserve existing user files')
            state = new_state(plan, now)
            atomic_json(args.output / 'plan.json', plan)
        if state.get('project_ledger') and not args.project_ledger:
            raise ValueError('Resume must retain the same authoritative project ledger')
        if args.project_ledger:
            if state.get('project_ledger') and state['project_ledger'] != str(args.project_ledger):
                raise ValueError('Cannot move this study to a new empty budget ledger')
            attach_project(state, args.project_ledger)
        if args.expenses:
            merge_expenses(state, read_json(args.expenses))
        if args.billing_stopped_at:
            session = next((row for row in reversed(state['sessions']) if row.get('stopped_at') is None), None)
            if session is None:
                raise ValueError('No open billing session to close')
            stopped = parse_timestamp(args.billing_stopped_at)
            if stopped > now or stopped < session['started_at']:
                raise ValueError('Supply the actual provider stop timestamp, never a future assumed stop')
            session['stopped_at'] = stopped
            state['audit'].append(dict(event='declared_provider_stop', session_id=session['id'], stopped_at=stopped))
        meter(state, now)
        save_state(state_path, state)
        if args.settle_only:
            if args.reconcile_interrupted:
                for record in state['jobs'].values():
                    if record['status'] in ('running', 'interrupted'):
                        attempt = record['attempts'][-1]
                        if attempt.get('host') == host_identity() and attempt.get('pid') and group_exists(attempt['pid']):
                            if process_start(attempt['pid']) != attempt.get('process_start'):
                                raise ValueError('Cannot clean an unverified reused process identity')
                            terminate_group(attempt['pid'])
                        elif any(row.get('stopped_at') is None for row in state['sessions'] if row['id'] == attempt['session_id']):
                            raise ValueError('Declare the actual old provider stop before reconciling a different host')
                        record.update(status='incomplete', reservation_usd='0', reason='Explicit interrupted-trial reconciliation; no seed discarded')
                meter(state, now)
                save_state(state_path, state)
            print(json.dumps(state['balance'], indent=2))
            return 0
        require_heldout_reservation(state, plan)
        active = next((row for row in reversed(state['sessions']) if row.get('stopped_at') is None), None)
        if active is not None and active.get('host') != host_identity():
            raise ValueError('Previous allocation belongs to another host; record its actual stop before a new session')
        if active is None:
            if state['sessions'] and not args.new_session:
                raise ValueError('A stopped billing session requires an explicit --new-session quote/start')
            if plan.get('research', True) and (args.hourly_rate is None or not args.quote_id or not args.billing_started_at):
                raise ValueError('Research requires the actual quote/rate and allocated-instance billing start')
            active = open_session(state, now, args.hourly_rate or '0', args.quote_id or 'local-unfunded-cpu-debug',
                                  parse_timestamp(args.billing_started_at) if args.billing_started_at else now,
                                  args.billing_quantum_seconds)
        elif args.new_session or args.hourly_rate is not None and decimal(args.hourly_rate) != decimal(active['hourly_rate_usd']):
            raise ValueError('Cannot change the quote of an already allocated billing session')
        (args.output / 'configs').mkdir(exist_ok=True)
        (args.output / 'jobs').mkdir(exist_ok=True)
        state['status'] = 'running'
        launched = 0
        try:
            for job in plan['jobs']:
                check_source(plan)
                record = state['jobs'][job['id']]
                if record['status'] in ('completed', 'incomplete', 'failed', 'timed_out'):
                    continue
                now = time.time()
                if record['status'] == 'running':
                    attempt = record['attempts'][-1]
                    if attempt.get('pid') and group_exists(attempt['pid']):
                        if attempt.get('host') != host_identity() or attempt.get('process_start') is None or process_start(attempt['pid']) != attempt['process_start']:
                            raise ValueError('An orphan group has no verifiable leader identity; inspect/stop it before resuming')
                        terminate_group(attempt['pid'])
                    attempt.update(status='interrupted', ended_at=now, elapsed_seconds=now - attempt['started_at'])
                    record['status'], record['reservation_usd'] = 'interrupted', '0'
                previous = sum(attempt.get('elapsed_seconds', 0) for attempt in record['attempts'])
                remaining = job['budget']['hard_wall_cap_seconds'] - previous
                previous_output = Path(record['attempts'][-1]['output_dir']) if record['attempts'] else None
                checkpoint = resumable_checkpoint(previous_output) if record['status'] == 'interrupted' and previous_output is not None else None
                resume_trial = checkpoint if record['status'] == 'interrupted' else None
                if record['status'] == 'interrupted' and (not resume_trial or remaining <= 0):
                    record.update(status='incomplete', reason='Interrupted trial has no resumable checkpoint or remaining original wall cap')
                    save_state(state_path, state)
                    continue
                if args.max_jobs is not None and launched >= args.max_jobs:
                    state['status'] = 'paused'
                    break
                if not reserve_job(state, job['id'], now, remaining + 16):
                    state['status'] = 'budget_admission_stopped'
                    record['admission'] = 'Worst-case next attempt exceeds remaining total/core envelope or a declared expense allocation'
                    break
                config = study_config(plan, job)
                config_path = args.output / 'configs' / (job['id'] + '.json')
                if config_path.exists() and read_json(config_path) != config:
                    raise ValueError('Existing trial configuration changed')
                atomic_json(config_path, config)
                job_root = args.output / 'jobs' / job['id']
                job_root.mkdir(exist_ok=True)
                output = job_root / ('attempt-' + str(len(record['attempts']) + 1).zfill(4))
                if output.exists():
                    raise ValueError('Attempt output already exists; preserve it and inspect ledger genealogy')
                command = training_command(plan, job, config_path, output, args.python, remaining, resume_trial)
                attempt = dict(started_at=now, session_id=active['id'], status='running', argv=command,
                               host=host_identity(),
                               config_sha256=digest(config), resumed_from=str(resume_trial) if resume_trial else None,
                               output_dir=str(output))
                record['attempts'].append(attempt)
                record['status'] = 'running'
                save_state(state_path, state)  # reservation is durable BEFORE launch
                launched += 1

                def on_start(pid, started):
                    attempt.update(pid=pid, process_start=started)
                    save_state(state_path, state)

                try:
                    code = run_process(command, job_root / (output.name + '.log'), remaining + 5, on_start)
                    attempt['returncode'] = code
                    result = validate_result(output / 'result.json', digest(config), job, state['source_sha256'])
                    record['status'] = result['status']
                    record['result_sha256'] = file_hash(output / 'result.json')
                    if code != (0 if result['status'] == 'completed' else 2 if result['status'] == 'incomplete' else 1):
                        raise ValueError('Learner exit status and result outcome disagree')
                except subprocess.TimeoutExpired:
                    record['status'] = 'timed_out'
                except KeyboardInterrupt:
                    record['status'] = 'interrupted'
                    raise
                except (OSError, ValueError) as error:
                    record.update(status='failed', reason=str(error))
                finally:
                    ended = time.time()
                    attempt.update(ended_at=ended, elapsed_seconds=ended - now, status=record['status'])
                    record['reservation_usd'] = '0'
                    meter(state, ended)
                    save_state(state_path, state)
                if record['status'] == 'failed':
                    state['status'] = 'failed'
                    break
            else:
                state['status'] = 'complete' if all(row['status'] == 'completed' for row in state['jobs'].values()) else 'incomplete'
        except KeyboardInterrupt:
            state['status'] = 'interrupted'
            raise
        finally:
            meter(state, time.time())
            save_state(state_path, state)
        print(json.dumps(dict(status=state['status'], balance=state['balance'],
                              note='No provider instance was stopped. An open allocated session continues accruing quoted cost until an actual stop is recorded.'), indent=2))
        return 0 if state['status'] == 'complete' else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(json.dumps(dict(status='blocked', error=str(error))), file=sys.stderr)
        raise SystemExit(2)
