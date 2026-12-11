from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from experiments.learning_plan import make_plan, seal, source_identity, verify
from experiments.learning_study import (
    ROOT, ALLOCATIONS, CPU_CHECKS, apply_cpu_proof, atomic_json, balance, check_debug_limits,
    attach_project, check_source, decimal, digest, exclusive_study, file_hash, load_state, main, merge_expenses,
    meter, new_state, open_session, reserve_job, run_process, save_state,
    require_heldout_reservation, study_config, training_command, validate_cpu_proof, validate_gpu_proof, validate_result,
)


class LearningStudyTests(unittest.TestCase):
    def plan(self, algorithms=('ppo-feedforward',)):
        return seal(make_plan('cpu-debug', algorithms=algorithms, source_identity=source_identity(ROOT)))

    def proof(self, root, plan):
        evidence = root / 'actual-test-output.json'
        evidence.write_text('{"test_fixture":true}')
        proof = root / 'cpu-proof.json'
        atomic_json(proof, dict(schema_version=1, proof_type='learning-cpu-validation', status='passed',
                               source_sha256=plan['source_identity']['learning_pipeline_sha256'],
                               algorithms=plan['algorithms'], checks={key: 'passed' for key in CPU_CHECKS},
                               artifacts=[dict(path=str(evidence), sha256=file_hash(evidence))]))
        return proof

    def test_debug_is_bounded_nonresearch_and_sealed(self):
        plan = self.plan(('sac', 'td3'))
        verify(plan)
        check_debug_limits(plan)
        self.assertFalse(plan['research'])
        self.assertEqual(len(plan['jobs']), 2)
        changed = deepcopy(plan)
        changed['jobs'][0]['budget']['target'] = 5000
        with self.assertRaises(ValueError):
            check_debug_limits(changed)
        with self.assertRaises(ValueError):
            check_debug_limits(seal(make_plan('report-core')))

    def test_source_changes_require_a_new_design(self):
        plan = self.plan()
        check_source(plan)
        changed = deepcopy(plan)
        changed['source_identity']['learning_pipeline_sha256'] = 'old'
        with self.assertRaises(ValueError):
            check_source(changed)

    def test_cpu_proof_requires_all_checks_source_and_unchanged_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.plan()
            path = self.proof(root, plan)
            validate_cpu_proof(path, plan['algorithms'])
            amended = apply_cpu_proof(plan, path)
            self.assertEqual(amended['readiness'], 'cpu-validated-gpu-unrun')
            self.assertFalse(amended['executable'])
            data = json.loads(path.read_text())
            data['checks'].pop('checkpoint_resume')
            atomic_json(path, data)
            with self.assertRaises(ValueError):
                validate_cpu_proof(path, plan['algorithms'])
            self.proof(root, plan)
            (root / 'actual-test-output.json').write_text('changed')
            with self.assertRaises(ValueError):
                validate_cpu_proof(path, plan['algorithms'])

    def test_cpu_reference_never_qualifies_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cpu.json'
            atomic_json(path, dict(schema_version=1, status='passed', config=dict(device='cpu')))
            with self.assertRaises(ValueError):
                validate_gpu_proof(path, self.plan())

    def test_cuda_gate_checks_all_subjects_source_runtime_and_fixed_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = source_identity(ROOT)
            plan = seal(make_plan('report-core', source_identity=identity))
            hardware = dict(name='synthetic-test-device', torch_version='test-build')
            reference = dict(status='passed', subjects=[f'{age}#{n:03d}' for age in ('adolescent', 'adult', 'child') for n in range(1, 11)],
                config=dict(plan['simulation'], minutes=1440, reference_rtol=1e-10, reference_atol=1e-12),
                metadata=dict(patient_source_sha256=file_hash(ROOT / 'glucoenv/env/patient.py'),
                              cuda_device=hardware['name'], torch=hardware['torch_version']),
                results=[dict(protocol=p, passed=True, metrics=dict(finite=True, bg_max_abs_mg_dl=.01, state_normalized_max=.001))
                         for p in ('basal', 'meal', 'challenge')])
            artifact = root / 'reference.json'
            atomic_json(artifact, reference)
            path = root / 'qualification.json'

            def write_proof():
                atomic_json(path, dict(schema_version=1, proof_type='learning-gpu-qualification', status='passed',
                    source_sha256=identity['learning_pipeline_sha256'], patient_source_sha256=file_hash(ROOT / 'glucoenv/env/patient.py'),
                    simulation=plan['simulation'], algorithms=plan['algorithms'], cuda=hardware,
                    checks=dict(cuda_tests='passed', training_device_smoke='passed'),
                    reference_result=str(artifact), reference_result_sha256=file_hash(artifact),
                    artifacts=[dict(path=str(artifact), sha256=file_hash(artifact))]))
            write_proof()
            validate_gpu_proof(path, plan, identity, hardware)
            reference['results'][0]['metrics']['state_normalized_max'] = .1
            atomic_json(artifact, reference)
            write_proof()
            with self.assertRaises(ValueError):
                validate_gpu_proof(path, plan, identity, hardware)

    def test_budget_reserves_worst_case_and_never_borrows_another_allocation(self):
        state = new_state(self.plan(), 100)
        job_id = next(iter(state['jobs']))
        open_session(state, 100, '.5', 'test-quote')
        merge_expenses(state, [dict(id='prior-core', allocation='core_trial_compute', amount_usd='69', status='committed')])
        self.assertTrue(reserve_job(state, job_id, 100, 7200))
        self.assertEqual(balance(state)['allocations']['core_trial_compute']['available_usd'], '0E-8')
        state['jobs'][job_id]['reservation_usd'] = '0'
        self.assertFalse(reserve_job(state, job_id, 100, 7201))
        self.assertEqual(sum(decimal(value) for value in ALLOCATIONS.values()), Decimal(100))

    def test_idle_and_restart_time_are_metered_from_the_same_open_session(self):
        with tempfile.TemporaryDirectory() as directory:
            state = new_state(self.plan(), 100)
            open_session(state, 100, '.5', 'test-quote')
            meter(state, 3700)
            path = Path(directory) / 'state.json'
            save_state(path, state)
            resumed = load_state(path)
            meter(resumed, 7300)
            self.assertEqual(decimal(resumed['balance']['committed_usd']), Decimal('1'))
            self.assertTrue(resumed['balance']['billing_open'])
            resumed['sessions'][0]['stopped_at'] = 7300
            meter(resumed, 10900)
            self.assertEqual(decimal(resumed['balance']['committed_usd']), Decimal('1'))

    def test_new_study_directory_cannot_reset_the_project_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = root / 'project-budget.json'
            first = attach_project(new_state(self.plan(), 100), ledger)
            open_session(first, 100, '.5', 'test-quote')
            merge_expenses(first, [dict(id='previous-work', allocation='core_trial_compute', amount_usd='69.5', status='committed')])
            first_id = next(iter(first['jobs']))
            self.assertTrue(reserve_job(first, first_id, 100, 3600))
            save_state(root / 'study-a.json', first)
            second = attach_project(new_state(self.plan(), 100), ledger)
            self.assertEqual(decimal(balance(second)['allocations']['core_trial_compute']['available_usd']), Decimal(0))
            self.assertFalse(reserve_job(second, next(iter(second['jobs'])), 100, 60))
            self.assertIn(first['study_id'], second['_project_studies'])

    def test_external_reservation_settles_but_committed_expense_cannot_disappear(self):
        state = new_state(self.plan(), 100)
        reservation = dict(id='disk', allocation='reserve', amount_usd='4', status='reserved')
        merge_expenses(state, [reservation])
        self.assertEqual(decimal(balance(state)['reserved_usd']), Decimal(4))
        expense = dict(reservation, amount_usd='3', status='committed')
        merge_expenses(state, [expense])
        self.assertEqual(decimal(balance(state)['committed_usd']), Decimal(3))
        self.assertEqual(decimal(balance(state)['reserved_usd']), Decimal(0))
        with self.assertRaises(ValueError):
            merge_expenses(state, [dict(expense, amount_usd='0')])

    def test_oversized_declared_expense_blocks_future_jobs(self):
        state = new_state(self.plan(), 100)
        open_session(state, 100, '.5', 'test-quote')
        merge_expenses(state, [dict(id='storage-overrun', allocation='reserve', amount_usd='21', status='committed')])
        self.assertFalse(reserve_job(state, next(iter(state['jobs'])), 100, 60))

    def test_core_requires_explicit_heldout_and_export_reservation(self):
        plan = seal(make_plan('report-core', source_identity=source_identity(ROOT)))
        state = new_state(plan, 100)
        with self.assertRaises(ValueError):
            require_heldout_reservation(state, plan)
        merge_expenses(state, [dict(id='heldout', allocation='reserve', amount_usd='12', status='reserved',
                                    purpose='heldout_evaluation_export')])
        require_heldout_reservation(state, plan)

    def test_wall_completion_uses_cap_with_finalization_and_no_idle_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = deepcopy(self.plan()['jobs'][0])
            job['budget'].update(kind='wall_seconds', target=60)
            atomic_json(root / 'eval.json', dict(status='complete', coverage=dict(status='complete')))
            result = dict(status='completed', study_config_sha256='cfg', source_identity=dict(learning_pipeline_sha256='src'),
                completion=dict(target_reached=True, wall_protocol='inclusive-cap-reserved-finalization-v1',
                                reason='wall_training_boundary_reserved_for_final_evaluation'),
                updates=1, actor_updates=1, critic_updates=1, weights_finite=True, actor_weights_changed=True,
                critic_weights_changed=True, elapsed_seconds_total=58, final_evaluation=str(root / 'eval.json'))
            atomic_json(root / 'result.json', result)
            validate_result(root / 'result.json', 'cfg', job, 'src')
            result['completion']['reason'] = 'arbitrary_early_exit'
            atomic_json(root / 'result.json', result)
            with self.assertRaises(ValueError):
                validate_result(root / 'result.json', 'cfg', job, 'src')

    def test_ledger_tamper_and_parallel_admission_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'state.json'
            state = new_state(self.plan(), 100)
            save_state(path, state)
            data = json.loads(path.read_text())
            data['expenses'] = []
            data['created_at'] = 0
            atomic_json(path, data)
            with self.assertRaises(ValueError):
                load_state(path)
            with exclusive_study(root):
                with self.assertRaises(ValueError):
                    with exclusive_study(root):
                        pass

    def test_command_and_contract_keep_original_budget_on_resume(self):
        plan = self.plan()
        job = plan['jobs'][0]
        argv = training_command(plan, job, '/tmp/config $(x).json', '/tmp/output', attempt_seconds=5, resume='/tmp/checkpoint.pt')
        self.assertIn('/tmp/config $(x).json', argv)
        self.assertIn('--resume', argv)
        self.assertEqual(argv[argv.index('--resume') + 1], '/tmp/checkpoint.pt')
        self.assertEqual(argv[argv.index('--hard-wall-cap-seconds') + 1], '60')
        self.assertEqual(argv[argv.index('--attempt-wall-cap-seconds') + 1], '5')
        self.assertEqual(study_config(plan, job)['job']['budget']['target'], 16)

    def test_completed_result_requires_the_exact_target_and_optimizer_work(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            plan = self.plan()
            job = plan['jobs'][0]
            value = dict(status='completed', study_config_sha256='cfg',
                         source_identity=dict(learning_pipeline_sha256='source'),
                         completion=dict(target_reached=True), updates=1, interactions=15,
                         actor_updates=1, critic_updates=1, weights_finite=True,
                         actor_weights_changed=True, critic_weights_changed=True, elapsed_seconds_total=1,
                         final_evaluation=str(Path(directory) / 'eval.json'))
            atomic_json(Path(directory) / 'eval.json', dict(status='complete', coverage=dict(status='complete')))
            atomic_json(path, value)
            with self.assertRaises(ValueError):
                validate_result(path, 'cfg', job, 'source')
            value['interactions'] = 16
            atomic_json(path, value)
            self.assertEqual(validate_result(path, 'cfg', job, 'source')['status'], 'completed')

    def test_real_executor_state_resumes_without_repeating_completed_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.plan(('ppo-feedforward', 'sac'))
            plan_path = root / 'plan.json'
            atomic_json(plan_path, plan)
            proof = self.proof(root, plan)
            output = root / 'study'
            commands = []

            def fake_train(command, log, timeout, on_start):
                commands.append(command)
                current = load_state(output / 'study_state.json')
                active = next(row for row in current['jobs'].values() if row['status'] == 'running')
                self.assertEqual(len(active['attempts']), 1)
                config_path = Path(command[command.index('--study-config') + 1])
                config = json.loads(config_path.read_text())
                target = Path(command[command.index('--output') + 1])
                self.assertFalse(target.exists())
                target.mkdir()
                atomic_json(target / 'eval.json', dict(status='complete', coverage=dict(status='complete')))
                atomic_json(target / 'result.json', dict(status='completed',
                    study_config_sha256=digest(config), source_identity=plan['source_identity'],
                    completion=dict(target_reached=True), interactions=16, updates=2,
                    actor_updates=2, critic_updates=2, weights_finite=True, actor_weights_changed=True,
                    critic_weights_changed=True, elapsed_seconds_total=1, final_evaluation=str(target / 'eval.json')))
                return 0

            args = ['--plan', str(plan_path), '--output', str(output), '--cpu-proof', str(proof), '--max-jobs', '1']
            with patch('experiments.learning_study.run_process', fake_train):
                self.assertEqual(main(args), 2)
                self.assertEqual(main(args + ['--resume']), 0)
            self.assertEqual(len(commands), 2)
            state = load_state(output / 'study_state.json')
            self.assertTrue(all(row['status'] == 'completed' for row in state['jobs'].values()))
            self.assertTrue(all(len(row['attempts']) == 1 for row in state['jobs'].values()))

    def test_callback_failure_terminates_the_started_process(self):
        with tempfile.TemporaryDirectory() as directory:
            pids = []
            def fail(pid, started):
                pids.append(pid)
                raise ValueError('ledger disk failure')
            with self.assertRaises(ValueError):
                run_process([sys.executable, '-c', 'import time; time.sleep(30)'], Path(directory) / 'log', 5, fail)
            self.assertTrue(pids)
            self.assertFalse(Path('/proc/' + str(pids[0])).exists())

    def test_sigterm_to_coordinator_cleans_its_separate_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pid_file = root / 'child.pid'
            program = (
                'import sys,time; from pathlib import Path; '
                'from experiments.learning_study import termination_guard,run_process; '
                f'pid_file=Path({str(pid_file)!r}); '
                'body=lambda:run_process([sys.executable,"-c","import time; time.sleep(30)"],'
                f'Path({str(root / "child.log")!r}),40,lambda pid,stamp:pid_file.write_text(str(pid))); '
                'termination_guard(body)()')
            parent = subprocess.Popen([sys.executable, '-c', program], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 5
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(pid_file.exists())
                parent.terminate()
                parent.wait(timeout=6)
                child = Path('/proc/' + pid_file.read_text().strip())
                self.assertFalse(child.exists(), 'The coordinator must reap the child after terminating its group')
            finally:
                if parent.poll() is None:
                    parent.kill()
                    parent.wait()


if __name__ == '__main__':
    unittest.main()
