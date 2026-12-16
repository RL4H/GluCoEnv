"""Check native multicore cohort partitioning and independent reference workers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmarks.pool import partition_indices


REFERENCE = Path(os.environ.get('GLUCOENV_REFERENCE_PYTHON', '/workspace/.venvs/simglucose/bin/python'))


class PartitionTests(unittest.TestCase):
    def test_balanced_partitions_cover_each_environment_exactly_once(self):
        for n_envs in (1, 2, 5, 8, 32):
            for workers in range(1, n_envs + 1):
                parts = partition_indices(n_envs, workers)
                self.assertEqual([index for part in parts for index in part], list(range(n_envs)))
                self.assertLessEqual(max(map(len, parts)) - min(map(len, parts)), 1)
                self.assertEqual(len(parts), workers)

    def test_idle_workers_are_rejected(self):
        for n_envs, workers in ((0, 1), (2, 0), (2, 3)):
            with self.assertRaises(ValueError):
                partition_indices(n_envs, workers)


@unittest.skipUnless(REFERENCE.exists(), 'optional independent Simglucose reference environment unavailable')
class NativePoolTests(unittest.TestCase):
    def run_pool(self, directory, workers, *extra):
        output = Path(directory) / f'workers-{workers}.json'
        command = [sys.executable, '-m', 'benchmarks.pool', '--reference-python', str(REFERENCE),
                   '--workers', str(workers), '--n-envs', '3', '--steps', '2', '--warmup', '0',
                   '--repetitions', '1', '--timeout', '30', '--output', str(output), *extra]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
        self.assertTrue(output.is_file(), completed.stderr)
        return completed, json.loads(output.read_text())

    def test_partitioning_preserves_heterogeneous_patient_states_and_transition_counts(self):
        names = ['adolescent#001', 'adult#001', 'child#001']
        with tempfile.TemporaryDirectory() as directory:
            single_run, single = self.run_pool(directory, 1, '--patients', *names)
            multi_run, multi = self.run_pool(directory, 2, '--patients', *names)
        self.assertEqual(single_run.returncode, 0, single_run.stderr)
        self.assertEqual(multi_run.returncode, 0, multi_run.stderr)
        self.assertEqual(single['status'], 'passed')
        self.assertEqual(multi['status'], 'passed')
        self.assertEqual(single['patient_names'], names)
        self.assertEqual(multi['patient_names'], names)
        self.assertEqual(single['final_states'], multi['final_states'])
        self.assertNotEqual(single['final_states'][0], single['final_states'][1])
        self.assertNotEqual(single['final_states'][1], single['final_states'][2])
        self.assertEqual(single['expected_worker_steps'], 3)
        self.assertEqual(multi['expected_total_patient_transitions'], 9)
        self.assertEqual(multi['samples'][0]['transitions'], 6)
        self.assertEqual(len(multi['samples'][0]['worker_process_cpu_seconds']), 2)
        self.assertGreater(multi['samples'][0]['total_process_cpu_seconds'], 0)
        self.assertGreater(multi['samples'][0]['sum_process_lifetime_peak_rss_bytes'], 0)

    def test_failed_worker_returns_failure_and_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            completed, result = self.run_pool(directory, 2, '--patient', 'missing-patient')
        self.assertNotEqual(completed.returncode, 0)
        self.assertEqual(result['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
