from copy import deepcopy
from collections import Counter
import unittest

from experiments.learning_plan import make_plan, seal, validate_plan, verify


class LearningPlanTests(unittest.TestCase):
    def test_expected_study_sizes_and_budget_caps(self):
        for profile, jobs, hours in [('engineering-pilot', 8, 2), ('minimal', 30, 60), ('full', 80, 160)]:
            plan = make_plan(profile)
            self.assertEqual(len(plan['jobs']), jobs)
            self.assertEqual(plan['budget']['summed_hard_wall_caps_hours'], hours)
            self.assertFalse(plan['executable'])
            self.assertEqual(plan['readiness'], 'blocked')
            self.assertEqual(plan['algorithms'], ['ppo-windowed-lstm'])
            self.assertTrue(all(job['algorithm'] == 'ppo-windowed-lstm' for job in plan['jobs']))
            self.assertFalse(plan['future_variants']['episode_recurrent_ppo']['included_in_generated_jobs'])

    def test_fixed_batch_and_exact_interaction_targets(self):
        plan = make_plan('full', include_rescue=True, include_exploratory=True)
        for job in plan['jobs']:
            self.assertEqual(job['rollout_batch'], job['n_envs'] * job['horizon_steps'])
            if job['study_group'] == 'fixed_batch':
                self.assertEqual(job['rollout_batch'], 18432)
            elif job['study_group'] == 'batch_rescue':
                self.assertEqual(job['rollout_batch'], 36864)
            if job['budget']['kind'] == 'interactions':
                self.assertEqual(job['budget']['target'] % job['rollout_batch'], 0)
            self.assertEqual(job['ppo']['objective_version'], 'discounted-gae-tanh-v1')
            self.assertEqual(job['ppo']['return_type'], 'discount')
            self.assertEqual(job['ppo']['gamma'], .99)
            self.assertEqual(job['ppo']['gae_lambda'], .95)

    def test_disjoint_balanced_subjects_and_five_training_seeds(self):
        plan = make_plan()
        split = plan['population']
        self.assertEqual(len(split['training_patients']), 18)
        self.assertEqual(len(split['validation_patients']), 3)
        self.assertEqual(len(split['test_patients']), 9)
        self.assertEqual(plan['seeds'], [0, 1, 2, 3, 4])
        validate_plan(plan)
        plan['population']['test_patients'].append(split['training_patients'][0])
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_manifest_tampering_is_detected(self):
        plan = seal(make_plan())
        verify(plan)
        changed = deepcopy(plan)
        changed['jobs'][0]['budget']['target'] += 1
        with self.assertRaises(ValueError):
            verify(changed)

    def test_episode_recurrent_label_is_not_an_alias_for_windowed_lstm(self):
        with self.assertRaises(ValueError):
            make_plan(algorithms=('ppo-recurrent',))

    def test_off_policy_ratios_are_individual_transition_based_and_not_executable(self):
        plan = make_plan('minimal', algorithms=('sac', 'td3'))
        for job in plan['jobs']:
            self.assertIsNone(job['horizon_steps'])
            self.assertIsNone(job['rollout_batch'])
            self.assertEqual(job['off_policy']['gradient_updates_per_new_individual_transition'], {'numerator': 1, 'denominator': 32})
            self.assertFalse(job['execution']['runnable'])
            self.assertIn('algorithm_implementation:' + job['algorithm'], job['execution']['blocked_by'])

    def test_report_core_exact_composition_and_five_seeds_per_budget(self):
        plan = make_plan('report-core')
        self.assertEqual(len(plan['jobs']), 70)
        self.assertEqual(plan['algorithms'], ['ppo-windowed-lstm', 'ppo-feedforward', 'sac', 'td3'])
        counts = Counter((job['algorithm'], job['study_group']) for job in plan['jobs'])
        self.assertEqual(counts, {('ppo-windowed-lstm', 'fixed_batch'): 30,
                                  ('ppo-windowed-lstm', 'batch_rescue'): 10,
                                  ('ppo-feedforward', 'fixed_batch'): 10,
                                  ('sac', 'off_policy_parallelism'): 10,
                                  ('td3', 'off_policy_parallelism'): 10})
        self.assertEqual(Counter(job['budget']['kind'] for job in plan['jobs']), {'interactions': 35, 'wall_seconds': 35})
        validate_plan(plan)
        verify(seal(plan))

    def test_report_core_total_usd100_is_an_advisory_cap_not_runtime_estimate(self):
        plan = make_plan('report-core', hourly_rate=.5)
        budget = plan['budget']
        self.assertEqual(budget['summed_hard_wall_caps_hours'], 140)
        self.assertEqual(budget['hard_cap_compute_cost'], 70)
        self.assertEqual(budget['allocation_usd'], {'engineering_pilot': 5, 'core_trial_compute': 70, 'second_gpu_confirmation': 5, 'reserve': 20})
        self.assertEqual(sum(budget['allocation_usd'].values()), 100)
        self.assertEqual(budget['total_project_budget_usd'], 100)
        self.assertIsNone(budget['total_estimated_runtime_hours'])
        self.assertTrue(budget['advisory_only'])
        self.assertFalse(budget['authorizes_rental'])

    def test_report_core_rejects_selection_overrides_and_overbudget_quotes(self):
        for kwargs in (dict(algorithms=('ppo-windowed-lstm',)), dict(include_rescue=True),
                       dict(include_exploratory=True), dict(hourly_rate=.51),
                       dict(currency='AUD'), dict(wall_seconds=7201)):
            with self.assertRaises(ValueError):
                make_plan('report-core', **kwargs)

    def test_report_core_cannot_drop_a_seed_after_selection(self):
        plan = make_plan('report-core')
        plan['jobs'].pop()
        with self.assertRaises(ValueError):
            validate_plan(plan)


if __name__ == '__main__':
    unittest.main()
