import unittest

from experiments.learning_metrics import SOURCE_DEFINITIONS, summarize_trace


def row(elapsed=0, duration=1, glucose=100, episode='0', **kwargs):
    return dict(evaluation_id='eval-001', patient='adult#008', scenario='hard', replica_id='0',
                episode_id=episode, elapsed_minutes=elapsed, duration_minutes=duration,
                glucose_mg_dl=glucose, glucose_source='blood_glucose', **kwargs)


class LearningMetricTests(unittest.TestCase):
    def test_time_weighting_and_exact_threshold_boundaries(self):
        trace = [row(0, 1, 70), row(1, 2, 180), row(3, 3, 69), row(6, 4, 53), row(10, 5, 250), row(15, 6, 251)]
        result = summarize_trace(trace)['groups'][0]
        fractions = result['time_fractions']
        self.assertAlmostEqual(fractions['tir_70_180'], 3/21)
        self.assertAlmostEqual(fractions['tbr_below_70'], 7/21)
        self.assertAlmostEqual(fractions['tbr_below_54'], 4/21)
        self.assertAlmostEqual(fractions['tar_above_180'], 11/21)
        self.assertAlmostEqual(fractions['tar_above_250'], 6/21)
        self.assertIsNone(result['observed_undiscounted_reward_sum'])

    def test_terminal_reset_does_not_drop_failed_time_or_duplicate_excursions(self):
        trace = [row(0, 1, 39, reward=-15), row(1, 1, 38, reward=-15, terminated=True),
                 row(2, 1, 100, episode='1', reward=1)]
        result = summarize_trace(trace)
        group = result['groups'][0]
        self.assertEqual(group['severe_biochemical_proxy_episodes'], 1)
        self.assertEqual(group['excursion_counts']['low40'], 1)
        self.assertEqual(group['terminal_intervals'], 1)
        self.assertEqual(group['observed_minutes'], 3)
        self.assertEqual(group['observed_undiscounted_reward_sum'], -29)
        self.assertEqual(result['streams'][0]['first_terminal_minutes'], 2)

    def test_sources_are_separate_and_episode_changes_need_terminal_records(self):
        first, second = row(), row()
        second['glucose_source'] = 'cgm'
        self.assertEqual(len(summarize_trace([first, second])['groups']), 2)
        with self.assertRaises(ValueError):
            summarize_trace([row(), row(1, episode='1')])

    def test_plasma_interstitial_cgm_and_interval_means_have_distinct_provenance(self):
        records = []
        for source in SOURCE_DEFINITIONS:
            record = row()
            record['glucose_source'] = source
            records.append(record)
        groups = summarize_trace(records)['groups']
        self.assertEqual(len(groups), 5)
        by_source = {group['glucose_source']: group for group in groups}
        self.assertIn('states[:,3]/VG', by_source['plasma_glucose']['source_definition'])
        self.assertIn('states[:,12]/VG', by_source['interstitial_glucose']['source_definition'])
        self.assertIn('actual instantaneous plasma', by_source['blood_glucose']['source_definition'])
        self.assertIn('mean of interstitial', by_source['sample_interval_mean_bg']['source_definition'])

    def test_missing_nonfinite_gapped_and_empty_traces_fail(self):
        for trace in ([], [row(glucose=float('nan'))], [row(duration=0)], [row(), row(2)], [row(1)]):
            with self.assertRaises(ValueError):
                summarize_trace(trace)

    def test_burnin_time_is_retained_but_not_scored(self):
        result = summarize_trace([row(0, 2, 50, scored=False, reward=-2), row(2, 1, 100, reward=1)])
        self.assertEqual(result['groups'][0]['observed_minutes'], 1)
        self.assertEqual(result['groups'][0]['observed_undiscounted_reward_sum'], 1)
        self.assertEqual(result['groups'][0]['time_fractions']['tir_70_180'], 1)
        self.assertEqual(result['streams'][0]['observed_minutes'], 3)
        with self.assertRaises(ValueError):
            summarize_trace([row(scored=False)])


if __name__ == '__main__':
    unittest.main()
