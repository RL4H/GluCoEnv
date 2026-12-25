"""Offline metrics for recorded evaluation traces; this does not run a policy.

Input is JSONL (optionally gzip-compressed with a .gz suffix), one
non-overlapping interval per environment and evaluation.
Intervals carry their actual duration and glucose source. Missing measurements
are errors, not silently omitted patients or successful evaluation days.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import gzip
import json
import math
from pathlib import Path


BANDS = {
    'tir_70_180': lambda value: 70 <= value <= 180,
    'tbr_below_70': lambda value: value < 70,
    'tbr_below_54': lambda value: value < 54,
    'tar_above_180': lambda value: value > 180,
    'tar_above_250': lambda value: value > 250,
}
SOURCE_DEFINITIONS = {
    'plasma_glucose': 'Instantaneous plasma glucose Gp/VG: states[:,3]/VG (physiological state4).',
    'blood_glucose': 'Compatibility label for actual instantaneous plasma Gp/VG only; never the patient observation or info[BG].',
    'interstitial_glucose': 'Instantaneous subcutaneous/interstitial Gsc/VG: states[:,12]/VG (physiological state13); patient.observation().',
    'cgm': 'Noisy/clamped sensor CGM at the recorded native sensor cadence.',
    'sample_interval_mean_bg': 'Compatibility label for info[BG]: sensor-interval mean of interstitial Gsc/VG, five minutes with GuardianRT.',
}
SOURCES = set(SOURCE_DEFINITIONS)


def open_trace(path, mode='rb'):
    """Open plain or gzip JSONL without loading the recorded sample bank."""
    path = Path(path)
    if mode not in ('rb', 'rt'):
        raise ValueError('Trace reader supports rb or rt modes only')
    if path.suffix == '.gz':
        return gzip.open(path, mode, encoding='utf-8' if mode == 'rt' else None)
    return path.open('rb') if mode == 'rb' else path.open('r', encoding='utf-8')


def iter_trace(path):
    """Stream every recorded row, including failed episodes and burn-in."""
    with open_trace(path) as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def summarize_trace(records):
    groups, streams = {}, {}
    rows = 0
    for record in records:
        required = ('evaluation_id', 'patient', 'scenario', 'replica_id', 'episode_id',
                    'elapsed_minutes', 'duration_minutes', 'glucose_mg_dl', 'glucose_source')
        if any(key not in record for key in required):
            raise ValueError('Trace row is missing required identifiers, clock, duration, glucose or source')
        if any(record[key] is None or str(record[key]) == '' for key in required[:5]):
            raise ValueError('Evaluation, subject, scenario, replica and episode identifiers must be nonempty')
        if record['glucose_source'] not in SOURCES:
            raise ValueError('Unknown glucose source; plasma, interstitial, CGM and interval-average traces must remain distinct')
        elapsed, duration, glucose = (float(record[key]) for key in ('elapsed_minutes', 'duration_minutes', 'glucose_mg_dl'))
        if not all(math.isfinite(value) for value in (elapsed, duration, glucose)) or elapsed < 0 or duration <= 0 or glucose <= 0:
            raise ValueError('Clock, duration and glucose must be finite and physiologically signed')
        terminated = record.get('terminated', False)
        scored = record.get('scored', True)
        if not isinstance(terminated, bool) or not isinstance(scored, bool):
            raise ValueError('terminated and scored must be JSON booleans')
        key = tuple(str(record[name]) for name in ('evaluation_id', 'patient', 'scenario', 'glucose_source'))
        stream_key = key + (str(record['replica_id']),)
        episode = str(record['episode_id'])
        stream = streams.get(stream_key)
        if stream is None:
            if not math.isclose(elapsed, 0., abs_tol=1e-7):
                raise ValueError('Every environment evaluation clock must begin at zero')
            stream = streams[stream_key] = dict(end=0., episode=episode, prior_low54=False,
                                                prior_low40=False, prior_high600=False,
                                                terminal=False, first_terminal=None, episode_ids={episode}, seen_scored=False)
        if not math.isclose(elapsed, stream['end'], rel_tol=0., abs_tol=1e-7):
            raise ValueError('Evaluation intervals overlap or contain a gap; resets must preserve the elapsed evaluation clock')
        if episode != stream['episode']:
            if not stream['terminal']:
                raise ValueError('Episode changed without a recorded terminal interval')
            if episode in stream['episode_ids']:
                raise ValueError('Episode identifiers must not be reused within one evaluation stream')
            stream['episode_ids'].add(episode)
            stream.update(episode=episode, prior_low54=False, prior_low40=False, prior_high600=False, terminal=False)
        elif stream['terminal']:
            raise ValueError('A terminal episode cannot continue without a new episode identifier')
        if key not in groups:
            groups[key] = dict(minutes=0., glucose_minutes=0., bands=defaultdict(float),
                               return_sum=0., reward_samples=0, terminal_count=0,
                               low54_excursions=0, low40_excursions=0, high600_excursions=0,
                               severe_episodes=set(), replica_ids=set(), rows=0)
        group = groups[key]
        group['replica_ids'].add(str(record['replica_id']))
        if not scored and stream['seen_scored']:
            raise ValueError('Burn-in intervals cannot follow scored intervals in an evaluation stream')
        if scored and not stream['seen_scored']:
            stream.update(prior_low54=False, prior_low40=False, prior_high600=False)
        stream['seen_scored'] |= scored
        if scored:
            group['minutes'] += duration
            group['glucose_minutes'] += glucose * duration
        group['rows'] += 1
        for band, inside in BANDS.items():
            if scored and inside(glucose):
                group['bands'][band] += duration
        for name, threshold in (('low54', glucose < 54), ('low40', glucose < 40), ('high600', glucose > 600)):
            if scored and threshold and not stream['prior_' + name]:
                group[name + '_excursions'] += 1
            stream['prior_' + name] = threshold
        if scored and (glucose < 40 or glucose > 600):
            group['severe_episodes'].add((str(record['replica_id']), episode))
        if 'reward' in record and record['reward'] is not None:
            reward = float(record['reward'])
            if not math.isfinite(reward):
                raise ValueError('Recorded reward must be finite')
            if scored:
                group['return_sum'] += reward
                group['reward_samples'] += 1
        if terminated:
            if scored:
                group['terminal_count'] += 1
            if stream['first_terminal'] is None:
                stream['first_terminal'] = elapsed + duration
        stream['terminal'] = terminated
        stream['end'] = elapsed + duration
        rows += 1
    if not rows:
        raise ValueError('An empty trace does not validate learning or glucose control')
    if not any(group['minutes'] for group in groups.values()):
        raise ValueError('Trace contains no scored exposure after burn-in')
    summaries = []
    for key, group in sorted(groups.items()):
        summaries.append(dict(
            evaluation_id=key[0], patient=key[1], scenario=key[2], glucose_source=key[3],
            source_definition=SOURCE_DEFINITIONS[key[3]],
            observed_minutes=group['minutes'], observed_patient_days=group['minutes'] / 1440,
            status='summarized' if group['minutes'] else 'incomplete_no_scored_exposure',
            mean_glucose_mg_dl=group['glucose_minutes'] / group['minutes'] if group['minutes'] else None,
            time_fractions={band: group['bands'][band] / group['minutes'] if group['minutes'] else None for band in BANDS},
            excursion_counts={name: group[name + '_excursions'] for name in ('low54', 'low40', 'high600')},
            severe_biochemical_proxy_episodes=len(group['severe_episodes']),
            terminal_intervals=group['terminal_count'], replicas=len(group['replica_ids']), rows=group['rows'],
            observed_undiscounted_reward_sum=group['return_sum'] if group['reward_samples'] else None,
            reward_samples=group['reward_samples'],
        ))
    return dict(
        schema_version=1, status='summarized', trace_rows=rows, groups=summaries,
        streams=[dict(evaluation_id=key[0], patient=key[1], scenario=key[2], glucose_source=key[3],
                      replica_id=key[4], observed_minutes=stream['end'],
                      first_terminal_minutes=stream['first_terminal'],
                      first_terminal_right_censored=stream['first_terminal'] is None)
                 for key, stream in sorted(streams.items())],
        interpretation=[
            'Fractions are duration-weighted over recorded intervals, including post-reset intervals. A complete evaluation requires separately checking each stream against the prespecified horizon.',
            'Explicit scored=false burn-in rows preserve clock continuity but do not contribute glucose fractions, rewards or scored event counts. First-terminal clock includes burn-in; an excursion already present at scoring start is counted as left-censored.',
            'TIR includes70and180; TBR/TAR bounds are strict. Low40/high600 episodes and low54 excursions are biochemical simulation proxies, not clinically adjudicated severe events.',
            'Glucose sources are never pooled: plasma Gp/VG (state4), interstitial Gsc/VG (state13), sensor CGM and sensor-interval mean interstitial glucose answer different questions. Source tags must be supplied truthfully by the collector; this utility cannot infer their origin.',
            'Rewards are summed only where actually supplied. Missing rewards are unknown, not zero; never duplicate a five-minute reward across minute-level rows.',
            'Repeated samples within a seed are not independent learning trials. Aggregate uncertainty over independent training seeds and report patient/scenario strata.',
        ],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trace', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Output exists; choose a new path to preserve evidence')
    trace_hash = hashlib.sha256()
    with open_trace(args.trace) as stream:
        def records():
            for line in stream:
                trace_hash.update(line)
                if line.strip():
                    yield json.loads(line)
        result = summarize_trace(records())
    result['input_trace_sha256'] = trace_hash.hexdigest()
    result['input_trace_sha256_scope'] = 'Uncompressed JSONL bytes, including all recorded rows.'
    result['input_trace_compression'] = 'gzip' if args.trace.suffix == '.gz' else 'none'
    result['input_trace'] = str(args.trace.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Summarized {result["trace_rows"]} real trace rows into {args.output}')


if __name__ == '__main__':
    main()
