#!/usr/bin/env python3
"""Summarize one CoIN result directory (data/results_coin_<timestamp>/).

Reports SR, SPL, SoftSPL, mean final DTG and the distractor-stop rate
(distractor_success), with a 95% bootstrap interval on SR that resamples
targets, not episodes: CoIN gives each target about ten starts with one
instruction, so episodes of one target are not independent. Writes
summary.json and per_episode.csv next to the results.

  python tools/summarize_coin.py data/results_coin_val_seen_20261106_120000_123
"""
import argparse
import ast
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

METRICS = ('success', 'spl', 'softspl', 'distance_to_goal', 'distractor_success')


def load_rows(root):
    root = Path(root)
    merged = root / 'experiment_0' / 'results.txt'
    files = [merged] if merged.exists() else sorted(root.glob('gpu*/results.txt'))
    rows = []
    for path in files:
        rows += [ast.literal_eval(line) for line in path.read_text().splitlines() if line.strip()]
    keys = [(Path(str(r['scene_id'])).name, str(r['episode_id'])) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f'{root}: duplicate (scene, episode_id) rows')
    return rows


def target_of(row):
    return Path(str(row['scene_id'])).name, str(row.get('goal_object_id'))


def logged_scoring_evidence(root, info, rows):
    """Match the merged result to its completed worker attempt and its first and last actions."""
    schedule = json.loads((root / 'schedule.json').read_text())
    done = [a for a in schedule['assignments'] if a['status'] == 'done']
    workers = {a['dataset_index']: int(a['gpu']) for a in done}
    indexed = {r['dataset_index']: r for r in rows}
    if not (len(rows) == len(done) == info['total'] and workers.keys() == indexed.keys() == set(range(len(rows)))):
        raise ValueError(f'{root}: incomplete or duplicate episodes')
    evidence = {}
    logs = Path(__file__).resolve().parents[1] / 'outputs'
    for worker in set(workers.values()):
        log = logs / f"coin_{info['timestamp']}_gpu{worker}.log"
        row = None
        with log.open('rb') as stream:
            for line in stream:
                if line.startswith(b'[Run Header] '):
                    row = None
                elif line.startswith(b'[Schedule] event=claim '):
                    claim = dict(re.findall(r'(\w+)=(\S+)', line.decode()))
                    index = int(claim['dataset_index'])
                    row = indexed[index] if workers[index] == worker else None
                    first = last = None
                    if row is not None:
                        if any(claim[k] != str(row[k]) for k in ('scene_id', 'episode_id', 'goal_object_id')):
                            raise ValueError(f'{log}: episode identity mismatch at index {index}')
                        evidence.pop(index, None)
                elif row is not None and line.startswith(b'[Step] '):
                    last = line[7:]
                    if first is None:
                        first = json.loads(last)
                elif row is not None and line.startswith(b'[EpisodeEnd] '):
                    end = json.loads(line.partition(b'] ')[2])
                    if (all(end[k] == row[k] for k in ('dataset_index', 'num_steps', 'success', 'spl', 'softspl'))
                            and end['final_dtg_gt'] == round(row['distance_to_goal'], 3)):
                        if end['termination'] == row.get('termination') == 'input_image_rejected':
                            evidence[index] = (False, first)
                            row = None
                            continue
                        final = json.loads(last)
                        stopped = final['action'] == 0
                        # Benchmark._termination_reason checks the step limit before STOP.
                        # Habitat Success still uses the action executed at the last step.
                        at_limit = row['num_steps'] == 500 and end['termination'] == 'step_limit'
                        if (first['dataset_index'] != index or final['dataset_index'] != index
                                or final['atomic_steps'] != row['num_steps']
                                or not 1 <= row['num_steps'] <= 500
                                or not (at_limit or (stopped and end['termination'] == 'stop_called'))):
                            raise ValueError(f'{log}: inconsistent terminal action at index {index}')
                        evidence[index] = (stopped, first)
                    row = None
    return evidence


def scoring_evidence(root, info, rows):
    """Standard scoring requires a logged final action for every merged row."""
    evidence = logged_scoring_evidence(root, info, rows)
    missing = {row['dataset_index'] for row in rows} - evidence.keys()
    if missing:
        raise ValueError(f'{root}: missing matching episode logs for {sorted(missing)}')
    return evidence


def rescore_1m(root):
    """Score the original STOP actions; use the logged SoftSPL to recover path efficiency."""
    info = json.loads((root / 'run_info.json').read_text())
    if info['protocol'] != 'coin-official' or not (root / 'experiment_0/results.txt').is_file():
        raise ValueError(f'{root}: expected merged 0.25 m CoIN results')
    rows = load_rows(root)
    evidence = scoring_evidence(root, info, rows)
    successes = 0
    lower_sum = upper_sum = 0.0
    for row in rows:
        index = row['dataset_index']
        stopped, first = evidence[index]
        distance = row['distance_to_goal']
        if not math.isfinite(distance) or distance < 0 or bool(row['success']) != (stopped and distance < 0.25):
            raise ValueError(f'{root}: cannot reproduce original success at index {index}')
        if not stopped or distance >= 1:
            continue
        successes += 1
        # First action is an in-place turn. Its DTG is the initial geodesic distance,
        # rounded to 0.001 m. Habitat SoftSPL = max(0, 1 - final/initial) * efficiency.
        start = first['dtg_gt']
        if (first['policy_step'] != 1 or first['primitives'] != 1 or first['action'] not in (2, 3)
                or start - 0.0005 <= distance or not 0 < row['softspl'] <= 1):
            raise ValueError(f'{root}: cannot recover path efficiency at index {index}')
        lower = row['softspl'] / (1 - distance / (start + 0.0005))
        upper = min(1.0, row['softspl'] / (1 - distance / (start - 0.0005)))
        if lower > upper + 1e-9:
            raise ValueError(f'{root}: invalid path efficiency at index {index}')
        if row['success']:
            if not lower - 1e-9 <= row['spl'] <= upper + 1e-9:
                raise ValueError(f'{root}: cannot reproduce original SPL at index {index}')
            lower = upper = row['spl']
        lower_sum += lower
        upper_sum += upper

    n = len(rows)
    bounds = [value * 100 / n for value in (lower_sum, upper_sum)]
    if round(bounds[0], 2) != round(bounds[1], 2):
        raise ValueError(f'{root}: SPL is ambiguous at two decimal places: {bounds}')
    report = {'run': info['timestamp'], 'split': info['split'], 'episodes': n,
              'successes_025m': int(sum(r['success'] for r in rows)), 'successes_1m': successes,
              'sr_025m_pct': sum(r['success'] for r in rows) * 100 / n,
              'spl_025m_pct': sum(r['spl'] for r in rows) * 100 / n,
              'sr_1m_pct': successes * 100 / n, 'spl_1m_pct': round(bounds[0], 2),
              'spl_1m_pct_rounding_bounds': bounds}
    (root / 'summary_1m.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def bootstrap_sr(rows, reps=2000, seed=0):
    by_target = defaultdict(list)
    for row in rows:
        by_target[target_of(row)].append(float(row['success']))
    groups = list(by_target.values())
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    rates = []
    for _ in range(reps):
        sample = [rng.choice(groups) for _ in groups]
        rates.append(sum(map(sum, sample)) / sum(map(len, sample)))
    rates.sort()
    return [rates[int(0.025 * reps)], rates[int(0.975 * reps) - 1]]


def summarize(root):
    root = Path(root)
    rows = load_rows(root)
    info_path = root / 'run_info.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    summary = {'results_root': str(root), 'split': info.get('split'), 'subset': info.get('subset'),
               'expected_episodes': info.get('total'), 'episodes': len(rows),
               'targets': len({target_of(r) for r in rows})}
    for name in METRICS:
        values = [float(r[name]) for r in rows if r.get(name) is not None]
        summary[name] = round(sum(values) / len(values), 4) if values else None
    interval = bootstrap_sr(rows)
    summary['success_ci95_target_bootstrap'] = None if interval is None else [round(v, 4) for v in interval]
    rejected = sum(r.get('termination') == 'input_image_rejected' for r in rows)
    if rejected:
        summary['input_image_rejected'] = rejected
    summary['ended_before_step_limit'] = sum(int(r.get('num_steps', 0)) < 500 for r in rows)
    collection = info.get('evaluation_kind') == 'collection' or info.get('switches', {}).get('INSTANCE_COLLECT_ONLY') == 'true'
    summary['evaluation_kind'] = 'collection' if collection else 'navigation'
    if collection:
        summary['raw_navigation_metrics_not_for_comparison'] = {k: summary[k] for k in METRICS}
        for name in METRICS:
            summary[name] = None
        summary['success_ci95_target_bootstrap'] = None
        summary['completed_budget_episodes'] = sum(int(r.get('num_steps', 0)) == 500 for r in rows)
    with open(root / 'per_episode.csv', 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'scene', 'episode_id', 'goal_object_id', 'goal', *METRICS, 'num_steps'])
        for row in rows:
            writer.writerow([summary['split'], Path(str(row['scene_id'])).name, row['episode_id'],
                             row.get('goal_object_id'), row.get('goal'),
                             *[row.get(name) for name in METRICS], row.get('num_steps')])
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_roots', nargs='+')
    parser.add_argument('--rescore-1m', action='store_true',
                        help='rescore completed CoIN trajectories offline and write summary_1m.json')
    args = parser.parse_args()
    for root in args.results_roots:
        if args.rescore_1m:
            r = rescore_1m(Path(root))
            print(f"{r['split']}: {r['successes_025m']} -> {r['successes_1m']}/{r['episodes']}, "
                  f"1 m SR={r['sr_1m_pct']:.2f}% SPL={r['spl_1m_pct']:.2f}%")
            continue
        s = summarize(root)
        ci = s['success_ci95_target_bootstrap']
        missing = '' if s['expected_episodes'] in (None, s['episodes']) else f' (expected {s["expected_episodes"]})'
        if s['evaluation_kind'] == 'collection':
            print(f"{root}: COLLECTION episodes={s['episodes']}{missing} "
                  f"budget_500={s['completed_budget_episodes']} targets={s['targets']}; "
                  'SR/SPL not applicable (STOP disabled)')
            continue
        print(f"{s['split'] or root}: episodes={s['episodes']}{missing} targets={s['targets']} "
              f"SR={s['success']} CI95={ci} SPL={s['spl']} SoftSPL={s['softspl']} "
              f"DTG={s['distance_to_goal']} distractor_stop={s['distractor_success']} "
              f"ended_before_step_limit={s['ended_before_step_limit']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
