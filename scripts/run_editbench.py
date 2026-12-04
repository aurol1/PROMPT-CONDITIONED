"""Evaluate edit selectors on the synthetic executable tasks."""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from editbench.experiment import Config, POLICIES, paired_interval, rank_correlation, run_world
from experiment_settings import experiment_seed
import numpy as np


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=40)
    ap.add_argument('--start-seed', type=int)
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--candidate-cap', type=int, default=5)
    ap.add_argument('--out', default='results/editbench_v1')
    args = ap.parse_args()
    if args.seeds < 1 or not 1 <= args.rounds <= 10:
        raise SystemExit('seeds must be positive and rounds must be between 1 and 10')
    start_seed = experiment_seed("editbench_start") if args.start_seed is None else args.start_seed
    bootstrap_seed = experiment_seed("editbench_bootstrap")
    out = ROOT / args.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Output is nonempty; choose a new --out to preserve previous runs')
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(rounds=args.rounds, candidate_cap=args.candidate_cap)
    metadata = dict(status='running', evidence_level='controlled synthetic executable program selection',
                    config=cfg.__dict__, seeds=list(range(start_seed, start_seed + args.seeds)), bootstrap_seed=bootstrap_seed,
                    policies=POLICIES, python=sys.version, platform=platform.platform(), numpy=np.__version__)
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    started = time.perf_counter()
    all_rows, all_events, diagnostics, manifests = [], [], [], []
    for seed in metadata['seeds']:
        rows, events, diag, manifest = run_world(seed, cfg)
        all_rows.extend(rows); all_events.extend(events)
        diagnostics.extend(diag); manifests.append(manifest)
        print('Completed seed {} ({:.1f}s)'.format(seed, time.perf_counter() - started), flush=True)
    write_csv(out / 'trajectories.csv', all_rows)
    write_csv(out / 'events.csv', all_events)
    write_csv(out / 'diagnostics.csv', diagnostics)
    (out / 'manifests.json').write_text(json.dumps(manifests, indent=2), encoding='utf-8')
    summary = []
    finals = {p: sorted([r for r in all_rows if r['policy'] == p and r['round'] == cfg.rounds], key=lambda r:r['seed']) for p in POLICIES}
    for p in POLICIES:
        vals = finals[p]
        row = dict(policy=p, worlds=len(vals))
        for metric in ('id_success', 'ood_success', 'id_macro', 'ood_macro', 'id_regression', 'ood_regression', 'accepted', 'attempts', 'outcome_queries'):
            sample = [v[metric] for v in vals]
            lo, hi = paired_interval(sample, seed=bootstrap_seed)
            row[metric] = float(np.mean(sample))
            row[metric + '_low'] = lo; row[metric + '_high'] = hi
        summary.append(row)
    write_csv(out / 'summary.csv', summary)
    contrasts = []
    for p in POLICIES:
        if p == 'GAIN': continue
        for metric in ('id_success', 'ood_success'):
            ds = [a[metric] - b[metric] for a,b in zip(finals['GAIN'], finals[p])]
            lo, hi = paired_interval(ds, seed=bootstrap_seed)
            contrasts.append(dict(comparison='GAIN - ' + p, metric=metric, mean=float(np.mean(ds)), low=lo, high=hi,
                                  interpretation='exploratory paired world-bootstrap; unadjusted multiple comparisons'))
    write_csv(out / 'contrasts.csv', contrasts)
    correlations = []
    for seed in metadata['seeds']:
        d = [r for r in diagnostics if r['seed'] == seed]
        for predictor in ('abs_presence', 'best_train_gain'):
            correlations.append(dict(seed=seed, predictor=predictor,
                spearman=rank_correlation([r[predictor] for r in d], [r['best_test_gain'] for r in d])))
    write_csv(out / 'correlations.csv', correlations)
    metadata['status'] = 'complete'
    metadata['elapsed_s'] = time.perf_counter() - started
    metadata['physical_function_calls'] = sum(m['physical_function_calls'] for m in manifests)
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
