"""Compare skill-selection policies under the same proposal and evaluation budget."""
import random
from dataclasses import dataclass

import numpy as np

from experiment_settings import experiment_seed
from .tasks import build_suite

POLICIES = ('NO_EVO', 'RANDOM', 'ROUND_ROBIN', 'FREQUENCY', 'FAILURE',
            'ABS_LOO', 'HARM_LOO', 'STALE_GAIN', 'STATIC_ORDER', 'GAIN')


def mean(values):
    return float(np.mean(values))


def rank_correlation(x, y):
    def ranks(a):
        a = np.asarray(a)
        return np.array([sum(a < v) + (sum(a == v) - 1) / 2 for v in a])
    a, b = ranks(x), ranks(y)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def paired_interval(values, seed=None, repeats=4000):
    vals = np.asarray(values, dtype=float)
    rng = np.random.default_rng(experiment_seed("editbench_bootstrap") if seed is None else seed)
    means = vals[rng.integers(0, len(vals), (repeats, len(vals)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


@dataclass(frozen=True)
class Config:
    rounds: int = 8
    n_per_family: int = 80
    probe_per_family: int = 24
    gate_per_family: int = 8
    candidate_cap: int = 5


class OutcomeBank:
    """Cache executable outcomes by split and count physical calls."""

    def __init__(self, suite):
        self.suite = suite
        self.cache = {}
        self.physical_calls = 0

    def matrix(self, split):
        if split not in self.cache:
            cases = self.suite.cases(split)
            n = len(cases) // len(self.suite.skills)
            table = np.zeros((len(self.suite.skills), 5, n), dtype=np.int8)
            fallback = np.zeros((len(self.suite.skills), n), dtype=np.int8)
            for s in range(len(self.suite.skills)):
                selected = [c for c in cases if c.family == s]
                for variant in range(5):
                    lib = list(self.suite.initial)
                    lib[s] = variant
                    table[s, variant] = self.suite.evaluate(tuple(lib), selected)
                    self.physical_calls += len(selected)
                fallback[s] = self.suite.evaluate(self.suite.initial, selected, disabled=s)
                self.physical_calls += len(selected)
            self.cache[split] = (table, fallback)
        return self.cache[split]


def _score(table, library, weights):
    return float(sum(weights[s] * mean(table[s, v]) for s, v in enumerate(library)))


def optimize(suite, bank, weights, policy, seed, cfg):
    train, fallback = bank.matrix('train')
    gate, _ = bank.matrix('gate')
    library = list(suite.initial)
    histories = [tuple(library)]
    events = []
    stale = None
    selection_rng = random.Random('selector-{}-{}'.format(seed, policy))
    permutation = list(range(len(library)))
    random.Random('order-{}'.format(seed)).shuffle(permutation)
    pool = candidate_pool(suite, seed, cfg.candidate_cap)
    for r in range(cfg.rounds):
        if policy == 'NO_EVO':
            histories.append(tuple(library))
            continue
        probe_rng = random.Random('probe-{}-{}'.format(seed, r))
        indices = [probe_rng.sample(range(cfg.n_per_family), cfg.probe_per_family)
                   for _ in library]
        gains, loo, failures = [], [], []
        for s, v in enumerate(library):
            current = train[s, v, indices[s]]
            gains.append({a: weights[s] * mean(train[s, a, indices[s]] - current)
                          for a in pool[s] if a != v})
            loo.append(weights[s] * mean(current - fallback[s, indices[s]]))
            failures.append(weights[s] * (1 - mean(current)))
        best = [max(g.values()) for g in gains]
        if stale is None:
            stale = best[:]
        if policy == 'RANDOM':
            skill = selection_rng.randrange(len(library))
        elif policy == 'ROUND_ROBIN':
            skill = permutation[r % len(library)]
        elif policy == 'STATIC_ORDER':
            ordered = sorted(permutation, key=lambda s: stale[s], reverse=True)
            skill = ordered[r % len(library)]
        else:
            scores = {'FREQUENCY': weights, 'FAILURE': failures,
                      'ABS_LOO': [abs(v) for v in loo],
                      'HARM_LOO': [-v for v in loo], 'STALE_GAIN': stale,
                      'GAIN': best}[policy]
            peak = max(scores)
            tied = [s for s, v in enumerate(scores) if abs(v - peak) < 1e-12]
            skill = selection_rng.choice(tied)
        peak = max(gains[skill].values())
        tied = [a for a, g in gains[skill].items() if abs(g - peak) < 1e-12]
        # Same within-skill editor and tie seed for all selectors.
        editor_rng = random.Random('editor-{}-{}-{}-{}'.format(seed, r, skill, library[skill]))
        variant = editor_rng.choice(tied)
        before = tuple(library)
        span = slice(r * cfg.gate_per_family, (r + 1) * cfg.gate_per_family)
        gate_gain = weights[skill] * mean(gate[skill, variant, span] - gate[skill, library[skill], span])
        accept = gate_gain > 1e-12
        if accept:
            library[skill] = variant
        # Count every logical query, including cache hits and rejected edits.
        probe_queries = len(library) * (cfg.candidate_cap + 1) * cfg.probe_per_family
        gate_queries = 2 * cfg.gate_per_family
        events.append(dict(seed=seed, policy=policy, round=r + 1, skill=skill,
                           from_variant=before[skill], to_variant=variant,
                           probe_gain=peak, gate_gain=gate_gain, accepted=int(accept),
                           candidate_proposals=len(library) * (cfg.candidate_cap - 1),
                           probe_queries=probe_queries, gate_queries=gate_queries,
                           attempts=1, before_library=before, after_library=tuple(library)))
        histories.append(tuple(library))
    return histories, events


def candidate_pool(suite, seed, cap):
    if not 2 <= cap <= 5:
        raise ValueError('candidate_cap must be between 2 and 5')
    rng = random.Random('candidate-pool-{}'.format(seed))
    return [tuple(sorted([v] + rng.sample([a for a in range(5) if a != v], cap - 1)))
            for v in suite.initial]


def run_world(seed, cfg):
    if cfg.rounds * cfg.gate_per_family > cfg.n_per_family:
        raise ValueError('Fresh gate budget exhausted: increase n_per_family')
    suite = build_suite(seed, cfg.n_per_family)
    bank = OutcomeBank(suite)
    rng = random.Random('weights-{}'.format(seed))
    raw = [rng.gammavariate(1.5, 1) for _ in suite.skills]
    weights = [x / sum(raw) for x in raw]
    manifest = dict(seed=seed, skills=suite.skills, weights=weights,
                    initial=suite.initial, candidate_pool=candidate_pool(suite, seed, cfg.candidate_cap), cases={})
    for split in ('train', 'gate', 'test_id', 'test_ood'):
        manifest['cases'][split] = [c.case_id for c in suite.cases(split)]
    frozen = {}
    events = []
    for policy in POLICIES:
        history, ev = optimize(suite, bank, weights, policy, seed, cfg)
        frozen[policy] = history
        events.extend(ev)
    assert set(bank.cache) <= {'train', 'gate'}
    test_id, _ = bank.matrix('test_id')
    test_ood, _ = bank.matrix('test_ood')
    rows = []
    for policy, history in frozen.items():
        init_id = test_id[np.arange(len(suite.skills)), suite.initial, :]
        init_ood = test_ood[np.arange(len(suite.skills)), suite.initial, :]
        for r, library in enumerate(history):
            id_out = test_id[np.arange(len(library)), library, :]
            ood_out = test_ood[np.arange(len(library)), library, :]
            prev = [ev for ev in events if ev['policy'] == policy and ev['round'] <= r]
            rows.append(dict(seed=seed, policy=policy, round=r,
                id_success=_score(test_id, library, weights),
                ood_success=_score(test_ood, library, weights),
                id_macro=mean(id_out), ood_macro=mean(ood_out),
                id_regression=float(sum(weights[s] * mean((init_id[s] == 1) & (id_out[s] == 0)) for s in range(len(library)))),
                ood_regression=float(sum(weights[s] * mean((init_ood[s] == 1) & (ood_out[s] == 0)) for s in range(len(library)))),
                attempts=len(prev), accepted=sum(ev['accepted'] for ev in prev),
                outcome_queries=sum(ev['probe_queries'] + ev['gate_queries'] for ev in prev),
                library=library))
    for ev in events:
        hypothetical = list(ev['before_library'])
        hypothetical[ev['skill']] = ev['to_variant']
        ev['id_candidate_gain'] = _score(test_id, hypothetical, weights) - _score(test_id, ev['before_library'], weights)
        ev['ood_candidate_gain'] = _score(test_ood, hypothetical, weights) - _score(test_ood, ev['before_library'], weights)
        ev['id_realized_gain'] = _score(test_id, ev['after_library'], weights) - _score(test_id, ev['before_library'], weights)
        ev['ood_realized_gain'] = _score(test_ood, ev['after_library'], weights) - _score(test_ood, ev['before_library'], weights)
    # Compare initial skill importance with the gain from replacement on held-out cases.
    train, fallback = bank.matrix('train')
    diagnostics = []
    for s, v in enumerate(suite.initial):
        importance = weights[s] * mean(train[s, v] - fallback[s])
        best_train = max(weights[s] * mean(train[s, a] - train[s, v]) for a in manifest['candidate_pool'][s] if a != v)
        best_test = max(weights[s] * mean(test_id[s, a] - test_id[s, v]) for a in manifest['candidate_pool'][s] if a != v)
        train_chosen = max((a for a in manifest['candidate_pool'][s] if a != v),
                           key=lambda a: (mean(train[s, a] - train[s, v]), -a))
        selected_test = weights[s] * mean(test_id[s, train_chosen] - test_id[s, v])
        diagnostics.append(dict(seed=seed, skill=s, presence_effect=importance,
            abs_presence=abs(importance), best_train_gain=best_train,
            best_test_gain=best_test, weight=weights[s],
            train_selected_variant=train_chosen, selected_test_gain=selected_test))
    manifest['physical_function_calls'] = bank.physical_calls
    return rows, events, diagnostics, manifest
