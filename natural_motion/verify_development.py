"""Refit the CLIC rules and verify all held-out decisions and development statistics."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LEVELS = ('native', 'deformed', 'diameter_480', 'diameter_576', 'diameter_768')
TOLERANCE = .25
SEED = 20261130
N_FOLDS = 5
N_DRAWS = 20000


def read(path):
    return json.loads(path.read_bytes())


def trial_key(row):
    return tuple(row[key] for key in ('scene', 'level', 'direction'))


def joined():
    actions = read(HERE / 'clic_actions.json')
    source = read(HERE / 'clic_refusal_ring_evidence.json')
    expected = read(HERE / 'clic_development.json')
    assert sha256((HERE / 'clic_refusal_ring_evidence.json').read_bytes()).hexdigest() == (
        expected['sources']['work/clic_refusal_ring_evidence.json'])
    serialized = json.dumps(source['rows'], sort_keys=True, separators=(',', ':'), allow_nan=False)
    assert sha256(serialized.encode()).hexdigest() == source['rows_sha256']
    evidence = {trial_key(row): row for row in source['rows']}
    assert len(actions) == len(source['rows']) == len(evidence) == 2500
    assert set(Counter(row['scene'] for row in actions).values()) == {25}
    assert len({row['scene'] for row in actions}) == 100
    rows = []
    for row in actions:
        record = evidence.pop(trial_key(row))
        action = np.array(row['action'])
        shift = np.array(row['shift'])
        assert (row['direction'] == 'zero') == (not shift.any())
        assert row['executed'] == record['executed']
        assert row['executed'] or not action.any()
        residual = float(np.max(np.abs(action + shift)))
        assert np.isclose(residual, row['residual'], atol=1e-9, rtol=0)
        assert np.max(np.abs(shift)) == row['before']
        assert bool(shift.any() and row['executed'] and residual <= TOLERANCE) == (
            row['recovered']) == record['recovered']
        assert len(record['evidence']) == row['heldout_blocks']
        rows.append(dict(row, evidence=record['evidence'], residual=residual))
    assert not evidence
    return rows, expected


def legacy_accept(evidence, rule):
    assert rule['depth'] == 'ring' and rule['mode'] == 'pooled'
    ring = [p for p in evidence if p['depth'] == 1]
    cap = rule['agreement_hr_linf']
    support = [p for p in ring if p['distance'] <= cap and p['gain'] >= 1.]
    conflicts = sum(p['gain'] <= -1. or (p['distance'] > cap and p['excess'] >= 1.) for p in ring)
    return (len(support) >= rule['min_supporting_patches']
            and len({p['region'] for p in support}) >= rule['min_supporting_regions']
            and conflicts <= rule['conflicts_per_support'] * len(support))


def accept(row, rule):
    if not row['executed'] or rule['family'] == 'no_action':
        return False
    family = rule['family']
    if family == 'fixed':
        return True
    if family == 'old_spatial':
        return legacy_accept(row['evidence'], rule['rule'])
    if family == 'magnitude':
        return max(map(abs, row['action'])) >= rule['min_norm']
    assert family == 'heldout_jpeg'
    matches = [p for p in row['evidence'] if p['floor'] <= rule['floor_cap']
               and p['distance'] <= rule['distance_cap'] and p['gain'] >= 1.]
    regions = {p['region'] for p in matches}
    return len(matches) >= rule['support'] and len(regions) >= rule['regions']


def candidates():
    magnitude = [dict(family='magnitude', min_norm=n) for n in (.375, .5, .75, 1., 1.25, 1.5, 1.75, 2.)]
    spatial = [dict(family='heldout_jpeg', floor_cap=f, distance_cap=d, support=n, regions=r)
               for f, d, n, r in product((.5, 1., 2., 4., 8., 16., 32., 64.), (.5, 1., 1.5), (1, 2, 3, 4), (1, 2))
               if n >= r]
    return magnitude + spatial


def select(family, indices, rules, matrix, zero_wide, correct, level, stop_cost):
    grid = np.flatnonzero([r['family'] == family for r in rules])
    c = correct & indices
    w = zero_wide & indices
    # Preserve the earlier CLIC pooled and per-diameter retention floors.
    pooled = matrix[:, c].sum(axis=1) / c.sum()
    per_level = [(matrix[:, c & (level == name)].sum(axis=1) / np.count_nonzero(c & (level == name)))
                 for name in LEVELS[:-1]]
    viable = [i for i in grid if pooled[i] >= .90 and min(x[i] for x in per_level) >= .80]
    if not viable:
        return None
    wrong = matrix[:, w].sum(axis=1)
    total_cost = (~matrix[:, indices]) @ stop_cost[indices]
    return int(min(viable, key=lambda i: (wrong[i], total_cost[i], -pooled[i], i)))


def folds(rows):
    categories = defaultdict(set)
    for row in rows:
        categories[row['category']].add(row['scene'])
    rng = np.random.default_rng(SEED)
    assignments = {}
    for sites in categories.values():
        ordered = rng.permutation(sorted(sites))
        assignments.update((scene, i % N_FOLDS) for i, scene in enumerate(ordered))
    return assignments


def bootstrap(rows):
    scenes = sorted({r['scene'] for r in rows})
    sites = {s: i for i, s in enumerate(scenes)}
    categories = {r['scene']: r['category'] for r in rows}
    weights = np.zeros((N_DRAWS, len(scenes)), dtype=np.int16)
    rng = np.random.default_rng(SEED + 1)
    for category in sorted(set(categories.values())):
        keep = [sites[s] for s in scenes if categories[s] == category]
        weights[:, keep] = rng.multinomial(len(keep), [1 / len(keep)] * len(keep), size=N_DRAWS)
    return weights, np.array([sites[r['scene']] for r in rows])


def statistics(rows, accepted, weights, sites):
    level = np.array([r['level'] for r in rows])
    zero = np.array([r['direction'] == 'zero' for r in rows])
    residual, before = (np.array([r[k] for r in rows]) for k in ('residual', 'before'))
    executed = np.array([r['executed'] for r in rows])
    correct = np.array([r['recovered'] for r in rows])
    # A veto changes the global residual by the negative of the original correction's gain.
    difference = np.where(accepted, 0., before - residual)
    rejected = executed & ~accepted

    def ci(numerator, denominator):
        n = weights @ np.bincount(sites, weights=numerator, minlength=weights.shape[1])
        d = weights @ np.bincount(sites, weights=denominator, minlength=weights.shape[1])
        return np.quantile(n[d > 0] / d[d > 0], [.025, .975]).tolist() if (d > 0).any() else None

    def counts(mask):
        first_zero = mask & zero
        nonzero = mask & ~zero
        false = first_zero & executed & (residual > TOLERANCE)
        qualified = mask & correct
        change = difference[nonzero]
        useful = nonzero & rejected & (difference > 1e-9)
        harmful = nonzero & rejected & (difference < -1e-9)
        return dict(cases=int(mask.sum()), zero_cases=int(first_zero.sum()),
                    nonzero_cases=int(nonzero.sum()), executions=int((mask & accepted).sum()),
                    zero_any_execution_before=int((first_zero & executed).sum()),
                    zero_any_execution_after=int((first_zero & accepted).sum()),
                    zero_outside_before=int(false.sum()), zero_outside_after=int((false & accepted).sum()),
                    zero_outside_delta_ci=ci(-(false & ~accepted).astype(int), first_zero),
                    correct_before=int(qualified.sum()), correct_after=int((qualified & accepted).sum()),
                    correct_retained_ci=ci(qualified & accepted, qualified),
                    rejected_useful_outside=int((useful & ~correct).sum()),
                    rejected_useful_outside_gain_hr=float(difference[useful & ~correct].sum()),
                    rejected_correct_gain_hr=float(difference[useful & correct].sum()),
                    rejected_worsening=int(harmful.sum()), avoided_worsening_hr=float(-difference[harmful].sum()),
                    nonzero_worsening_delta_hr=float(change.mean()),
                    nonzero_worsening_delta_ci_hr=ci(np.where(nonzero, difference, 0.), nonzero))

    return {name: counts(level == name) for name in LEVELS} | {
        'all': counts(np.ones(len(level), bool)), 'narrower': counts(level != LEVELS[-1])}


def verify():
    rows, expected = joined()
    legacy = read(HERE / 'clic_legacy_rule.json')
    rules = [dict(family='fixed'), dict(family='no_action'),
             dict(family='old_spatial', rule=legacy), *candidates()]
    matrix = np.array([[accept(row, rule) for row in rows] for rule in rules], bool)
    levels = np.array([r['level'] for r in rows])
    correct = np.array([r['recovered'] for r in rows])
    zero_wide = np.array([r['direction'] == 'zero' and r['level'] == LEVELS[-1]
                          and r['executed'] and r['residual'] > TOLERANCE for r in rows])
    stop_cost = np.array([r['before'] - r['residual'] if r['direction'] != 'zero' else 0.
                          for r in rows])
    assignment = folds(rows)
    assert assignment == expected['folds']
    by_fold = np.array([assignment[r['scene']] for r in rows])
    training = [by_fold != fold for fold in range(N_FOLDS)] + [np.ones(len(rows), bool)]
    accepted = {rule['family']: matrix[i] for i, rule in enumerate(rules[:3])}
    selection = {}
    for family in ('magnitude', 'heldout_jpeg'):
        selected = [select(family, mask, rules, matrix, zero_wide, correct, levels, stop_cost)
                    for mask in training]
        indices = [i if i is not None else 0 for i in selected]
        trial_rules = [rules[i] for i in indices]
        selection[family] = dict(folds=trial_rules[:-1], full=trial_rules[-1],
                                 qualified=[i is not None for i in selected])
        accepted[family] = matrix[np.take(indices, by_fold), np.arange(len(rows))]
    assert selection == expected['selection']
    for i, row in enumerate(rows):
        assert {arm: bool(flags[i]) for arm, flags in accepted.items()} == row['oof_accepted'], trial_key(row)
    weights, sites = bootstrap(rows)
    results = {arm: statistics(rows, flags, weights, sites) for arm, flags in accepted.items()}
    for arm, groups in results.items():
        for group, endpoints in groups.items():
            target = expected['results'][arm][group]
            assert endpoints.keys() == target.keys()
            for key, value in endpoints.items():
                if isinstance(value, (float, list)):
                    np.testing.assert_allclose(value, target[key], rtol=0., atol=1e-12,
                                               err_msg=f'{arm}/{group}/{key}')
                else:
                    assert value == target[key], (arm, group, key)
    print('Verified 2,500 CLIC trials, five fold refits, final thresholds and paired development statistics.')
    return dict(folds=assignment, selection=selection, results=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    manifest = read(HERE / 'SHA256.json')
    for name in ('clic_actions.json', 'clic_development.json', 'clic_refusal_ring_evidence.json',
                 'clic_legacy_rule.json', 'verify_development.py'):
        assert sha256((HERE / name).read_bytes()).hexdigest() == manifest[name], name
    result = verify()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
