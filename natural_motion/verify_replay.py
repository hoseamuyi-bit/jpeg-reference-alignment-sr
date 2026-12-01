"""Audit frozen natural-motion confirmation from recorded frames, actions and scores."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ARMS = ('fixed', 'magnitude', 'heldout_jpeg', 'robust_rigid', 'no_action', 'dct_point_perimeter')
BAND = .0005
SCORE_TOL = 1e-6


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return sha256_chunks(stream)


def sha256_chunks(stream):
    result = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        result.update(block)
    return result.hexdigest()


def check_files(files):
    for name, expected in files.items():
        assert digest(Path(name)) == expected, name


def event_indices(truth, order):
    strict = [i for i, expected in enumerate(truth) if expected in (-1, 1)]
    return [i for i in strict if order[i] == -truth[i]], [i for i in strict if order[i] == 0]


def compute(row, models, pairs, arms=ARMS):
    def gaps(reference):
        scores = [row['scores'][f"{row['sr_crop_sha256'][model]}:{reference}"] for model in models]
        return [scores[j] - scores[i] for i, j in pairs]

    ref_hashes = {r['hash'] for r in row['truth_maps']}
    assert row['truth_maps'][0]['xy'] == [0, 0]
    limits = [[min(gap), max(gap)] for gap in zip(*(gaps(ref) for ref in ref_hashes), strict=True)]
    assert limits == row['gap_ranges']
    truth = [1 if lo > BAND + 2*SCORE_TOL else -1 if hi < -BAND - 2*SCORE_TOL else
             0 if -BAND + 2*SCORE_TOL <= lo <= hi <= BAND - 2*SCORE_TOL else None for lo, hi in limits]
    assert truth == row['truth']
    budget = row['budget']
    assert len(budget) == 2 and all(0 <= bound <= .125 for bound in budget)
    eligible = sum(sign in (-1, 1) for sign in truth)
    for scale, conditions in row['conditions'].items():
        expected_shifts = ([[0, 0]] if scale == '0' else
                           [[0, -int(scale)], [0, int(scale)], [-int(scale), 0], [int(scale), 0]])
        assert sorted(c['injected'] for c in conditions.values()) == sorted(expected_shifts)
        for direction, case in conditions.items():
            outcomes = {}
            for arm in arms:
                action = case['endpoints'][arm]['action']
                error = [abs(a + shift) for a, shift in zip(action, case['injected'], strict=True)]
                residual = max(error)
                low = max(0., *(e - b for e, b in zip(error, budget, strict=True)))
                high = max(e + b for e, b in zip(error, budget, strict=True))
                state = 'within' if high <= .25 else 'outside' if low > .25 else 'indeterminate'
                endpoint = case['endpoints'][arm]
                assert [state, low, high, residual] == [endpoint[k] for k in ('state', 'lo_hr', 'hi_hr', 'nominal_hr')]
                order = [0 if abs(g) <= BAND else 1 if g > 0 else -1 for g in gaps(case['ref_crop_sha256'][arm])]
                assert order == case['orders'][arm]
                reversals, ties = event_indices(truth, order)
                event = case['events'][arm]
                assert eligible == event['eligible']
                assert reversals == event['reversal_pair_indices'] and len(reversals) == event['strict_reversal']
                assert ties == event['new_tie_pair_indices'] and len(ties) == event['new_tie']
                outcomes[arm] = dict(action=action, error_xy=error, state=state, residual=residual,
                                     low=low, high=high, strict_reversal=len(reversals), new_tie=len(ties))
            for arm in ('magnitude', 'heldout_jpeg'):
                assert outcomes[arm]['action'] in (outcomes['fixed']['action'], [0, 0])
            yield dict(id=row['id'], site=row['site'], scale=scale, direction=direction,
                       injected=case['injected'], eligible=eligible, indeterminate=truth.count(None),
                       stable_truth_ties=truth.count(0), arms=outcomes)


def summarize(rows, report, plan):
    sites = sorted({r['site'] for r in rows})
    weights = np.random.default_rng(plan['site_resampling_seed']).multinomial(
        len(sites), [1/len(sites)] * len(sites), size=plan['n_draws'])
    for scale, group in report.items():
        conditions = [r for r in rows if r['scale'] == scale]
        exposure = {'conditions': len(conditions), 'comparisons': 6*len(conditions)}
        for key in ('eligible', 'indeterminate', 'stable_truth_ties'):
            exposure[key] = sum(r[key] for r in conditions)
        assert exposure == group['exposure'] and group['n_sites'] == len(sites)
        primary = 'zero_miscorrection' if scale == '0' else 'recovery'
        state = 'outside' if scale == '0' else 'within'
        for arm in ARMS:
            counts = Counter()
            by_site = defaultdict(lambda: {site: [0, 0] for site in sites})
            numerator = 0.
            for r in conditions:
                before, after = r['arms']['fixed'], r['arms'][arm]
                current, baseline = after['state'] == state, before['state'] == state
                executed, had_action = any(after['action']), any(before['action'])
                if after['action'] == before['action']:
                    residual_status = 'same_action'
                elif after['low'] - before['high'] > 1e-9:
                    residual_status = 'worse'
                elif after['high'] - before['low'] < -1e-9:
                    residual_status = 'better'
                else:
                    residual_status = 'overlapping_bounds'
                counts.update({after['state']: 1, residual_status: 1, 'executed': executed,
                               'vetoed_fixed_action': had_action and not executed,
                               'fixed_recovery_denominator': scale != '0' and baseline,
                               'retained_fixed_recovery': scale != '0' and baseline and current,
                               'fixed_misfix_denominator': scale == '0' and baseline,
                               'intercepted_fixed_misfix': scale == '0' and baseline and not current,
                               'strict_reversal': after['strict_reversal'], 'new_tie': after['new_tie']})
                numerator += after['residual']
                metrics = {primary: (int(current)-int(baseline), 1),
                           'execution': (int(executed)-int(had_action), 1),
                           'residual_hr': (after['residual']-before['residual'], 1)}
                if baseline:
                    key = 'intercepted_fixed_misfix' if scale == '0' else 'retained_fixed_recovery'
                    metrics[key] = (int(not current if scale == '0' else current), 1)
                for key in ('strict_reversal', 'new_tie'):
                    metrics[key] = (after[key]-before[key], r['eligible'])
                    metrics['rigid.'+key] = (after[key]-r['arms']['robust_rigid'][key], r['eligible'])
                for key, (num, den) in metrics.items():
                    total = by_site[key][r['site']]
                    total[0] += num
                    total[1] += den
            expected = group['counts'][arm]
            assert all(expected.get(k, 0) == v for k, v in counts.items())
            assert all(counts[k] == v for k, v in expected.items() if isinstance(v, int))
            assert isclose(expected['mean_nominal_residual_hr'], numerator/len(conditions), abs_tol=1e-12)
            if scale == '0' and len(conditions) == len(sites):
                for key, k, n in (
                    ('certain_miscorrection_rate_ci95_exact', counts['outside'], len(sites)),
                    ('interception_ci95_exact', counts['intercepted_fixed_misfix'], counts['fixed_misfix_denominator']),
                ):
                    interval = ([float(beta.ppf(.025, k, n-k+1)) if k else 0.,
                                 float(beta.ppf(.975, k+1, n-k)) if k < n else 1.] if n else None)
                    assert expected[key] == interval
            for key, accum in by_site.items():
                rigid = key.startswith('rigid.')
                metric = key.split('.')[-1]
                section = 'rank_effects_vs_robust_rigid' if rigid else 'effects_vs_fixed'
                lookup = group[section][arm]
                values = np.array([accum[site] for site in sites])
                num, den = values.sum(axis=0)
                if den == 0:
                    assert metric not in lookup
                    continue
                stat = lookup[metric]
                assert isclose(stat['estimate'], num/den, abs_tol=1e-12)
                assert stat['sites_with_denominator'] == np.count_nonzero(values[:, 1])
                assert stat['sites_with_nonzero_numerator'] == np.count_nonzero(values[:, 0])
                boot = weights @ values
                valid = boot[:, 1] > 0
                interval = np.quantile(boot[valid, 0] / boot[valid, 1], [.025, .975])
                assert np.allclose(stat['ci95_site_bootstrap'], interval, atol=1e-12, rtol=0)


def audit(folder):
    cohort_path = folder/'cohort_lock.json'
    cohort = read(cohort_path)
    out = folder/'replay'
    stage = out/'run'
    plan_path = stage/'execution_lock.json'
    plan = read(plan_path)
    report_path = out/'analysis.json'
    report = read(report_path)
    lock = digest(plan_path)
    assert report['lock'] == lock and read(out/'run_cohort_lock.json') == cohort
    check_files(cohort['inputs'])
    check_files(plan['sources'])
    check_files(read(folder/'source_lock.json')['sha256'])
    inference = read(stage/'inference_index.json')
    assert inference['lock_sha256'] == digest(stage/'inference_lock.json')
    inputs = read(stage/'inputs.json')
    assert inputs['pilot_lock_sha256'] == lock
    records = {r['id']: r for r in inputs['records']}
    samples = {r['id']: r for r in cohort['scenes']}
    assert records.keys() == samples.keys() == report['case_sha256'].keys()
    models = report['models']
    assert set(models) == set(inference['output_sha256'])
    assert all(set(files) == {r['scene'] for r in records.values()} for files in inference['output_sha256'].values())
    pairs = list(combinations(range(len(models)), 2))
    assert [list(pair) for pair in pairs] == report['pair_indices']

    all_rows, representative_rows = [], []
    seen = set()
    for eid, source in samples.items():
        record = records[eid]
        assert source['verified'] and source['passes_repeated_crop_check']
        assert source['pts'][1] > source['pts'][0] and source['delta_ms'] > 0
        for key in ('receipt', 'preview'):
            assert digest(Path(source[key])) == source['receipt_sha' if key == 'receipt' else 'preview_sha256']
        for key in ('lr', 'hr', 'ref'):
            assert digest(Path(record[key])) == record[f'{key}_sha256']
        path = out/'cases'/f'{eid}.json'
        assert digest(path) == report['case_sha256'][eid]
        case = read(path)
        assert case['lock_sha256'] == lock
        check_files(case['inputs'])
        row = case['result']
        assert row['id'] == eid and row['site'] == source['site'] and row['budget'] == source['budget']
        assert row['representative'] == source['representative']
        assert row['lr_pixel_sha256'] == record['lr_pixel_sha256']
        for model in models:
            expected = inference['output_sha256'][model][record['scene']]
            assert digest(stage/'sr'/model/f"{record['scene']}.png") == expected == row['sr_file_sha256'][model]
        results = list(compute(row, models, pairs))
        assert len(results) == 9
        all_rows.extend(results)
        if row['representative']:
            assert row['site'] not in seen
            seen.add(row['site'])
            representative_rows.extend(results)
    assert len(seen) == cohort['n_sites'] == report['n_sites']
    assert len(samples) == cohort['n_crops'] == report['n_crops']
    summarize(all_rows, report['all_crops'], plan)
    summarize(representative_rows, report['representative'], plan)
    print(f"Verified {len(samples)} crops, {len(seen)} sites, {len(all_rows)} conditions, "
          f"{len(samples)*len(models)} SR outputs, interval classification, SHAFE events and paired intervals.")
    return all_rows


if __name__ == '__main__':
    audit(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE)

