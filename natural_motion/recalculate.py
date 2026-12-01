"""Reconstruct the paper endpoints from per-reference scores and geometry."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from verify_replay import ARMS, compute, summarize

HERE = Path(__file__).resolve().parent
NATURAL = ('initial', 'expansion', 'replenish')


def read(path):
    return json.loads(path.read_bytes())


def weights(n, plan):
    return np.random.default_rng(plan['site_resampling_seed']).multinomial(
        n, np.full(n, 1/n), size=plan['n_draws'])


def paired_diff(diff, draws, exact=False):
    result = dict(n=len(diff), mean=float(np.mean(diff)),
                  ci95_pair_bootstrap=np.quantile(draws @ diff / len(diff), [.025, .975]).tolist(),
                  paired_difference_counts={str(v): int((diff == v).sum()) for v in range(-2, 3)})
    if exact:
        a, b = int((diff > 0).sum()), int((diff < 0).sum())
        result['exact_mcnemar_p'] = binomtest(a, a + b).pvalue if a + b else 1.
    return result


def qualifying(case, rule):
    return [p for p in case['heldout_patches'] if p['floor'] <= rule['floor_cap']
            and p['distance'] <= rule['distance_cap'] and p['gain'] >= 1.]


def sensitivity(raw_rows, rows, rule):
    """Use the identical INTERVAL action or the exact no-action endpoint."""
    by_key = {(r['id'], r['scale'], r['direction']): r for r in rows}
    tables = {str(r): {s: Counter() for s in ('0', '1', '2')} for r in range(1, 5)}
    for raw in raw_rows:
        for scale, directions in raw['conditions'].items():
            for direction, case in directions.items():
                outcomes = by_key[(raw['id'], scale, direction)]
                arms = outcomes['arms']
                fixed = arms['fixed']
                hits = qualifying(case, rule)
                regions = {p['region'] for p in hits}
                for num, groups in tables.items():
                    accepted = (any(fixed['action']) and len(hits) >= rule['support']
                                and len(regions) >= int(num))
                    endpoint = arms['fixed' if accepted else 'no_action']
                    if int(num) == rule['regions']:
                        assert endpoint == arms['heldout_jpeg'], raw['id']
                    primary_state = 'outside' if scale == '0' else 'within'
                    groups[scale].update({
                        'n': 1, 'executed': any(endpoint['action']),
                        'event': endpoint['state'] == primary_state,
                        'fixed_event': fixed['state'] == primary_state,
                        'kept_fixed_event': fixed['state'] == endpoint['state'] == primary_state,
                        'geometry_indeterminate': endpoint['state'] == 'indeterminate',
                        'residual_sum': endpoint['residual'],
                        'reversal': endpoint['strict_reversal'], 'tie': endpoint['new_tie'],
                        'eligible': outcomes['eligible'], 'uncertain_truth': outcomes['indeterminate'],
                    })
    for groups in tables.values():
        for cell in groups.values():
            cell['mean_residual'] = cell.pop('residual_sum') / cell['n']
    return tables


def mechanism(rows, rule):
    zero_failures = [r for r in rows if r['conditions']['0']['zero']['endpoints']['fixed']['state'] == 'outside']
    output = dict(n=len(rows), fixed_miscorrections=len(zero_failures),
                  miscorrections_near_plateau=sum(r['diagnostics']['near_plateau'] for r in zero_failures),
                  miscorrections_accepted_heldout=sum(
                      r['conditions']['0']['zero']['endpoints']['heldout_jpeg']['state'] == 'outside'
                      for r in zero_failures),
                  near_plateau_and_accepted_heldout=sum(
                      r['diagnostics']['near_plateau'] and
                      r['conditions']['0']['zero']['endpoints']['heldout_jpeg']['state'] == 'outside'
                      for r in zero_failures))
    for label, depth in [('fit', lambda d: d == 0), ('holdout', lambda d: d >= 1)]:
        blocks = [b for r in rows for b in r['diagnostics']['blocks'] if depth(b['depth'])]
        output[label] = dict(n=len(blocks), affected=sum(b['affected'] for b in blocks),
                             same_plateau=sum(b['wholly_single_plateau'] for b in blocks),
                             mean_affected_area_fraction=float(np.mean([b['affected_fraction'] for b in blocks])),
                             supports_candidate=sum(b['vote'] == 'proposal' for b in blocks),
                             supports_truth=sum(b['vote'] == 'truth' for b in blocks))
    support = Counter()
    for r in zero_failures:
        hits = qualifying(r['conditions']['0']['zero'], rule)
        lookup = {tuple(b['yx']): b for b in r['diagnostics']['blocks']}
        hit_blocks = [lookup[tuple(p['patch_yx_lr'])] for p in hits]
        assert all(b['accepts_holdout'] for b in hit_blocks)
        support.update({
            'qualifying_patches': len(hits),
            'patches_touching_motion': sum(b['affected'] for b in hit_blocks),
            'patches_wholly_single_plateau': sum(b['wholly_single_plateau'] for b in hit_blocks),
        })
    return output, support



def width_audit(batch, confirmation):
    """Reclassify every stored zero-shift action before forming paired effects."""
    plan = batch['plan']
    report = batch['report']
    assert len(plan['image_ids']) == 32 == len(set(plan['image_ids']))
    assert plan['injected_xy'] == plan['residual_budget_hr'] == [0, 0]
    tolerance = plan['tolerance_hr']
    rule = plan['rules']['heldout_jpeg']

    def summarize_width(rows):
        assert [row['id'] for row in rows] == plan['image_ids']
        draws = weights(len(rows), plan)
        flags, cells = {}, {}
        for state in plan['conditions']:
            counts = Counter()
            regions_grid = Counter()
            flags[state] = []
            for row in rows:
                entry = row['states'][state]
                endpoint = entry['fixed']
                hits = qualifying(entry, rule)
                regions = sorted({hit['region'] for hit in hits})
                assert entry['regions'] == regions and entry['n_qualifying'] == len(hits)
                selected = (any(endpoint['action']) and len(hits) >= rule['support']
                            and len(regions) >= rule['regions'])
                for label, action in [('fixed', endpoint['action']),
                                      ('heldout_jpeg', endpoint['action'] if selected else [0., 0.])]:
                    residual = max(abs(value) for value in action)
                    is_error = residual > tolerance
                    recorded = entry[label]
                    assert recorded['action'] == action
                    assert recorded['state'] == ('outside' if is_error else 'within')
                    assert all(recorded[key] == residual for key in ('lo_hr', 'hi_hr', 'nominal_hr'))
                    counts[label] += is_error
                is_error = endpoint['state'] == 'outside'
                flags[state].append(int(is_error))
                distance = entry['distance_to_plateau_hr']
                counts['near_platform'] += bool(is_error and distance is not None and distance <= tolerance)
                for k in range(1, 5):
                    regions_grid[str(k)] += bool(is_error and len(regions) >= k)
            cells[state] = dict(n=len(rows), fixed=counts['fixed'], heldout=counts['heldout_jpeg'],
                                near_platform=counts['near_platform'], region_sensitivity=dict(regions_grid))
        effects = {}
        for direction in ('same', 'opposite'):
            changes = np.subtract(flags[f'wide_{direction}'], flags[f'narrow_{direction}'])
            result = paired_diff(changes, draws, exact=True)
            effects[direction] = dict(mean=result['mean'], ci95=result['ci95_pair_bootstrap'],
                                      wide_only=int((changes > 0).sum()), narrow_only=int((changes < 0).sum()),
                                      p_exact_mcnemar=result['exact_mcnemar_p'])
        result = dict(cells=cells, paired_width_effects=effects)
        if confirmation:
            result['predeclared_criterion_met'] = all(
                effect['mean'] > 0 and effect['p_exact_mcnemar'] < .025 for effect in effects.values())
        return result

    if confirmation:
        result = summarize_width(batch['rows'])
        assert report['archival_agreement_cases'] == 20
    else:
        assert report['q40_replayed_conditions'] == 160
        result = {quality: summarize_width([row['qualities'][quality] for row in batch['rows']])
                  for quality in map(str, plan['qualities'])}
    assert result == report['result']
    return result

def audit(payload):
    models = payload['models']
    pairs = list(combinations(range(len(models)), 2))
    plan = payload['plan']
    rule = plan['rules']['heldout_jpeg']
    retained = {}
    div2k_groups = payload['div2k']['rows']
    div2k_report = payload['div2k']['report']
    n = div2k_report['n_images']
    image_ids = sorted(r['site'] for r in div2k_groups['static'])
    assert len(image_ids) == len(set(image_ids)) == n == 32
    draws = weights(n, plan)
    events, evidence = {}, {}
    for state, cases in div2k_groups.items():
        ordered = sorted(cases, key=lambda row: row['site'])
        assert [r['site'] for r in ordered] == image_ids
        calculated = [c for r in ordered for c in compute(r, models, pairs)]
        summarize(calculated, div2k_report['groups'][state], plan)
        events[state] = np.array([r['arms']['fixed']['state'] == 'outside'
                                  for r in calculated if r['scale'] == '0'], dtype=int)
        observed, evidence[state] = mechanism(ordered, rule)
        assert observed == div2k_report['mechanism'][state]
        retained[state] = sensitivity(ordered, calculated, rule)
    wide = events['wide_same'] - events['wide_opposite']
    narrow = events['narrow_same'] - events['narrow_opposite']
    frozen = {'wide_same_minus_opposite': paired_diff(wide, draws, exact=True),
              'narrow_same_minus_opposite': paired_diff(narrow, draws, exact=True),
              'width_by_agreement_interaction': paired_diff(wide-narrow, draws)}
    assert frozen == div2k_report['paired']
    posthoc = {d: paired_diff(events[f'wide_{d}'] - events[f'narrow_{d}'], draws, exact=True)
               for d in ('same', 'opposite')}
    assert sum(len(v) for v in div2k_groups.values()) * 9 == 1440

    natural, perimeter, crop = [], [], []
    raw_natural = []
    for label, batch in payload['natural']['batches'].items():
        raw = batch['rows']
        rows = [c for r in raw for c in compute(r, models, pairs)]
        summarize(rows, batch['report']['all_crops'], plan)
        representatives = [c for r in raw if r['representative'] for c in compute(r, models, pairs)]
        summarize(representatives, batch['report']['representative'], plan)
        if label in NATURAL:
            natural.extend(representatives)
            raw_natural.extend(r for r in raw if r['representative'])
        if label == 'perimeter':
            perimeter.extend(representatives)
        if label == 'crop_pressure':
            crop.extend(representatives)
    combined = payload['natural']['combined']
    summarize(natural, combined['representative'], plan)
    assert len(natural) == combined['n_conditions'] == 90
    assert len({c['site'] for c in natural}) == combined['n_sites'] == 10
    assert len(perimeter) == 9 and len(crop) == 27
    retained['natural'] = sensitivity(raw_natural, natural, rule)
    confirmed = payload['width_confirmation']
    jpeg = payload['jpeg_quality']
    assert not set(confirmed['plan']['image_ids']) & set(image_ids)
    assert confirmed['plan']['image_ids'] == jpeg['plan']['image_ids']
    assert [row['qualities']['40'] for row in jpeg['rows']] == confirmed['rows']
    for reference, replayed in zip(confirmed['rows'], jpeg['rows'], strict=True):
        source = {state: row['b_pixel_sha256'] for state, row in reference['states'].items()}
        assert all({state: row['b_pixel_sha256'] for state, row in version['states'].items()} == source
                   for version in replayed['qualities'].values())
    assert len(payload['natural']['batches']['caltech']['rows']) == 7
    return dict(frozen_div2k_contrasts=frozen, posthoc_width_contrasts=posthoc,
                posthoc_minimum_supporting_regions=retained, div2k_zero_failure_support=evidence,
                confirmed_width=width_audit(confirmed, confirmation=True),
                jpeg_quality=width_audit(jpeg, confirmation=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    manifest = read(HERE / 'SHA256.json')
    for filename, expected in manifest.items():
        assert sha256((HERE / filename).read_bytes()).hexdigest() == expected, filename
    result = audit(read(HERE / 'derived.json'))
    assert result == read(HERE / 'sensitivity.json')
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Verified 1,440 DIV2K conditions, 90 natural confirmation conditions, '
          'and the separately locked perimeter and crop replays.')
    print('Verified 160 independent width conditions, 480 quality conditions (including Q40 replay), '
          'and 63 Caltech conditions.')
    print('Recomputed frozen paired statistics and post-hoc holdout sensitivity.')


if __name__ == '__main__':
    main()

