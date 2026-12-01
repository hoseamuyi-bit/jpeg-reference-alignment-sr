"""Render the supplement's crop-external tables from the verified CPU recount."""

import argparse
import json
from pathlib import Path


ARMS = {'fixed': 'Fixed INTERVAL', 'exterior_relative': 'Relative',
        'exterior_support_only': 'Support', 'exterior_conflict_only': 'Conflict',
        'dct_point_perimeter': 'Point', 'robust_rigid': 'Rigid', 'heldout_jpeg': 'Held-out JPEG',
        'magnitude': 'Magnitude', 'no_action': 'Zero action'}


def percent_ci(bounds, signed=False):
    fmt = '+.2f' if signed else '.2f'
    return '$[' + ', '.join(format(100 * x, fmt) for x in bounds) + ']$'


def table(key, title, spec, headers, rows, note):
    lines = [r'\begin{supplementtable}', r'\centering\footnotesize',
             r'\caption{' + title + '}', r'\label{tab:exterior-' + key + '}',
             r'\begin{tabular}{@{}' + spec + r'@{}}',
             r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    for row in rows:
        if row is None:
            lines.append(r'\addlinespace')
        else:
            lines.append(' & '.join(str(x) for x in row) + r' \\')
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}',
                              r'\tabnote{' + note + '}', r'\end{supplementtable}', ''])


def render(result):
    retro = result['retrospective']
    strata = {'independent_pooled': 'Locked natural sites', 'recrops': 'Diagnostic recrops',
              'archive': 'Archive crops', 'newer_ab': 'Exploratory crops'}
    rows = []
    for key, cohort in strata.items():
        if rows:
            rows.append(None)
        for scale in (0, 1, 2):
            name = f'{key}|{scale}'
            if name not in retro['strata']:
                continue
            d = retro['strata'][name]
            endpoint = 'definite_misfix' if scale == 0 else 'definite_recovery'
            summaries = []
            for arm in ('fixed', 'relative', 'background', 'conflict_only'):
                c = d['counts'][arm]
                summaries.append(f"{c[endpoint]}/{c['indeterminate']}/{c['vetoes']}")
            rows.append((cohort, scale, d['clusters'], d['conditions'], *summaries))
    yield 'retrospective', table('retrospective', 'Retrospective geometry and cancellations.',
        'lrrrrrrr', ['Stratum', 'HR px', 'Groups', 'Trials', 'Fixed', 'Relative', 'Support', 'Conflict'], rows,
        r'Each method cell gives the number of definite miscorrections (zero injection) or recoveries (nonzero injection), followed by indeterminate endpoints and cancellations. '
        r'The relative rule canceled two definite miscorrections in 360 zero-injection trials and preserved the fixed action in all 1,524 nonzero trials. The independent maximum-axis residual improves by '
        + '/'.join(['--'.join(f'{x:.3f}' for x in item['residual_reduction_hr'])
                    for item in sorted(retro['vetoes'], key=lambda item: item['key'][0])])
        + r' HR pixels on the Shibuya street and basketball crops, respectively. All six strict pairs per crop retain their order. The archive includes intervals within strata, resampled by source group or site.')

    rows = []
    for key, d in retro['scored_changes'].items():
        cohort, scale = key.split('|')
        name = {'archive': 'Archive', 'newer_ab': 'Exploratory'}[cohort]
        counts = [f"{d[f'{arm}/strict_reversal']}/{d[f'{arm}/new_tie']}"
                  for arm in ('fixed', 'heldout_jpeg', 'background', 'conflict_only')]
        rows.append((name, scale, d['conditions'], d['eligible'], d['indeterminate'],
                     d['stable_truth_ties'], *counts))
    yield 'changes', table('changes', 'Retrospective score audit for changed actions.', 'lrrrrrrrrr',
        ['Stratum', 'HR px', 'Trials', 'Strict', 'Uncertain', 'Target ties', 'Fixed', 'JPEG', 'Support', 'Conflict'], rows,
        'Entries for the four scoring arms are strict reversals/new ties. The relative rule uses the fixed action in every nonzero trial and adds no ranking errors in the scored zero trial. '
        'These 133 rescored trials are a subset of the census. The basketball recrop uses previously archived scores.')

    prospective = result['prospective']
    rows = []
    for p in prospective:
        s, intake = p['scene'], p['screening']
        rows.append((s['source_scene'].capitalize().replace('-', ' '),
                     f"{intake['downloaded']}/{intake['reviews']}/1", f"{s['a']}/{s['b']}", f"{s['delta_ms']:.2f}",
                     '(' + ','.join(map(str, s['crop'])) + ')',
                     '/'.join(f'{x:.4f}' for x in s['budget']), '/'.join(f'{x:.4f}' for x in s['residual'])))
    yield 'screen', table('screen', 'Prospective screening and independent background geometry.',
        'lrrrrrr', ['Source', 'Scan', 'A/B', 'Time (ms)', 'Crop', 'Budget', 'Residual'], rows,
        'Scan gives downloaded entries, visually reviewed crops, and admitted sites. Time is the frame interval from the H.264 stream timestamps. Crop entries are the corner coordinates. '
        'Budget and nontranslation residual are reported per axis in HR pixels.')

    rows = []
    for arm, label in ARMS.items():
        counts = []
        for scale in ('0', '1', '2'):
            group = [site['scales'][scale]['arms'][arm] for site in prospective]
            value = lambda k: sum(d.get(k, 0) for d in group)
            endpoint = value('outside' if scale == '0' else 'within')
            counts.append(f"{value('executed')}/{endpoint}/{value('indeterminate')}")
        reversals = sum(site['scales'][scale]['arms'][arm]['strict_reversal']
                        for site in prospective for scale in ('0', '1', '2'))
        ties = sum(site['scales'][scale]['arms'][arm]['new_tie']
                   for site in prospective for scale in ('0', '1', '2'))
        rows.append((label, *counts, f'{reversals}/{ties}'))
    yield 'prospective', table('prospective', 'Prospective geometry and pairwise SHAFE outcomes.', 'lrrrr',
        ['Action', '0 px (2 trials)', '1 px (8 trials)', '2 px (8 trials)', 'Reversals/ties (108 pairs)'], rows,
        'The geometry columns count executed actions, definite miscorrections at zero or definite recoveries at nonzero shifts, and indeterminate endpoints. '
        'Each site contributes 54 eligible pairs across shifts. Fixed INTERVAL makes no definite zero-injection miscorrection, and all three exterior rules keep the 16 definite recoveries.')

    intervention = result['intervention']
    views = {'observed': 'Observed', 'withheld_exterior': 'Withheld', 'opposing_exterior': 'Opposing'}
    rows = []
    for scale, block in intervention['full'].items():
        exposure = block['exposure']
        for view, label in views.items():
            by_arm = block['views'][view]
            arms = ('relative',) if scale == '0' else ('relative', 'support', 'conflict')
            if scale == '0':
                assert all(d == by_arm['relative'] for d in by_arm.values())
            for arm in arms:
                d = by_arm[arm]
                retained = f"{d['retained_fixed_target']}/{exposure['fixed_target']}" if scale != '0' else '--'
                delta = f"{100*d['geometry_delta']/exposure['conditions']:+.2f}" if scale != '0' else '--'
                ci = percent_ci(d['geometry_delta_rate_site_ci95']) if scale != '0' else '--'
                rows.append((scale, label, arm.capitalize() if scale != '0' else 'All',
                             f"{d['available']}/{exposure['conditions']}", d['vetoes'], retained, d['definitely_worse'],
                             f"{d['reversals']}/{d['new_ties']}", delta, ci))
        if scale != '2':
            rows.append(None)
    yield 'intervention', table('intervention', 'Exterior intervention on 20 sites with fixed in-crop actions.',
        'rllrrrrrrl', ['HR px', 'Evidence', 'Rule', 'Available', 'Canceled', 'Retained', 'Worsened',
                       'R/T', r'$\Delta$ (pp)', r'95\% CI'], rows,
        'Retained uses definite fixed recoveries as the denominator. Worsened counts cancellations that increase the independent residual throughout its geometry box. R/T counts reversals/new ties among '
        '112 strict pairs at zero and 448 at each nonzero scale. The corresponding numbers of uncertain pairs are 7, 28 and 28, and stable target ties are 1, 4 and 4. '
        r'$\Delta$ uses all 80 trials at each nonzero scale and is relative to the observed view of the same rule. Confidence intervals resample sites.')

    rows = []
    for scale, groups in intervention['quadrants'].items():
        for q, d in groups.items():
            rows.append((scale, q, f"{100*d['median_masked_exterior_fraction']:.2f}" + r'\%',
                         f"{d['unavailable']}/{d['variants']}", f"{d['lost']}/{d['definite_fixed']}",
                         percent_ci(d['loss_rate_site_ci95']), f"{d['reversal_delta']}/{d['new_ties_delta']}", d['strict']))
    yield 'quadrants', table('quadrants', 'Relative-rule sensitivity to the extent of opposing exterior motion.',
        'rrrrrlrr', ['HR px', 'Quadrants', 'Area', 'Unavailable', 'Lost', r'95\% CI (pp)', 'R/T', 'Strict'], rows,
        'Area is the median fraction of the guarded union replaced. R/T gives net added reversals/new ties relative to observed evidence. Counts cover all placements of the given number of quadrants. '
        'Resampling preserves placements and directions within each site.')

    rows = []
    shifts = {'observed': r'$t$', 'half_along': r'$t/2$', 'zero': r'$0$',
              'opposite_one': r'$-t/2$', 'perpendicular_cw': r'$90^\circ$ clockwise',
              'perpendicular_ccw': r'$90^\circ$ counterclockwise'}
    for key, label in shifts.items():
        d = intervention['directions'][key]
        rows.append((label, d['vetoes'], f"{d['lost']}/{d['fixed_recoveries']}",
                     percent_ci(d['lost_rate_ci95']), f"{d['reversal_delta']}/{d['tie_delta']}"))
    yield 'directions', table('directions', 'Relative-rule direction sensitivity with two-pixel injection.',
        'lrrlr', ['Absolute exterior shift', 'Canceled', 'Lost', r'95\% CI (pp)', 'R/T'], rows,
        'R/T gives net added reversals/new ties relative to observed evidence among 448 strict pairs. The confidence intervals resample sites and retain all directions within site.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recount', type=Path)
    parser.add_argument('table_directory', type=Path)
    args = parser.parse_args()
    result = json.loads(args.recount.read_text(encoding='utf-8'))
    args.table_directory.mkdir(parents=True, exist_ok=True)
    for key, tex in render(result):
        (args.table_directory / f'supp_exterior_{key}.tex').write_text(tex, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()

