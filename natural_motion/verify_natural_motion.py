"""Verify the endpoints reported in the TCSVT natural-motion supplement."""
import json
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np

from recalculate import mechanism, sensitivity, width_audit
from verify_replay import compute, digest, read, summarize

HERE = Path(__file__).resolve().parent
VIDEO_BATCHES = ('initial', 'expansion', 'replenish')


def verify():
    for name, expected in read(HERE / 'SHA256.json').items():
        assert digest(HERE / name) == expected, name
    data = read(HERE / 'derived.json')
    models = data['models']
    pairs = list(combinations(range(len(models)), 2))
    plan = data['plan']
    rule = plan['rules']['heldout_jpeg']
    magnitude = plan['rules']['magnitude']['min_norm']
    archive = read(HERE / 'provenance.json')
    video = []
    natural = {}
    for name, batch in data['natural']['batches'].items():
        rows = [case for row in batch['rows'] for case in compute(row, models, pairs)]
        assert all(row['representative'] for row in batch['rows'])
        assert {row['id'] for row in batch['rows']} == set(archive['natural'][name]['frame_receipts'])
        summarize(rows, batch['report']['representative'], plan)
        sensitivity(batch['rows'], rows, rule)
        for row in rows:
            arms = row['arms']
            use_action = max(map(abs, arms['fixed']['action'])) >= magnitude
            assert arms['magnitude'] == arms['fixed' if use_action else 'no_action']
        if name in VIDEO_BATCHES:
            video.extend(rows)
        natural[name] = batch['report']['representative']

    combined = data['natural']['combined']['representative']
    summarize(video, combined, plan)
    assert len(video) == 90 and len({row['site'] for row in video}) == 10
    assert sum(cell['exposure']['conditions'] for cell in natural['caltech'].values()) == 63
    for report, checks in ((combined, (220, 23, 1, 36, 4)), (natural['caltech'], (156, 15, 0, 28, 8))):
        pairs_n, baseline, rigid, recovered, added = checks
        assert report['2']['exposure']['eligible'] == pairs_n
        assert [report['2']['counts'][arm]['strict_reversal']
                for arm in ('no_action', 'robust_rigid', 'fixed')] == [baseline, rigid, 0]
        for arm in ('magnitude', 'heldout_jpeg'):
            assert report['1']['counts'][arm]['fixed_recovery_denominator'] == recovered
        assert report['1']['counts']['heldout_jpeg']['retained_fixed_recovery'] == recovered
        assert report['1']['counts']['magnitude']['retained_fixed_recovery'] == 0
        assert (report['1']['counts']['magnitude']['strict_reversal'] -
                report['1']['counts']['fixed']['strict_reversal']) == added
        assert report['0']['counts']['fixed'].get('outside', 0) == 0

    wide_errors, supporting = 0, np.zeros(3, dtype=int)
    first_batch = data['div2k']
    expected = first_batch['report']
    image_ids = {row['site'] for row in first_batch['rows']['static']}
    assert len(image_ids) == 32
    total_conditions = 0
    for state, raw in first_batch['rows'].items():
        assert len(raw) == 32 and {row['site'] for row in raw} == image_ids
        rows = [case for row in raw for case in compute(row, models, pairs)]
        total_conditions += len(rows)
        summarize(rows, expected['groups'][state], plan)
        sensitivity(raw, rows, rule)
        result, support = mechanism(raw, rule)
        assert result == expected['mechanism'][state]
        if state.startswith('wide_'):
            wide_errors += result['miscorrections_accepted_heldout']
            supporting += [support[key] for key in ('qualifying_patches', 'patches_touching_motion',
                                                     'patches_wholly_single_plateau')]
    assert total_conditions == 1440
    assert wide_errors == 61 and supporting.tolist() == [640, 640, 455]

    confirmation = data['width_confirmation']
    assert image_ids.isdisjoint(confirmation['plan']['image_ids'])
    width = width_audit(confirmation, confirmation=True)
    assert all(effect['mean'] == .8125 for effect in width['paired_width_effects'].values())
    assert sum(width['cells'][state]['heldout'] for state in ('wide_same', 'wide_opposite')) == 58
    return dict(video=combined, additional_natural=natural, first_div2k=expected, width_confirmation=width)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = verify()
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print('Verified 90 primary-video, 63 camera-trap, 36 additional diagnostic, and 1,600 DIV2K conditions.')

