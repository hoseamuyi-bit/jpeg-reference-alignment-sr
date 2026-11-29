"""Paired, stratified inference for the frozen UGC and CLIC studies."""

from itertools import product

import numpy as np

from event_rates import rate, summarize_rows


GEOMETRY_EVENTS = ('candidate_event', 'executed_event', 'eligible', 'executed')
RANKING_EVENTS = ('strict_reversals', 'new_ties', 'reversals_or_new_ties', 'ties')
CONTRASTS = ('primary_pair', 'sampler_pair', 'historical_pair')


def cases(design):
    directions = tuple(design['inputs']['directions_xy'])
    for background, labels in product(design['inputs']['backgrounds'], (('zero',), directions)):
        yield f'{background}_{"shift" if labels == directions else "0"}', background, labels


def source_unit(settings):
    return {"source_video": "video", "source_image": "image"}[settings["unit"]]


def intervals(requests, records, settings):
    """Use the same multiplicity vector for each endpoint and each arm."""
    unit = source_unit(settings)
    strata = np.asarray([row['category'] for row in records])
    n = len(records)
    draws = np.empty((settings['draws'], n), dtype=np.float64)
    rng = np.random.default_rng(settings['bootstrap_seed'])
    for category in sorted(set(strata)):
        indices = np.flatnonzero(strata == category)
        size = len(indices)
        draws[:, indices] = rng.multinomial(size, np.full(size, 1 / size), size=len(draws))
    denominators = np.asarray([size * n for _, _, size, _ in requests])
    counts = np.column_stack([values for _, values, _, _ in requests])
    ci = np.quantile((draws @ counts) * (100. / denominators), [.025, .975], axis=0).T
    bound = -100. * np.expm1(np.log(.025) / n)
    for i, (result, values, size, absolute) in enumerate(requests):
        limits, method = ci[i].tolist(), f'category_stratified_{unit}_bootstrap'
        if not values.any():
            limits = [0. if absolute else -bound, bound]
            method = f'exact_{unit}_event_bound' if absolute else f'exact_{unit}_difference_bound'
        elif absolute and (values == size).all():
            limits, method = [100. - bound, 100.], f'exact_{unit}_failure_bound'
        result.update(estimate_pp=100. * int(values.sum()) / int(denominators[i]),
                      ci95_pp=limits, ci_method=method,
                      **{f'n_source_{unit}s': n, f'trials_per_{unit}': size})
        if not absolute:
            result.update({f'positive_{unit}_effects': int((values > 0).sum()),
                           f'negative_{unit}_effects': int((values < 0).sum())})


def paired(first, second, requests):
    both = first & second
    counts = first.sum(axis=1) - second.sum(axis=1)
    result = dict(first_only=int((first - both).sum()), second_only=int((second - both).sum()),
                  both=int(both.sum()), neither=int((1 - (first | second)).sum()))
    requests.append((result, counts, first.shape[1], False))
    return result


def geometry_checks(groups, design, pair):
    effect = {case: group['contrasts'][pair]['executed_event'] for case, group in groups.items()}
    limits = design['required']
    minimum = (limits['deformed_shift']['minimum_estimate_pp'] if pair == 'primary_pair'
               else design['sampler_minimum_mixed_pp'])
    checks = {
        'deformed_shift': (effect['deformed_shift']['estimate_pp'] >= minimum
                           and effect['deformed_shift']['ci95_pp'][0]
                           > limits['deformed_shift']['ci_lower_strictly_above_pp']),
        'native_shift': effect['native_shift']['ci95_pp'][0] > limits['native_shift']['ci_lower_strictly_above_pp'],
        **{case: effect[case]['ci95_pp'][1] < limits[case]['ci_upper_strictly_below_pp']
           for case in ('native_0', 'deformed_0')},
    }
    return dict(checks=checks, all_passed=all(checks.values()))


def analyze_geometry(rows, records, design):
    geometry = design['geometry']
    indexed = {(r['scene'], r['background'], r['direction'], r['arm']): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate geometry decision')
    groups, requests = {}, []
    for case, background, labels in cases(design):
        shifted = labels != ('zero',)
        arms, flags, losses = {}, {}, {}
        for arm in geometry['arms']:
            by_video = [[indexed[r['scene'], background, label, arm] for label in labels] for r in records]
            events = {event: np.asarray([[item[event] for item in video] for video in by_video], dtype=np.int8)
                      for event in GEOMETRY_EVENTS}
            flags[arm] = events
            arms[arm] = summarize_rows(by_video, events, shifted, requests)
            if shifted:
                eligible = int(events['eligible'].sum())
                correct = int(events['candidate_event'].sum())
                recovered = int(events['executed_event'].sum())
                losses[arm] = dict(n=events['eligible'].size, fit_unavailable=events['eligible'].size - eligible,
                                   valid_candidate_wrong=eligible - correct,
                                   correct_candidate_rejected=correct - recovered, recovered=recovered)
        contrasts = {}
        for name in CONTRASTS:
            first, second = geometry[name]
            contrasts[name] = {event: paired(flags[first][event], flags[second][event], requests)
                               for event in GEOMETRY_EVENTS[:2]}
        groups[case] = dict(arms=arms, contrasts=contrasts, recovery_losses=losses)
    intervals(requests, records, design['statistics'])
    return dict(geometry=groups, contrasts={name: geometry[name] for name in CONTRASTS},
                acceptance={pair: geometry_checks(groups, geometry, pair)
                            for pair in ('primary_pair', 'sampler_pair')})


def ranking_checks(contrast, primary, geometry_passed):
    reversal, union = contrast['strict_reversals'], contrast['reversals_or_new_ties']
    checks = dict(reversal_estimate=reversal['estimate_pp'] <= primary['reversal_estimate_at_most_pp'],
                  reversal_ci_upper=reversal['ci95_pp'][1] < primary['reversal_ci_upper_below_pp'],
                  reversal_or_new_tie_ci_upper=union['ci95_pp'][1] <= primary['union_ci_upper_at_most_pp'])
    return dict(checks=checks, all_ranking_passed=all(checks.values()), all_geometry_passed=geometry_passed,
                confirmatory=geometry_passed and all(checks.values()))


def analyze_ranking(results, records, design, pair_names, geometry_passed):
    ranking = design['ranking']
    actions, metrics = ranking['actions'], ranking['metrics']
    groups, requests = {}, []
    for case, background, labels in cases(design):
        orders = np.asarray([[item['conditions'][f'{background}/{label}']['orders'] for label in labels]
                             for item in results], dtype=np.int8)
        if (orders.shape != (len(records), len(labels), len(actions), len(pair_names), len(metrics))
                or not np.isin(orders, (-1, 0, 1)).all()):
            raise ValueError(f'{case}: malformed model orders')
        groups[case] = {}
        for m, metric in enumerate(metrics):
            rates, flags = {}, {}
            oracle = orders[:, :, actions.index('oracle'), :, m]
            for index, action in enumerate(actions):
                order = orders[:, :, index, :, m]
                reversal = oracle * order == -1
                tie = order == 0
                new_tie = tie & (oracle != 0)
                flags[action] = {event: values.reshape(len(records), -1).astype(np.int8)
                                 for event, values in zip(RANKING_EVENTS, (reversal, new_tie,
                                                                          reversal | new_tie, tie), strict=True)}
                rates[action] = {event: rate(values, requests) for event, values in flags[action].items()}
            contrasts = {}
            for name in CONTRASTS:
                first, second = design['geometry'][name]
                contrasts[name] = {event: paired(flags[first][event], flags[second][event], requests)
                                   for event in RANKING_EVENTS}
            groups[case][metric] = dict(actions=rates, contrasts=contrasts,
                                        n_model_pairs=len(records) * len(labels) * len(pair_names))
    intervals(requests, records, design['statistics'])
    primary = ranking['primary']
    contrast = groups[primary['case']][primary['metric']]['contrasts']['primary_pair']
    unit = source_unit(design['statistics'])
    return {f'n_source_{unit}s': len(records), 'model_pairs': list(pair_names), 'ranking': groups,
            'primary_comparison': contrast, 'acceptance': ranking_checks(contrast, primary, geometry_passed)}
