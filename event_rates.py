"""Event counting routines from the frozen translation analysis."""

from collections import Counter

import numpy as np


ENDPOINTS = ("candidate_event", "executed_event")


def rate(events, requests):
    output = dict(count=int(events.sum()), n=events.size)
    requests.append((output, events.sum(axis=1), events.shape[1], True))
    return output


def summarize_rows(rows, events, shifted, requests):
    flat = [row for group in rows for row in group]
    cand, executed = (events[key] for key in ENDPOINTS)
    if np.any(executed > cand):
        raise ValueError('The common gate changed a candidate action or introduced an event')
    q = [.05, .50, .90, .95]
    eligible_errors = [r['candidate_residual_hr'] for r in flat if r['eligible']]
    return dict(
        **{name: rate(values, requests) for name, values in events.items()},
        fit_status=dict(Counter(r['fit_status'] for r in flat)),
        decision_reasons=dict(Counter(r['reason'] for r in flat)),
        candidate_residual_hr_p05_p50_p90_p95=np.quantile(
            [r['candidate_residual_hr'] for r in flat], q).tolist(),
        eligible_candidate_residual_hr_p05_p50_p90_p95=(np.quantile(eligible_errors, q).tolist()
                                                      if eligible_errors else None),
        action_residual_hr_p05_p50_p90_p95=np.quantile([r['residual_hr'] for r in flat], q).tolist(),
        correct_candidates_rejected=int((cand - executed).sum()) if shifted else 0,
        false_corrections_blocked=int((cand - executed).sum()) if not shifted else 0,
        wrong_shift_actions_executed=int((events['executed'] - executed).sum()) if shifted else 0,
    )
