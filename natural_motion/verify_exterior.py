"""Verify crop-exterior decisions, geometry, and SHAFE events on the CPU."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from verify_replay import BAND, SCORE_TOL, compute, digest, event_indices, read


HERE = Path(__file__).resolve().parent
STATIC = "static_background"
EPSILON = 1e-9
TOLERANCE = 0.25
NATURAL = ("video", "perimeter_video", "camera_traps")
PROSPECTIVE = ("exterior_validation", "exterior_followup")


class Archive:
    def __init__(self, root):
        self.root = root
        inventory = read(root / "inventory.json")
        self.files = inventory["files"]
        self.scores = inventory["scores"]
        for name, hashes in self.files.items():
            assert digest(root / name) == hashes["bundled_sha256"], name

    def read(self, name, original=None):
        name = Path(name).as_posix()
        if original is not None:
            assert self.files[name]["original_sha256"] == original, name
        return read(self.root / name)

    def stage(self, name):
        return self.read(f"{STATIC}/{name}/analysis.json")


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        for left, right in zip(actual, expected, strict=True):
            compare(left, right)
    elif isinstance(expected, float):
        near(actual, expected)
    else:
        assert actual == expected, (actual, expected)


def residual_bounds(residual, width):
    radius = np.abs(residual)
    return [max(0., float((radius - width).max())), float((radius + width).max())]


def endpoint(action, injected, budget):
    residual = np.add(action, injected)
    low, high = residual_bounds(residual, budget)
    state = "within" if high <= TOLERANCE else "outside" if low > TOLERANCE else "indeterminate"
    return dict(action=action, state=state, lo_hr=low, hi_hr=high, nominal_hr=float(np.abs(residual).max()))


def choices(action, evidence):
    absolute, relative = "no_fixed_proposal", "no_fixed_proposal"
    residual, delta = None, None
    if any(action):
        absolute, relative = "no_independent_evidence", "no_independent_evidence"
        if evidence["status"] == "available":
            displacement = np.asarray(evidence["observed_displacement_xy"])
            width = np.asarray(evidence["uncertainty_proxy_xy"])
            assert np.isfinite(displacement).all() and (np.isfinite(width) & (width >= 0)).all()
            corrected = displacement + action
            residual = residual_bounds(corrected, width)
            lo, hi = residual
            absolute = "supported" if hi <= TOLERANCE else "conflict" if lo > TOLERANCE else "borderline"
            delta = common_box_delta(corrected, displacement, width)
            relative = "original_better" if delta[1] < -EPSILON else (
                "proposal_better" if delta[0] > EPSILON else "unresolved"
            )
    sources = {
        "relative": "no_action" if relative == "original_better" else "fixed",
        "conflict": "no_action" if absolute in ("no_fixed_proposal", "conflict") else "fixed",
        "support": "fixed" if absolute == "supported" else "no_action",
    }
    return sources, dict(absolute=absolute, absolute_proxy_hr=residual, relative=relative, relative_proxy_delta_hr=delta)


def disjoint(box, other):
    x, y, u, v = box
    a, b, c, d = other
    return u <= a or c <= x or v <= b or d <= y


def check_evidence(signal, pad, protected):
    seen = []
    for tile in signal["selected"]:
        x, y, u, v = tile["box"]
        support = (x-pad, y-pad, u+pad, v+pad)
        assert all(disjoint(support, box) for box in [*protected, *seen])
        seen.append(support)
    if signal["status"] == "available":
        tiles = [signal["selected"][i] for i in signal["consensus_indices"]]
        disp = np.asarray([tile["phase_xy"] for tile in tiles])
        median = np.median(disp, axis=0)
        proxy = np.abs(disp - median).max(axis=0) + np.asarray([tile["uncertainty_xy"] for tile in tiles]).max(axis=0)
        near(median, signal["observed_displacement_xy"])
        near(proxy, signal["uncertainty_proxy_xy"])


def retrospective(archive):
    index = archive.read(f"{STATIC}/index.json")
    rule = archive.read(f"{STATIC}/protocol.json", index["protocol"])["rule"]
    geometry = archive.read(f"{STATIC}/relative_residual/geometry.json")
    protocol = archive.read(f"{STATIC}/relative_residual/protocol.json", geometry["protocol_sha256"])
    assert protocol["numerical_guard"] == EPSILON
    margin = rule["lr_context_margin"]
    pad = rule["sampling_guard"] + rule["source_shift_margin"]
    groups, cases, records = defaultdict(list), {}, []
    for entry in index["cases"]:
        row = archive.read(f"{STATIC}/cases/{entry['file']}", entry["sha256"])["result"]
        budget = np.asarray(row["geometry_budget_xy"])
        assert len(budget) == 2 and (0 <= budget).all() and (budget <= .125).all()
        x, y, u, v = row["crop"]
        protected = [(x-margin, y-margin, u+margin, v+margin), *row["truth_control_masks"]]
        for signal in row["evidence"].values():
            check_evidence(signal, pad, protected)
        for condition in row["conditions"]:
            scale, direction, injected = (condition[k] for k in ("scale", "direction", "injection"))
            key = row["cohort"], row["id"], scale, direction
            assert key not in cases
            cases[key] = condition
            signal = row["evidence"][condition["evidence_key"]]
            endpoints = condition["endpoints"]
            for action in endpoints.values():
                compare(endpoint(action["action"], injected, budget), action)
            fixed, zero = endpoints["fixed"], endpoints["no_action"]
            assert not any(zero["action"])
            sources, proxy = choices(fixed["action"], signal)
            assert endpoints["background"] == endpoints[sources["support"]]
            assert endpoints["conflict_only"] == endpoints[sources["conflict"]]
            compare(proxy["absolute"], condition["verdict"])
            compare(proxy["absolute_proxy_hr"], condition["proxy_residual_hr"])
            delta = common_box_delta(np.add(fixed["action"], injected), np.asarray(injected), budget)
            status = "worse" if delta[0] > EPSILON else "better" if delta[1] < -EPSILON else "overlap"
            if not any(fixed["action"]):
                status = "same_action"
            veto = sources["relative"] == "no_action"
            record = dict(cohort=row["cohort"], id=row["id"], site=row["site"], video_group=row["video_group"],
                          scale=scale, direction=direction, injection=injected, evidence_status=signal["status"],
                          absolute_verdict=proxy["absolute"], relative_verdict=proxy["relative"],
                          proxy_delta_hr=proxy["relative_proxy_delta_hr"], independent_delta_if_veto_hr=delta,
                          independent_delta_status_if_veto=status, relative_veto=veto,
                          endpoints={**endpoints, "relative": endpoints[sources["relative"]]})
            records.append(record)
            groups[row["cohort"], scale].append(record)
            if row["cohort"] in NATURAL:
                groups["independent_pooled", scale].append(record)
    assert len(index["cases"]) == geometry["cases"] == 360 and len(records) == geometry["conditions"] == 1884
    compare(records, geometry["records"])
    conf = protocol["bootstrap"]
    strata = {"|".join(k): geometry_report(v, conf["seed"], conf["draws"]) for k, v in sorted(groups.items())}
    compare(strata, geometry["strata"])
    vetoes = [r for r in records if r["relative_veto"]]
    assert all(r["scale"] == "0" and r["independent_delta_status_if_veto"] == "better" for r in vetoes)
    return cases, vetoes, strata


def events_from_order(truth, order):
    reversals, ties = event_indices(truth, order)
    return dict(eligible=sum(t in (-1, 1) for t in truth), strict_reversal=len(reversals), new_tie=len(ties),
                reversal_pair_indices=reversals, new_tie_pair_indices=ties)


def changed_scores(archive, geometry, vetoes, scored):
    folder = f"{STATIC}/action_change_ranking"
    report = archive.read(f"{folder}/analysis.json")
    lock = archive.read(f"{folder}/lock.json", report["lock_sha256"])
    models, band = lock["settings"]["models"], lock["settings"]["tie_bands"]["SHAFE"]
    pairs = list(combinations(models, 2))
    counts, results = defaultdict(Counter), {}
    for name, expected in report["records"].items():
        wrapper = archive.read(f"{folder}/{name}", expected)
        row = wrapper["result"]
        truth_file = row["truth_file"]
        cert = archive.read(truth_file, wrapper["inputs"][truth_file])["result"]
        assert cert["models"] == models and cert["budget_xy"] == row["geometry_budget_xy"]
        refs = {m["pixel_sha256"] for m in cert["maps"]}
        assert len(refs) == cert["unique_crops"] and cert["max_nominal_replay_error"] <= SCORE_TOL
        sr = row["sr_crop_sha256"]
        truth = []
        margin = 2*SCORE_TOL
        for (left, right), stored in zip(pairs, cert["gap_ranges"], strict=True):
            scores = cert["scores"]
            gaps = [scores[f"{sr[right]}:{ref}"] - scores[f"{sr[left]}:{ref}"] for ref in refs]
            lo, hi = min(gaps), max(gaps)
            near([lo, hi], stored)
            truth.append(1 if lo > band+margin else -1 if hi < -band-margin else
                         0 if -band+margin <= lo <= hi <= band-margin else None)
        assert truth == row["truth"] == cert["certified"]
        for case in row["conditions"]:
            key = row["cohort"], row["id"], case["scale"], case["direction"]
            g = geometry[key]
            assert case["injection"] == g["injection"] and case["frame_sha256"] == g["frame_sha256"]
            count = counts[row["cohort"], case["scale"]]
            count.update(conditions=1, eligible=sum(t in (-1, 1) for t in truth),
                         indeterminate=truth.count(None), stable_truth_ties=truth.count(0))
            assert set(case["ref_crop_sha256"]) == set(lock["arms"])
            for arm, ref in case["ref_crop_sha256"].items():
                assert case["actions"][arm] == g["endpoints"][arm]["action"]
                scores = case["scores"][ref]
                order = [int(scores[b]-scores[a] > band) - int(scores[b]-scores[a] < -band) for a, b in pairs]
                assert order == case["orders"][arm]
                event = events_from_order(truth, order)
                event["reversal_or_new_tie"] = event["strict_reversal"] + event["new_tie"]
                compare(event, case["events"][arm])
                count[f"{arm}/strict_reversal"] += event["strict_reversal"]
                count[f"{arm}/new_tie"] += event["new_tie"]
            assert key not in results
            results[key] = (truth, case)
    for (cohort, scale), count in counts.items():
        expected = report["strata"][cohort][scale]
        for metric in ("conditions", "eligible", "indeterminate", "stable_truth_ties"):
            assert count[metric] == expected["exposure"][metric]
        for arm in lock["arms"]:
            for metric in ("strict_reversal", "new_tie"):
                assert count[f"{arm}/{metric}"] == expected["counts"][arm][metric]
    assert len(results) == report["total_selected"] == 133
    relative = archive.read(f"{STATIC}/relative_residual/ranking.json")
    assert not relative["missing_conditions"]
    pairs_audited = []
    expected_vetoes = {tuple(c["key"]): c for c in relative["comparisons"]}
    assert len(vetoes) == len(expected_vetoes)
    for rec in vetoes:
        key = tuple(rec[k] for k in ("cohort", "id", "scale", "direction"))
        if key in results:
            truth, case = results[key]
            fixed = case["events"]["fixed"]
            rejected = [case["events"][a] for a in lock["arms"] if not any(case["actions"][a])]
            original, = {json.dumps(e, sort_keys=True) for e in rejected}
            original = json.loads(original)
        else:
            row, _ = scored[key[1]]
            truth = row["truth"]
            case = row["conditions"][key[2]][key[3]]
            fixed, original = (case["events"][k] for k in ("fixed", "no_action"))
            assert case["endpoints"]["fixed"] == rec["endpoints"]["fixed"]
        expected = expected_vetoes[key]
        compare([truth, fixed, original], [expected[k] for k in ("truth", "fixed", "relative")])
        pairs_audited.append(dict(key=list(key), strict=fixed["eligible"], fixed=fixed, relative=original,
                                  residual_reduction_hr=[-v for v in reversed(rec["independent_delta_if_veto_hr"])]))
    return {"|".join(k): dict(v) for k, v in counts.items()}, pairs_audited


def read_scores(archive):
    sources = {}
    first = archive.read(f"independent_confirmation/{PROSPECTIVE[0]}/replay/analysis.json")
    models, pairs = first["models"], first["pair_indices"]
    for case_id, name in archive.scores.items():
        row = archive.read(name)["result"]
        assert row["id"] == case_id
        arms = tuple(next(iter(row["conditions"]["0"].values()))["endpoints"])
        computed = list(compute(row, models, pairs, arms))
        sources[case_id] = (row, computed)
    return sources


def prospective(archive, scored):
    results = []
    for folder in PROSPECTIVE:
        stage = f"independent_confirmation/{folder}"
        pixel = archive.read(f"{stage}/replay/pixel_verification.json")
        cohort = archive.read(f"{stage}/cohort_lock.json", pixel["cohort_lock_sha256"])
        for name in ("source_lock.json", "visual_candidates.json", "visual_decisions.json", "screening_ledger.json"):
            path = f"{stage}/{name}"
            archive.read(path, cohort["inputs"][path])
        ledger = archive.read(f"{stage}/screening_ledger.json")
        archive.read(f"{stage}/source_lock.json", ledger["lock_sha256"])
        report = archive.read(f"{stage}/replay/analysis.json")
        archive.read(f"{stage}/replay/run/execution_lock.json", report["lock"])
        assert report["lock"] == pixel["execution_lock_sha256"]
        scene, = cohort["scenes"]
        sid = scene["id"]
        assert archive.files[archive.scores[sid]]["original_sha256"] == report["case_sha256"][sid]
        archive.read(scene["receipt"], scene["receipt_sha"])
        assert pixel["results"][sid]["case_sha256"] == report["case_sha256"][sid]
        geo = archive.read(f"{stage}/replay/cases/{sid}.geometry.json")["result"]
        row, computed = scored[sid]
        assert geo["id"] == sid and geo["budget"] == row["budget"] == scene["budget"]
        controls = geo["exterior_controls"]
        assert controls["receipt_sha256"] == scene["receipt_sha"] and controls["stream_sha256"] == scene["stream_sha256"]
        protected = [controls["context_box"], *controls["truth_masks"]]
        assert all(disjoint(box, mask) for box in controls["candidate_guarded_boxes"] for mask in protected)
        scales = defaultdict(list)
        for case in computed:
            scale, direction = case["scale"], case["direction"]
            saved = geo["conditions"][scale][direction]
            assert saved["endpoints"] == row["conditions"][scale][direction]["endpoints"]
            assert saved["frame_sha256"] == row["conditions"][scale][direction]["frame_sha256"]
            ext = saved["exterior"]
            sources, proxy = choices(saved["endpoints"]["fixed"]["action"], ext["evidence"])
            for arm, target in (("exterior_relative", "relative"), ("exterior_conflict_only", "conflict"),
                                ("exterior_support_only", "support")):
                assert saved["endpoints"][arm] == saved["endpoints"][sources[target]]
            compare([proxy["relative"], proxy["relative_proxy_delta_hr"], proxy["absolute"], proxy["absolute_proxy_hr"]],
                    [ext[k] for k in ("relative_reason", "original_minus_proposal_proxy_hr",
                                     "absolute_reason", "proposal_residual_proxy_hr")])
            scales[scale].append(case)
        summary = {}
        for scale, cases in scales.items():
            counts = {k: sum(c[k] for c in cases) for k in ("eligible", "indeterminate", "stable_truth_ties")}
            exposure = dict(conditions=len(cases), comparisons=6*len(cases), **counts)
            expected = report["representative"][scale]
            compare(exposure, expected["exposure"])
            arms = {}
            for arm in cases[0]["arms"]:
                outcomes = [c["arms"][arm] for c in cases]
                totals = Counter(o["state"] for o in outcomes)
                totals.update(executed=sum(any(o["action"]) for o in outcomes),
                              strict_reversal=sum(o["strict_reversal"] for o in outcomes),
                              new_tie=sum(o["new_tie"] for o in outcomes))
                for key in ("within", "outside", "indeterminate", "executed", "strict_reversal", "new_tie"):
                    assert totals[key] == expected["counts"][arm].get(key, 0)
                arms[arm] = dict(totals)
            summary[scale] = dict(exposure=exposure, arms=arms)
        results.append(dict(scene=scene, screening={key: ledger[key] for key in (
            "new_releases", "downloaded", "reviews", "qualified_before_manual_review")},
            pixel=pixel["results"][sid], scales=summary))
    return results

def check_full(row, score, rule):
    assert row["truth"] == score["truth"] and row["budget"] == score["budget"] and row["id"] == score["id"]
    protected, guarded = row["protected"], row["guarded_candidates"]
    assert all(disjoint(box, mask) for box in guarded for mask in protected)
    pad = rule["sampling_guard"] + rule["source_shift_margin"]
    zero, = [c for c in row["conditions"] if c["scale"] == "0"]
    cases = {}
    for c in row["conditions"]:
        key = c["scale"], c["direction"]
        source = score["conditions"][key[0]][key[1]]
        injected = source["injected"]
        assert c["injection"] == injected and c["frame_sha256"] == source["frame_sha256"]
        for arm in ("fixed", "no_action"):
            assert c["reference_hashes"][arm] == source["ref_crop_sha256"][arm]
            assert c[arm] == source["endpoints"][arm] and c[f"{arm}_events"] == source["events"][arm]
        assert 0 <= c["altered_pixels"] <= c["allowed_pixels"]
        if not any(injected):
            assert c["altered_pixels"] == 0
        views = c["views"]
        assert views["opposing_exterior"]["evidence"] == zero["views"]["observed"]["evidence"]
        assert not views["withheld_exterior"]["evidence"]["selected"]
        for signal in views.values():
            check_evidence(signal["evidence"], pad, protected)
            choices_by_arm, proxy = choices(c["fixed"]["action"], signal["evidence"])
            compare(proxy, signal["proxy"])
            for arm, k in choices_by_arm.items():
                outcome = signal["outcomes"][arm]
                assert outcome["source"] == k and outcome["geometry"] == c[k]
                assert outcome["events"] == source["events"][k]
                delta = common_box_delta(np.add(injected, c["fixed"]["action"]), np.add(injected, c[k]["action"]),
                                         np.asarray(row["budget"]))
                near(delta, outcome["delta_hr"])
        cases[key] = c
    assert len(cases) == 9
    return cases


def check_quadrants(row, score, full, placements):
    assert row["truth"] == score["truth"]
    for c in row["cases"]:
        key = c["scale"], c["direction"]
        condition = score["conditions"][key[0]][key[1]]
        base = full[key]
        for arm in ("fixed", "no_action"):
            assert c[arm] == base[arm]
        assert c["fixed_events"] == base["fixed_events"] and c["injection"] == base["injection"]
        delta = common_box_delta(np.add(c["injection"], c["fixed"]["action"]), np.asarray(c["injection"]),
                                 np.asarray(score["budget"]))
        near(delta, c["true_residual_delta_if_veto"])
        assert {tuple(v["quadrants"]) for v in c["variants"]} == placements
        assert len(c["variants"]) == len(placements)
        for variant in c["variants"]:
            assert 0 <= variant["allowed_pixel_fraction"] <= 1
            signal = dict(status=variant["consensus"], observed_displacement_xy=variant["displacement"],
                          uncertainty_proxy_xy=variant["uncertainty"])
            source = choices(c["fixed"]["action"], signal)[0]["relative"]
            assert variant["action_source"] == source
            assert variant["events"] == condition["events"][source]
            assert variant["residual_worse"] == (source == "no_action" and delta[0] > EPSILON)


def check_directions(row, score, full, names, pad, protected):
    assert row["truth"] == score["truth"] and row["sr_crop_sha256"] == score["sr_crop_sha256"]
    assert row["cases"].keys() == score["conditions"]["2"].keys()
    for direction, c in row["cases"].items():
        key = "2", direction
        condition = score["conditions"]["2"][direction]
        base = full[key]
        for arm in ("fixed", "no_action"):
            assert c[arm] == base[arm]
        assert c["frame_sha256"] == base["frame_sha256"] and c["reference_hashes"] == base["reference_hashes"]
        assert c["fixed_events"] == base["fixed_events"] and c["injected"] == base["injection"]
        t = c["injected"]
        x, y = t
        offsets = (t, [x//2, y//2], [0, 0], [-x//2, -y//2], [-y, x], [y, -x])
        delta = common_box_delta(np.add(t, c["fixed"]["action"]), np.asarray(t), np.asarray(score["budget"]))
        near(delta, c["truth_delta_if_veto"])
        for name, offset in zip(names, offsets, strict=True):
            variant = c["views"][name]
            assert variant["offset"] == offset
            evidence = variant["evidence"]
            check_evidence(evidence, pad, protected)
            decisions, proxy = choices(c["fixed"]["action"], evidence)
            source = decisions["relative"]
            compare(variant["proxy"], proxy)
            assert variant["endpoint"] == source
            assert variant["score_reference_sha256"] == condition["ref_crop_sha256"][source]
            assert variant["events"] == condition["events"][source]
            if name in ("observed", "zero"):
                anchor = "observed" if name == "observed" else "opposing_exterior"
                assert evidence == base["views"][anchor]["evidence"]


def interventions(archive, scored):
    full_stage, q_stage, d_stage = ("exterior_motion_intervention", "exterior_quadrant_sensitivity",
                                   "exterior_direction_sensitivity")
    full, quad, direction = (archive.stage(name) for name in (full_stage, q_stage, d_stage))
    full_plan = archive.read(f"{STATIC}/{full_stage}/protocol.json", full["lock_sha256"])
    q_plan = archive.read(f"{STATIC}/{q_stage}/protocol.json", quad["protocol_sha256"])
    d_plan = archive.read(f"{STATIC}/{d_stage}/protocol.json", direction["protocol_sha256"])
    ids = [c["id"] for c in full_plan["cases"]]
    assert ids == q_plan["sites"] == d_plan["sites"]
    assert len(ids) == len({c["site"] for c in full_plan["cases"]}) == full["sites"] == quad["sites"] == direction["sites"] == 20
    rule = archive.read(f"{STATIC}/protocol.json")["rule"]
    pad = rule["sampling_guard"] + rule["source_shift_margin"]
    placements = {tuple(v) for v in q_plan["variants"]}
    full_rows, quad_rows, dir_rows = [], [], []
    for case in full_plan["cases"]:
        sid = case["id"]
        name = f"{sid}.json"
        full_row = archive.read(f"{STATIC}/{full_stage}/{name}", full["files"][name])
        q_row = archive.read(f"{STATIC}/{q_stage}/{name}", quad["cases"][sid])
        d_row = archive.read(f"{STATIC}/{d_stage}/{name}", direction["files"][sid])
        score_name = archive.scores[sid]
        assert archive.files[score_name]["original_sha256"] == full_plan["inputs"][score_name]
        score, _ = scored[sid]
        assert full_row["site"] == q_row["site"] == d_row["site"] == score["site"] == case["site"]
        assert full_row["crop"] == case["crop"]
        base = check_full(full_row, score, rule)
        check_quadrants(q_row, score, base, placements)
        check_directions(d_row, score, base, d_plan["views"], pad, full_row["protected"])
        full_rows.append(full_row)
        quad_rows.append(q_row)
        dir_rows.append(d_row)
    uncertainty = full_plan["preregistered_analysis"]["uncertainty"]
    f = full_report(full_rows, uncertainty["site_bootstrap_seed"], uncertainty["draws"])
    q = quadrant_report(quad_rows, q_plan["statistics"]["seed"], q_plan["statistics"]["draws"])
    d = direction_report(dir_rows, d_plan["bootstrap"]["seed"], d_plan["bootstrap"]["draws"], d_plan["views"])
    compare(f, full["strata"])
    compare(q, quad["strata"])
    compare(d, direction["views"])
    return dict(sites=len(ids), full=f, quadrants=q, directions=d)


def common_box_delta(fixed, veto, budget):
    """Extrema of two max-norm residuals evaluated at the same unknown shift."""
    # Each norm is the maximum of four affine functions. Overlay the break
    # lines of both maxima with the box. The difference is affine in each cell.
    normals = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    lines = [(normal, bound) for normal, bound in zip(normals, np.repeat(budget, 2), strict=True)]
    for residual in (fixed, veto):
        for a, b in combinations(normals, 2):
            normal = a - b
            lines.append((normal, -normal @ residual))
    vertices = []
    for (a, c), (b, d) in combinations(lines, 2):
        det = a[0] * b[1] - a[1] * b[0]
        if det == 0.:
            continue
        p = np.array([(c*b[1] - a[1]*d)/det, (a[0]*d - c*b[0])/det])
        if (np.abs(p) <= budget + 1e-12).all():
            vertices.append(np.clip(p, -budget, budget))
    p = np.asarray(vertices)
    delta = np.abs(veto + p).max(axis=1) - np.abs(fixed + p).max(axis=1)
    return [float(delta.min()), float(delta.max())]


def geometry_report(records, seed, draws):
    counts, veto_types, omitted_absolute = defaultdict(Counter), Counter(), Counter()
    site_effects = defaultdict(lambda: np.zeros(4))
    for record in records:
        arms = record["endpoints"]
        fixed = arms["fixed"]
        zero = record["scale"] == "0"
        target = "outside" if zero else "within"
        bad_or_good = ("definite_misfix" if zero else "definite_recovery")
        fixed_execute = bool(any(fixed["action"]))
        fixed_state = fixed["state"]
        truth_sign = record["independent_delta_status_if_veto"]
        for name, arm in arms.items():
            execute = bool(any(arm["action"]))
            veto = fixed_execute and not execute
            counts[name].update({bad_or_good: int(arm["state"] == target), "executed": int(execute),
                                 "indeterminate": int(arm["state"] == "indeterminate"),
                                 "nominal_hr": arm["nominal_hr"], "vetoes": int(veto)})
            if veto:
                veto_types[name, truth_sign, fixed_state] += 1
            if name in ("background", "conflict_only") and veto and not record["relative_veto"]:
                omitted_absolute[name, truth_sign, fixed_state] += 1
        relative = arms["relative"]
        cluster = record["video_group"] if record["cohort"] in ("archive", "newer_ab") else record["site"]
        site_effects[cluster] += (1, int(relative["state"] == target) - int(fixed_state == target),
                                  relative["nominal_hr"] - fixed["nominal_hr"], int(record["relative_veto"]))
    for values in counts.values():
        values["mean_nominal_hr"] = values.pop("nominal_hr") / len(records)
    stats = np.stack([site_effects[k] for k in sorted(site_effects)])
    rng = np.random.default_rng(seed)
    sampled = stats[rng.integers(len(stats), size=(draws, len(stats)))].sum(axis=1)
    total = stats.sum(axis=0)
    labels = (bad_or_good, "mean_nominal_hr", "veto_rate")
    return dict(
        conditions=len(records), clusters=len(stats), counts=counts,
        decisions=Counter(r["relative_verdict"] for r in records),
        vetoes_by_independent_truth={"|".join(key): n for key, n in sorted(veto_types.items())},
        absolute_vetoes_not_made_by_relative={"|".join(key): n for key, n in sorted(omitted_absolute.items())},
        effects_vs_fixed={
            label: dict(estimate=float(total[i]/total[0]),
                        ci95_cluster_percentile=np.quantile(sampled[:, i]/sampled[:, 0], [.025, .975]).tolist(),
                        clusters_with_effect=int(np.count_nonzero(stats[:, i])))
            for i, label in enumerate(labels, start=1)
        },
    )


def full_report(rows, seed, draws):
    stats = {}
    for scale in ("0", "1", "2"):
        selected = [[c for c in row["conditions"] if c["scale"] == scale] for row in rows]
        target = "outside" if scale == "0" else "within"
        exposure = dict(conditions=sum(map(len, selected)),
                        strict=sum(len(c)*sum(t in (-1, 1) for t in r["truth"]) for c, r in zip(selected, rows)),
                        indeterminate=sum(len(c)*r["truth"].count(None) for c, r in zip(selected, rows)),
                        fixed_target=sum(c["fixed"]["state"] == target for cs in selected for c in cs))
        scale_stats = dict(exposure=exposure, views={})
        for view in ("observed", "opposing_exterior", "withheld_exterior"):
            group = scale_stats["views"][view] = {}
            for arm in ("relative", "conflict", "support"):
                site_stats = []
                for cs in selected:
                    obs = [c["views"]["observed"]["outcomes"][arm] for c in cs]
                    out = [c["views"][view]["outcomes"][arm] for c in cs]
                    site_stats.append([
                        len(cs), sum(o["geometry"]["state"] == target for o in out),
                        sum(c["fixed"]["state"] == target and o["geometry"]["state"] == target
                            for c, o in zip(cs, out, strict=True)),
                        sum(c["views"][view]["evidence"]["status"] == "available" for c in cs),
                        sum(o["source"] == "no_action" and any(c["fixed"]["action"])
                            for c, o in zip(cs, out, strict=True)),
                        sum(o["delta_hr"][0] > 1e-9 for o in out),
                        sum(o["delta_hr"][1] < -1e-9 for o in out),
                        sum(o["events"]["strict_reversal"] for o in out),
                        sum(o["events"]["new_tie"] for o in out),
                        sum(int(o["geometry"]["state"] == target) - int(b["geometry"]["state"] == target)
                            for o, b in zip(out, obs, strict=True)),
                    ])
                names = ("conditions", "geometry_target", "retained_fixed_target", "available", "vetoes",
                         "definitely_worse", "definitely_better", "reversals", "new_ties", "geometry_delta")
                st = np.asarray(site_stats)
                boot = np.random.default_rng(seed).integers(len(st), size=(draws, len(st)))
                rates = st[boot, -1].sum(axis=1) / st[boot, 0].sum(axis=1)
                group[arm] = dict(zip(names, st.sum(axis=0).tolist()), sites_with_delta=int(np.count_nonzero(st[:, -1])),
                                  geometry_delta_rate_site_ci95=np.quantile(rates, [.025, .975]).tolist())
        stats[scale] = scale_stats
    return stats


def quadrant_report(rows, seed, n_draws):
    generator = np.random.default_rng(seed)
    draws = generator.integers(len(rows), size=(n_draws, len(rows)))
    strata = {}
    for scale in ("1", "2"):
        strata[scale] = {}
        for n in (1, 2, 3):
            counts = []
            pixel_fractions = []
            for row in rows:
                c = Counter()
                strict = sum(t in (-1, 1) for t in row["truth"])
                for case in row["cases"]:
                    if case["scale"] != scale:
                        continue
                    for variant in case["variants"]:
                        if len(variant["quadrants"]) != n:
                            continue
                        pixel_fractions.append(variant["allowed_pixel_fraction"])
                        recovered = case["fixed"]["state"] == "within"
                        veto = variant["action_source"] == "no_action"
                        lose = recovered and veto and case["no_action"]["state"] != "within"
                        c.update(variants=1, definite_fixed=recovered, lost=lose, vetoes=veto, strict=strict,
                                 unavailable=variant["consensus"] != "available", worse=variant["residual_worse"],
                                 new_ties_delta=variant["events"]["new_tie"]-case["fixed_events"]["new_tie"],
                                 reversal_delta=variant["events"]["strict_reversal"]-case["fixed_events"]["strict_reversal"])
                counts.append(c)
            totals = {key: sum(c[key] for c in counts) for key in counts[0]}
            site_losses = np.asarray([c["lost"] for c in counts])
            den = np.asarray([c["definite_fixed"] for c in counts])
            boot = site_losses[draws].sum(axis=1) / den[draws].sum(axis=1)
            totals.update(sites_losing_recovery=int(np.count_nonzero(site_losses)),
                          loss_rate_site_ci95=np.quantile(boot, [.025, .975]).tolist(),
                          median_masked_exterior_fraction=float(np.median(pixel_fractions)))
            strata[scale][str(n)] = totals
    return strata


def direction_report(rows, seed, n_draws, views):
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(rows), size=(n_draws, len(rows)))
    report = {}
    for name in views:
        counts = []
        verdicts = Counter()
        for row in rows:
            count = Counter()
            strict = sum(t in (-1, 1) for t in row["truth"])
            for case in row["cases"].values():
                variant = case["views"][name]
                recovered = case["fixed"]["state"] == "within"
                veto = variant["endpoint"] == "no_action"
                events = variant["events"]
                verdicts[variant["proxy"]["relative"]] += 1
                count.update(conditions=1, strict=strict, indeterminate=row["truth"].count(None),
                             fixed_recoveries=recovered, available=variant["evidence"]["status"] == "available",
                             vetoes=veto, lost=recovered and veto and case["no_action"]["state"] != "within",
                             worse=veto and case["truth_delta_if_veto"][0] > 1e-9,
                             reversals=events["strict_reversal"], ties=events["new_tie"],
                             reversal_delta=events["strict_reversal"] - case["fixed_events"]["strict_reversal"],
                             tie_delta=events["new_tie"] - case["fixed_events"]["new_tie"])
            counts.append(count)
        total = dict(sum(counts, Counter()))
        total.update({key: sum(c[key] for c in counts) for key in counts[0]})
        total["verdicts"] = dict(verdicts)
        total["sites_losing_recovery"] = sum(c["lost"] > 0 for c in counts)
        for metric, denominator in (("lost", "fixed_recoveries"), ("reversal_delta", "strict"), ("tie_delta", "strict")):
            denom = np.asarray([c[denominator] for c in counts])[draws].sum(axis=1)
            sampled = np.asarray([c[metric] for c in counts])[draws].sum(axis=1)
            total[f"{metric}_rate_ci95"] = np.quantile(sampled / denom, [.025, .975]).tolist()
        report[name] = total
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write independently recalculated results to this path.")
    args = parser.parse_args()
    expected_path = HERE / "exterior_recalculated.json"
    if args.output and args.output.resolve() == expected_path:
        parser.error("--output must differ from the archived expected result")
    archive = Archive(HERE / "exterior")
    scored = read_scores(archive)
    cases, vetoes, geometry = retrospective(archive)
    changes, failures = changed_scores(archive, cases, vetoes, scored)
    fresh = prospective(archive, scored)
    influence = interventions(archive, scored)
    stable_ties = 6*influence["directions"]["observed"]["conditions"] - sum(
        influence["directions"]["observed"][k] for k in ("strict", "indeterminate"))
    result = dict(retrospective=dict(crops=360, conditions=len(cases), strata=geometry, vetoes=failures,
                                     scored_changes=changes), prospective=fresh, intervention=influence,
                  direction_stable_truth_ties=stable_ties)
    compare(result, read(expected_path))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified {len(archive.files)} source-bound records, {len(cases)} retrospective conditions, "
          f"{sum(c['conditions'] for c in changes.values())} changed-action score rows, "
          f"{len(fresh)} prospective sites, and {influence['sites']} intervention sites.")


if __name__ == "__main__":
    main()
