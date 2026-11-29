"""Recount the source-level geometry, scores and paired statistics of the paper."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

import ugc_statistics as statistics
from event_rates import rate


ROOT = Path(__file__).resolve().parent
UGC = "ugc_jpeg_confirmation"
CLIC = "clic_jpeg_replication"
COEFFICIENTS = "clic_jpeg_coefficients"
BOUNDARY = "clic_jpeg_perimeter_boundary"
MAIN = "jpeg_perimeter"
POINT = "dct_point_perimeter"
RIGID = "robust_rigid"
SOURCES = ("rgb_requantized", "jpeg_bitstream")
QUALITIES = ("q20", "q40", "q80")
GEOMETRY_EVENTS = ("executed_event", "candidate_event", "withheld", "wrong_action")
RANKING_EVENTS = ("strict_reversals", "new_ties", "reversals_or_new_ties")
COEFFICIENT_PAIRS = {
    "bins_minus_lk": (MAIN, RIGID),
    "bins_minus_point": (MAIN, POINT),
    "point_minus_lk": (POINT, RIGID),
}


def load(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def save(directory, name, result):
    directory.mkdir(parents=True, exist_ok=True)
    content = json.dumps(result, indent=2, allow_nan=False, default=json_scalar)
    (directory / f"{name}.json").write_text(content + "\n", encoding="utf-8", newline="\n")


def verify_inputs():
    manifest = load(ROOT / "audit", "release_file_sha256")
    for relative, expected in manifest.items():
        with (ROOT / relative).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Frozen release input changed: {relative}")


def geometry_rows(result, scene, design):
    # A nonzero trial succeeds if the executed action cancels the injected motion
    # within the frozen tolerance. In the zero trials, any execution is an error.
    rows = result["rows"]
    index = {}
    added, = design["inputs"]["magnitudes_hr"]
    for row in rows:
        key = row["background"], row["direction"], row["arm"]
        if row["scene"] != scene or key in index:
            raise ValueError(f"{scene}: wrong or duplicate geometry decision {key}")
        truth = (row["added_x_hr"], row["added_y_hr"])
        expected = design["inputs"]["directions_xy"].get(row["direction"], (0, 0))
        if truth != tuple(added * x for x in expected):
            raise ValueError(f"{scene}/{key}: injected displacement differs from the design")
        shifted = any(truth)
        action = row["action_x_hr"], row["action_y_hr"]
        residual = max(abs(a + b) for a, b in zip(action, truth, strict=True))
        executed = row["executed"]
        event = int(executed and (not shifted or residual <= 0.25))
        if (executed not in (0, 1) or bool(any(action)) != bool(executed)
                or event != row["executed_event"] or residual != row["residual_hr"]):
            raise ValueError(f"{scene}/{key}: inconsistent executed geometry")
        index[key] = dict(row, executed_event=event)
    return index


def metric_order(left, right, metric, band):
    # Equal PSNR infinity sentinels count as a tie.
    if left == right:
        return 0
    gap = float(left) - float(right)
    if metric in ("SHAFE", "ST-LPIPS"):
        gap = -gap
    return int(gap > band) - int(gap < -band)


def rebuild_ranking(result, spec, scene, scalar_shafe=False):
    pairs = tuple(combinations(spec["models"], 2))
    metrics = ("SHAFE",) if scalar_shafe else spec["metrics"]
    sr = result["sr_crop_sha256"]
    scores = result["scores"]
    conditions = {}
    for name, condition in result["conditions"].items():
        orders = []
        for action in spec["actions"]:
            ref = condition["ref_crop_sha256"][action]
            values = {model: scores[f"{sr[model]}:{ref}"] for model in spec["models"]}
            if scalar_shafe:
                values = {model: {"SHAFE": value} for model, value in values.items()}
            orders.append([[metric_order(values[left][metric], values[right][metric],
                                         metric, spec["tie_bands"][metric]) for metric in metrics]
                           for left, right in pairs])
        rebuilt = np.asarray(orders, dtype=np.int8)
        archived = rebuilt[..., 0] if scalar_shafe else rebuilt
        if not np.array_equal(archived, condition["orders"]):
            raise ValueError(f"{scene}/{name}: stored scores disagree with archived orders")
        conditions[name] = {"orders": rebuilt}
    return {"conditions": conditions}


def primary(run, audit):
    design = load(ROOT / "design", run)
    dataset = load(ROOT / "data", run)
    data = dataset["records"]
    records = [d["source"] for d in data]
    counts = Counter(r["category"] for r in records)
    if counts != dataset["counts_by_category"] or len({r["scene"] for r in records}) != len(records):
        raise ValueError(f"{run}: altered source roster")
    geometry = [geometry_rows(d["geometry"]["result"], r["scene"], design)
                for r, d in zip(records, data, strict=True)]
    ranking = [rebuild_ranking(d["ranking"]["result"], design["ranking"], r["scene"])
               for r, d in zip(records, data, strict=True)]
    spec = design["ranking"]
    pair_names = ["|".join(pair) for pair in combinations(spec["models"], 2)]
    geo_analysis = statistics.analyze_geometry([r for g in geometry for r in g.values()], records, design)
    for name in ("independent_geometry_audit", "independent_ranking_audit"):
        if audit[run][name]["passed"] is not True:
            raise ValueError(f"{run}: original {name} failed")
    rank_analysis = statistics.analyze_ranking(
        ranking, records, design, pair_names, geo_analysis["acceptance"]["primary_pair"]["all_passed"])
    strict = rank_analysis["primary_comparison"]["strict_reversals"]
    print(f"{run}: SHAFE contrast {strict['estimate_pp']:.4f} pp "
          f"{strict['ci95_pp']}, passed={rank_analysis['acceptance']['confirmatory']}", flush=True)
    return design, records, geometry, ranking, geo_analysis, rank_analysis


def event_flags(rows, background, labels, arms, events):
    return {arm: {name: np.asarray([[value(r[background, d, arm]) for d in labels]
                                   for r in rows], dtype=np.int8)
                  for name, value in events.items()} for arm in arms}


def shafe_flags(results, background, labels, spec):
    metric = spec["metrics"].index("SHAFE")
    orders = np.asarray([[r["conditions"][f"{background}/{d}"]["orders"] for d in labels]
                         for r in results], dtype=np.int8)[..., metric]
    oracle = orders[:, :, spec["actions"].index("oracle"), :]
    by_arm = {}
    for i, arm in enumerate(spec["actions"]):
        evaluated = orders[:, :, i, :]
        reversed_order = oracle * evaluated == -1
        new_tie = (oracle != 0) & (evaluated == 0)
        by_arm[arm] = {key: values.reshape(len(results), -1).astype(np.int8)
                       for key, values in zip(RANKING_EVENTS, (reversed_order, new_tie,
                                                              reversed_order | new_tie), strict=True)}
    return by_arm


def rates(events, requests):
    return {arm: {event: rate(flags, requests) for event, flags in values.items()}
            for arm, values in events.items()}


def contrasts(first, second, requests):
    return {key: statistics.paired(values, second[key], requests) for key, values in first.items()}


def matched_arms(events, requests):
    return {
        "rates": rates(events, requests),
        "arm_contrasts": {key: contrasts(events[a], events[b], requests)
                          for key, (a, b) in COEFFICIENT_PAIRS.items()},
    }


def compare_sources(rgb, stream, requests):
    return {
        SOURCES[0]: matched_arms(rgb, requests),
        SOURCES[1]: matched_arms(stream, requests),
        "source_changes": {arm: contrasts(values, rgb[arm], requests) for arm, values in stream.items()},
    }


def derived_records(study, records):
    dataset = load(ROOT / "data", study)
    if [r["scene"] for r in dataset["records"]] != [r["scene"] for r in records]:
        raise ValueError(f"{study}: CLIC roster or source order differs")
    return dataset


def coefficient_analysis(design, records, geometry, ranking):
    dataset = derived_records(COEFFICIENTS, records)
    derived = dataset["records"]
    arms = design["geometry"]["arms"]
    cases = tuple(statistics.cases(design))
    requests, summary, flags = [], {}, {}
    event = "executed_event"
    for quality in QUALITIES:
        rows = {name: [] for name in SOURCES}
        for i, row in enumerate(derived):
            setting = row["settings"][quality]
            rgb = setting["rgb_geometry"]
            rows[SOURCES[0]].append(geometry[i] if quality == "q40" else
                                    geometry_rows(rgb["result"], row["scene"], design))
            rows[SOURCES[1]].append(geometry_rows(setting["stream_geometry"]["result"], row["scene"], design))
        flags[quality] = {
            case: {name: event_flags(rows[name], background, labels, arms, {event: lambda x: x[event]})
                   for name in SOURCES}
            for case, background, labels in cases
        }
        summary[quality] = {case: compare_sources(*(by_source[k] for k in SOURCES), requests)
                            for case, by_source in flags[quality].items()}
    spec = design["ranking"]
    stream_ranking = [rebuild_ranking(row["q40_ranking"]["result"], spec, row["scene"]) for row in derived]
    rank_summary = {case: compare_sources(shafe_flags(ranking, background, labels, spec),
                                          shafe_flags(stream_ranking, background, labels, spec), requests)
                    for case, background, labels in cases}
    deltas = {}
    for name in SOURCES:
        def interval_advantage(quality):
            arms_at_quality = flags[quality]["deformed_shift"][name]
            return arms_at_quality[MAIN][event] - arms_at_quality[POINT][event]

        deltas[name] = interval_advantage("q20") - interval_advantage("q80")
    deltas["bitstream_minus_rgb"] = deltas[SOURCES[1]] - deltas[SOURCES[0]]
    interactions, boundaries = {}, []
    for name, delta in deltas.items():
        counts = delta.sum(axis=1)
        result = {"positive_image_effects": int((counts > 0).sum()),
                  "negative_image_effects": int((counts < 0).sum()),
                  "zero_image_effects": int((counts == 0).sum())}
        requests.append((result, counts, delta.shape[1], False))
        if not counts.any():
            boundaries.append((result, 4 if name == "bitstream_minus_rgb" else 2))
        interactions[name] = result
    statistics.intervals(requests, records, design['statistics'])
    for result, factor in boundaries:
        result["ci95_pp"] = [factor * value for value in result["ci95_pp"]]
        result["ci_method"] = "exact_image_interaction_bound"
    fields = ("all_coefficients", "all_disagreements", "used_patches", "used_coefficients",
              "used_disagreements", "used_greater_than_one_bin")
    coefficient_counts = {}
    for quality in QUALITIES:
        rows = [r["coefficients"][quality] for r in derived]
        coefficient_counts[quality] = {key: sum(r[key] for r in rows) for key in fields}
        for key in ("all_disagreements_by_frequency", "used_disagreements_by_frequency"):
            coefficient_counts[quality][key] = np.sum([r[key] for r in rows], axis=0).tolist()
    print(f"Coefficient-source sensitivity: {interactions[SOURCES[1]]['estimate_pp']:.2f} pp "
          f"{interactions[SOURCES[1]]['ci95_pp']}", flush=True)
    return {"geometry": summary, "q40_shafe_ranking": rank_summary, "quality_interaction": interactions,
            "coefficient_counts": coefficient_counts}


def coverage(coverage_by_source, level, labels):
    fields = {"altered_sites": "total_sites", "altered_blocks": "total_blocks",
              "usable_altered_sites": "usable_total_sites", "usable_altered_blocks": "usable_total_blocks"}
    output = {}
    for numerator, denominator in fields.items():
        counts = [(sum(r[f"{level}/{d}"][numerator] for d in labels),
                   sum(r[f"{level}/{d}"][denominator] for d in labels)) for r in coverage_by_source]
        num, den = (sum(x) for x in zip(*counts, strict=True))
        percentages = [100. * a / b for a, b in counts if b]
        output[numerator] = {"count": num, "n": den, "pooled_pct": 100. * num / den,
                             "image_pct_p10_p50_p90": np.quantile(percentages, [.1, .5, .9]).tolist(),
                             "n_images_with_coverage": len(percentages)}
    return output


def boundary_analysis(design, records, geometry, ranking):
    levels = load(ROOT / "design", BOUNDARY)["levels"]
    derived = derived_records(BOUNDARY, records)["records"]
    geometry_wide = [geometry_rows(row["geometry"]["result"], row["scene"], design) for row in derived]
    counts = [row["geometry"]["result"]["coverage"] for row in derived]
    spec = design["ranking"]
    narrow_spec = dict(spec, metrics=["SHAFE"])
    ranking_wide = [rebuild_ranking(row["ranking"]["result"], spec, row["scene"], scalar_shafe=True)
                    for row in derived]
    arms = tuple(design["geometry"]["arms"])
    directions = (("zero", ("zero",)), ("shift", tuple(design["inputs"]["directions_xy"])))
    tests = dict(zip(GEOMETRY_EVENTS, (
        lambda r: r["executed_event"], lambda r: r["candidate_event"],
        lambda r: 1 - r["executed"], lambda r: r["executed"] - r["executed_event"]), strict=True))
    groups, flags, requests = {}, {}, []
    for level, (name, labels) in product(levels, directions):
        is_primary = level in ("native", "deformed")
        geo_flags = event_flags(geometry if is_primary else geometry_wide, level, labels, arms, tests)
        rank_flags = shafe_flags(ranking if is_primary else ranking_wide, level, labels,
                                 spec if is_primary else narrow_spec)
        flags[level, name] = {"geometry": geo_flags, "ranking": rank_flags}
        group = {"coverage": coverage(counts, level, labels),
                 "geometry": rates(geo_flags, requests), "ranking": rates(rank_flags, requests)}
        for suite, comparators in (("geometry", (RIGID, POINT)), ("ranking", (RIGID, POINT, "fixed"))):
            current = flags[level, name][suite]
            group[f"{suite}_jpeg_minus"] = {arm: contrasts(current[MAIN], current[arm], requests)
                                          for arm in comparators}
        groups.setdefault(level, {})[name] = group
    for (level, name), suites in flags.items():
        if level != "deformed":
            groups[level][name]["change_from_384"] = {
                suite: {arm: contrasts(values, flags["deformed", name][suite][arm], requests)
                        for arm, values in events.items()}
                for suite, events in suites.items()
            }
    statistics.intervals(requests, records, design['statistics'])
    broad = groups["diameter_768"]
    print(f"Boundary at diameter 768: {broad['shift']['geometry'][MAIN]['executed_event']['count']} "
          f"recoveries, {broad['zero']['geometry'][MAIN]['executed_event']['count']} false corrections",
          flush=True)
    return {"levels": levels, "groups": groups}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"),
                        help="Directory for the four sets of recomputed JSON reports")
    args = parser.parse_args()
    verify_inputs()
    audit = load(ROOT / "audit", "original_receipts")
    for run in (UGC, CLIC):
        design, records, geometry, ranking, geo, rank = primary(run, audit)
        save(args.output / run, "geometry_analysis", geo)
        save(args.output / run, "ranking_analysis", rank)
    if design["statistics"]["unit"] != "source_image":
        raise ValueError("The coefficient and boundary studies require the frozen CLIC design")
    save(args.output / COEFFICIENTS, "analysis", coefficient_analysis(design, records, geometry, ranking))
    save(args.output / BOUNDARY, "boundary_analysis", boundary_analysis(design, records, geometry, ranking))


if __name__ == "__main__":
    main()

