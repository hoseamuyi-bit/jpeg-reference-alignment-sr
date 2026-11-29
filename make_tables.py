"""Build the article tables from the frozen JSON summaries."""
from argparse import ArgumentParser
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
COHORTS = [("UGC", "ugc_jpeg_confirmation"), ("CLIC", "clic_jpeg_replication")]
LABELS = {
    "native_shift": "Shift only", "deformed_shift": "Deformation + shift",
    "native_0": "Neither", "deformed_0": "Deformation only",
}
CASES = ["deformed_shift", "native_shift", "deformed_0", "native_0"]
ARMS = ["jpeg_perimeter", "dct_point_perimeter", "robust_rigid", "fixed"]
ARM_NAMES = [r"\Int{}", r"\Pt{}", r"\Rig{}", r"\Fix{}"]
LEVELS = {"native": 0, "deformed": 384, "diameter_480": 480,
          "diameter_576": 576, "diameter_768": 768}


def load(run, name):
    return json.loads((BASE / run / (name + ".json")).read_text(encoding="utf-8"))


def f(value, sign=False):
    number = Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return format(number.copy_abs() if not number else number, "+.2f" if sign and number else ".2f")


def ci(obj, signed=False):
    lo, hi = obj["ci95_pp"]
    return "$" + f"{f(obj['estimate_pp'], signed)}\\;[{f(lo)},\\,{f(hi)}]$"


def count(obj):
    return f"{obj['count']}/{obj['n']}"


def row(*items):
    return " & ".join(map(str, items)) + r" \\"


def table(name, label, caption, spec, headers, rows, explanation):
    lines = [
        r"\begin{table*}[!t]", r"\centering", r"\caption{" + caption + "}",
        r"\label{tab:" + label + "}", r"\footnotesize",
        r"\setlength{\tabcolsep}{6pt}", r"\renewcommand{\arraystretch}{1.16}",
        r"\begin{tabular}{" + spec + "}", r"\toprule", *headers, r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}",
        r"\tabnote{" + explanation + "}", r"\end{table*}",
    ]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def geometry():
    headers = [row("Cohort", "Reference condition", "Event", r"\Int{}", r"\Pt{}", r"\Rig{}",
                   r"$\Delta$ vs.\ \Rig{} (pp, 95\% CI)")]
    rows = []
    for cohort, run in COHORTS:
        data = load(run, "geometry_analysis")["geometry"]
        if rows:
            rows.append(r"\midrule")
        for j, case in enumerate(CASES):
            g = data[case]
            rows.append(row(cohort if j == 0 else "", LABELS[case],
                            "Recovery" if case.endswith("shift") else "False correction",
                            *(count(g["arms"][a]["executed_event"]) for a in ARMS[:3]),
                            ci(g["contrasts"]["primary_pair"]["executed_event"], True)))
    table("main_geometry", "geom", "Executed geometry outcomes on the two frozen cohorts.",
          "@{}lllcccl@{}", headers, rows,
          r"Each cell reports events over all trials in that condition. Compared with \Rig{}, \Int{} recovers 350 additional mixed shifts on UGC and 354 on CLIC. Shift-only recovery and both zero-shift controls satisfy the frozen margins in both cohorts. Each interval is for the paired difference, \Int{} minus \Rig{}, with resampling by source.")


def ranking():
    heads = [row("", r"\multicolumn{3}{c}{UGC ($n=2376$ model pairs)}",
                 r"\multicolumn{3}{c}{CLIC ($n=2400$ model pairs)}"),
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             row("Action", "Reversed", "New tie", "Either", "Reversed", "New tie", "Either")]
    groups = [load(run, "ranking_analysis")["ranking"]["deformed_shift"]["SHAFE"]
              for _, run in COHORTS]
    events = ["strict_reversals", "new_ties", "reversals_or_new_ties"]
    rows = [row(label, *(g["actions"][arm][event]["count"]
                         for g in groups for event in events))
            for label, arm in zip(ARM_NAMES, ARMS)]
    rows += [r"\midrule", row(r"$\Delta$ vs.\ \Rig{} (pp)",
                              *(f(g["contrasts"]["primary_pair"][e]["estimate_pp"]) for g in groups for e in events)),
             row(r"Paired 95\% CI",
                 *(f"$[{f(g['contrasts']['primary_pair'][e]['ci95_pp'][0])},\\,{f(g['contrasts']['primary_pair'][e]['ci95_pp'][1])}]$"
                   for g in groups for e in events))]
    table("main_rank", "rank", "SHAFE ordering with local deformation and a 2-HR-pixel shift.",
          "@{}lrrrrrr@{}", heads, rows,
          r"A new tie is an evaluated tie on an oracle-strict pair. Counting these with strict reversals leaves 15 total errors on UGC and 16 on CLIC for \Int{}, versus 245 and 315 for \Rig{}. The improvement persists when new ties are counted as errors. The paired differences compare \Int{} with \Rig{}.")


def boundary():
    data = load("clic_jpeg_perimeter_boundary", "boundary_analysis")["groups"]
    heads = [row("", "", r"\multicolumn{2}{c}{\Int{} geometry}",
                 r"\multicolumn{3}{c}{Strict reversals (out of 2400)}"),
             r"\cmidrule(lr){3-4}\cmidrule(l){5-7}",
             row("Diameter (HR px)", r"Affected rim (\%)", "Recovery", "False correction",
                 ARM_NAMES[0], ARM_NAMES[2], ARM_NAMES[3])]
    rows = []
    for level, diameter in LEVELS.items():
        g = data[level]
        rows.append(row(diameter, f(g["shift"]["coverage"]["altered_sites"]["pooled_pct"]),
                        count(g["shift"]["geometry"][ARMS[0]]["executed_event"]),
                        count(g["zero"]["geometry"][ARMS[0]]["executed_event"]),
                        *(g["shift"]["ranking"][arm]["strict_reversals"]["count"]
                          for arm in (ARMS[0], ARMS[2], ARMS[3]))))
    table("main_boundary", "boundary", "Geometry and ranking across CLIC deformation diameters.",
          "@{}rrrrrrr@{}", heads, rows,
          r"Diameter 576 lowers recovery and raises false corrections relative to the nominal diameter of 384, while \Int{} still reduces reversals versus \Rig{}. At 768, the estimator recovers none of the injected shifts, moves 96 zero-shift references, and yields 102 more reversals than \Fix{} on shifted inputs. Affected area is measured on the nominal perimeter block footprints in the shifted trials.")


def supplement_geometry():
    heads = [row("Cohort", "Reference condition", "Event",
                 r"\Int{} minus \Pt{} (pp, 95\% CI)", r"\Pt{} minus \Rig{} (pp, 95\% CI)")]
    rows = []
    for cohort, run in COHORTS:
        g = load(run, "geometry_analysis")["geometry"]
        if rows:
            rows.append(r"\midrule")
        for j, case in enumerate(CASES):
            contrasts = g[case]["contrasts"]
            rows.append(row(cohort if j == 0 else "", LABELS[case],
                            "Recovery" if case.endswith("shift") else "False correction",
                            *(ci(contrasts[p]["executed_event"], True)
                              for p in ("sampler_pair", "historical_pair"))))
    table("supp_geometry", "sgeom", "Secondary paired comparisons for executed geometry.",
          "@{}lllll@{}", heads, rows,
          r"The loss-only comparison, \Int{} minus \Pt{}, passes the prespecified secondary geometry rule on UGC. On CLIC, the mixed recovery interval includes zero, although all three retention and false-correction checks pass. \Pt{} recovers many more mixed shifts than \Rig{} on both cohorts.")


def supplement_metrics():
    heads = [row("Cohort", "Metric", r"\Int{}", r"\Pt{}", r"\Rig{}", r"\Fix{}",
                 r"\Int{} minus \Rig{} in strict reversals (pp, 95\% CI)")]
    rows = []
    for cohort, run in COHORTS:
        if rows:
            rows.append(r"\midrule")
        for i, (metric, m) in enumerate(load(run, "ranking_analysis")["ranking"]["deformed_shift"].items()):
            rows.append(row(cohort if i == 0 else "", metric,
                            *(f"{m['actions'][a]['strict_reversals']['count']} / {m['actions'][a]['new_ties']['count']}"
                              for a in ARMS), ci(m["contrasts"]["primary_pair"]["strict_reversals"])))
    table("supp_metrics", "smetrics", "Ordering errors by metric in the mixed condition.",
          "@{}llccccl@{}", heads, rows,
          r"Cells give strict reversal / new tie counts among 2376 pairs on UGC and 2400 on CLIC. \Int{} reduces strict reversals relative to \Rig{} for PSNR and SSIM as well as SHAFE. ST-LPIPS produces few strict reversals for any action in these trials. SHAFE supplies the frozen ranking endpoint.")


def supplement_coefficients():
    obj = load("clic_jpeg_coefficients", "analysis")
    heads = [row("JPEG quality", "Coefficient source", r"\Int{}", r"\Pt{}", r"\Rig{}",
                 r"\Int{} minus \Pt{} (pp, 95\% CI)")]
    rows = []
    for q, g in obj["geometry"].items():
        for j, (key, label) in enumerate((("rgb_requantized", "Decoded RGB"), ("jpeg_bitstream", "JPEG stream"))):
            d = g["deformed_shift"][key]
            rows.append(row(q[1:] if j == 0 else "", label,
                            *(count(d["rates"][a]["executed_event"]) for a in ARMS[:3]),
                            ci(d["arm_contrasts"]["bins_minus_point"]["executed_event"], True)))
        if q != "q80":
            rows.append(r"\midrule")
    table("supp_coefficients", "scoef", "Mixed-condition recovery on CLIC by JPEG quality and coefficient source.",
          "@{}llcccl@{}", heads, rows,
          r"Both sources give a 38.75 pp gain over \Pt{} at Q20 and equal rates for the two losses at Q80. The paired Q20-minus-Q80 interaction is 38.75 pp (95\% CI, $[29.00,48.50]$) for each source. Each quality uses the same 100 CLIC images and four injected directions.")


def supplement_boundary():
    d = load("clic_jpeg_perimeter_boundary", "boundary_analysis")["groups"]
    heads = [row("Diameter", "Global shift", r"\Int{}", r"\Pt{}", r"\Rig{}", r"\Fix{}")]
    rows = []
    for name, diameter in LEVELS.items():
        g = d[name]
        if rows:
            rows.append(r"\midrule")
        for j, key in enumerate(("shift", "zero")):
            rows.append(row(diameter if j == 0 else "", "2 HR px" if j == 0 else "Zero",
                            *(f"{g[key]['ranking'][a]['strict_reversals']['count']} / "
                              f"{g[key]['ranking'][a]['new_ties']['count']}" for a in ARMS)))
    rev = d["diameter_768"]["zero"]["ranking"][ARMS[0]]
    table("supp_boundary", "sbound", "Strict SHAFE reversals and new ties by deformation diameter.",
          "@{}rlrrrr@{}", heads, rows,
          r"Cells give strict reversal / new tie counts over 2400 shifted or 600 zero-shift model pairs per row. "
          f"At diameter 768 with zero injected shift, " + r"\Int{} "
          f"reverses {rev['strict_reversals']['count']} pairs and creates {rev['new_ties']['count']} new ties. "
          r"In the same zero-shift condition \Fix{} coincides with the level-matched oracle.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    BASE, OUT = args.summaries, args.tables
    OUT.mkdir(parents=True, exist_ok=True)
    geometry()
    ranking()
    boundary()
    supplement_geometry()
    supplement_metrics()
    supplement_coefficients()
    supplement_boundary()

