"""Print the sample-shape numbers of F-026 and F-027 that `h2_sample_shape.py` does not.

Reads the three stored sample-shape CSVs only (no set is redrawn); prints only; a second.
Written for the sceptic pass (`docs/research/sceptic-F-026-F-027.md`, section 5); everything
here was read after the fact and decides nothing.

    uv run python scripts/h2_shape_read_all.py

Per cell and seed, at the min, peak and fall centres (means over the five members, with the
standard error of the mean):
- the signed mean square per direction across the blob axis, all samples (true 1);
- the same for the samples that are not copies, taken as 1 - M4_not_copies; the CSV holds
  only the distance from 1. For members with copy share at most 0.05 the non-copies are
  nearly all samples, so the sign is read off: whichever of 1 - M4 and 1 + M4 lies nearer
  the all-sample value. Above 0.05 it is assumed below 1 (counts printed);
- the copies' value from that identity (members with copy share above 0.05 only);
- the variance of |p| along the axis (true 1);
- W, W of the across-axis part and W of the along-axis part.
Then per cell the counts of seeds where each of these moves up or down, and how far below 1
the across-axis variance is at the peak, as a percentage.
"""

import csv
import statistics
from pathlib import Path

TABLES = Path("results/tables/h2")
CELLS = {
    "A": "shape_d16_n192.csv",
    "B": "shape_d24_n160.csv",
    "G": "shape_w256_dense.csv",
}
CENTRES = ("min", "peak", "fall")
MIN_COPIES = 0.05


def mean_se(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values) / len(values) ** 0.5


def main() -> None:
    for cell, name in CELLS.items():
        with (TABLES / name).open() as f:
            rows = list(csv.DictReader(f))
        seeds = sorted({int(r["seed"]) for r in rows})
        counts = dict.fromkeys(
            (
                "perp falls min-peak",
                "perp rises peak-fall",
                "non-copies perp falls peak-fall",
                "along variance falls min-peak",
                "W_perp up",
                "W_perp down",
                "W_axis up",
                "W_axis down",
                "W fall below W min",
            ),
            0,
        )
        shrink = []
        assumed = read_above = 0
        print(f"=== cell {cell} ({name})")
        for seed in seeds:
            m: dict[str, dict[str, float]] = {}
            for c in CENTRES:
                rs = [r for r in rows if int(r["seed"]) == seed and r["centre"] == c]
                if len(rs) != 5:
                    raise SystemExit(f"cell {cell} seed {seed} {c}: {len(rs)} members, not 5")
                perp, perp_se = mean_se([float(r["perp_sq"]) for r in rs])
                nc: list[float] = []
                copies = []
                for r in rs:
                    share = float(r["copy_share"])
                    all_ = float(r["perp_sq"])
                    below, above = 1 - float(r["M4_not_copies"]), 1 + float(r["M4_not_copies"])
                    if share > MIN_COPIES:
                        nc.append(below)
                        copies.append((all_ - (1 - share) * below) / share)
                        assumed += 1
                    elif abs(all_ - below) < abs(all_ - above):
                        nc.append(below)
                    else:
                        nc.append(above)
                        read_above += 1
                m[c] = {
                    "perp": perp,
                    "perp_se": perp_se,
                    "nc": statistics.fmean(nc),
                    "copies": statistics.fmean(copies) if copies else float("nan"),
                    "copy_share": statistics.fmean(float(r["copy_share"]) for r in rs),
                    "along": statistics.fmean(float(r["abs_p_var"]) for r in rs),
                    "w": statistics.fmean(float(r["w"]) for r in rs),
                    "w_perp": statistics.fmean(float(r["w_perp"]) for r in rs),
                    "w_axis": statistics.fmean(float(r["w_axis"]) for r in rs),
                }
            lo, pk, fa = m["min"], m["peak"], m["fall"]
            counts["perp falls min-peak"] += pk["perp"] < lo["perp"]
            counts["perp rises peak-fall"] += fa["perp"] > pk["perp"]
            counts["non-copies perp falls peak-fall"] += fa["nc"] < pk["nc"]
            counts["along variance falls min-peak"] += pk["along"] < lo["along"]
            counts["W_perp up"] += pk["w_perp"] > lo["w_perp"]
            counts["W_perp down"] += fa["w_perp"] < pk["w_perp"]
            counts["W_axis up"] += pk["w_axis"] > lo["w_axis"]
            counts["W_axis down"] += fa["w_axis"] < pk["w_axis"]
            counts["W fall below W min"] += fa["w"] < lo["w"]
            shrink.append(100 * (1 - pk["perp"]))
            print(f"seed {seed}")
            for c in CENTRES:
                v = m[c]
                print(
                    f"  {c:<4} perp {v['perp']:.3f} +- {v['perp_se']:.3f}"
                    f"  non-copies {v['nc']:.3f}  copies {v['copies']:.3f}"
                    f" (copy share {v['copy_share']:.3f})  along {v['along']:.3f}"
                    f"  W {v['w']:.3f}  W_perp {v['w_perp']:.3f}  W_axis {v['w_axis']:.3f}"
                )
        n = len(seeds)
        print(
            f"non-copies: sign read off in {5 * 3 * len(seeds) - assumed} members"
            f" ({read_above} above 1), assumed below 1 in {assumed}"
        )
        print("counts: " + "; ".join(f"{k} {v} of {n}" for k, v in counts.items()))
        print(
            f"across-axis variance at the peak below 1 by {min(shrink):.1f} to {max(shrink):.1f}%\n"
        )


if __name__ == "__main__":
    main()
