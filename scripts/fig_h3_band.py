"""Figure 5 of PHASE4_PLAN.md: how far each noise level gets towards copying (F-007).

For each of the 50 stored runs H3 step 1 read: across, the noise level t; up, the largest rho
the run reached at that level over training, on noised fresh points (0 = the true score,
1 = the copying score). Halfway, rho = 1/2, is the crossing line of `H3_PLAN.md`. The D-028
band (the same 5 lowest levels in every run) is shaded. Levels from t 1.03 up are left out:
there the true and copying scores nearly coincide, so rho is not informative (F-007, P3c).
Runs and band come from `h3_read_stored.py`'s own code; the script refuses to draw unless
every run's band is those 5 levels and no band level crosses, as F-007 records.
Writes one PNG and prints the numbers.

    uv run python scripts/fig_h3_band.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_h2_curves import OUT
from h3_read_stored import GAP_SHARE, GROUPS, RESULTS, band, load_run

from interlude.store.records import ScoreErrorRow
from interlude.store.tables import read_table

BAND_TOP = 0.008457
MAX_T = 1.0  # from t 1.03 on the two references nearly coincide and rho means little (F-007)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_table(RESULTS, ScoreErrorRow)
    fig, ax = plt.subplots(figsize=(7, 5))
    colours = {8: "C0", 16: "C1", 24: "C2"}
    shown: set[int] = set()
    in_band: list[float] = []
    for label, configs, seeds in GROUPS:
        for seed in seeds:
            run = load_run(label, configs, seed, rows)
            levels = [t for t in sorted(run.rho) if t < MAX_T]
            top = [max(run.rho[t].values()) for t in levels]
            chosen = band(run.gaps, GAP_SHARE)
            if len(chosen) != 5 or round(max(chosen), 6) != BAND_TOP:
                raise SystemExit(f"{label} seed {seed}: band {chosen} is not F-007's")
            in_band += [max(run.rho[t].values()) for t in chosen]
            first = run.d not in shown
            shown.add(run.d)
            ax.plot(
                levels, top, "-", color=colours[run.d], lw=0.8, alpha=0.5,
                label=f"d = {run.d}" if first else None,
            )  # fmt: skip
    if max(in_band) > 0.5:
        raise SystemExit("a band level crosses; F-007 says none does")
    print(f"runs: 50; band 5 levels up to t {BAND_TOP}; largest band rho {min(in_band):.2f}")
    print(f"  to {max(in_band):.2f} over the 250 run-level pairs (F-007: 0.09 to 0.41)")
    ax.axvspan(0.0009, BAND_TOP * 1.1, color="grey", alpha=0.15, label="band (D-028)")
    ax.axhline(0.5, color="black", ls="--", lw=1, label="halfway to copying")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("noise level t")
    ax.set_ylabel("largest position between true (0) and copying (1) score")
    ax.set_title("H3 (F-007): on fresh points no band level gets halfway to copying")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_h3_band.png", dpi=150)
    plt.close(fig)
    print(f"wrote {OUT / 'fig5_h3_band.png'}")


if __name__ == "__main__":
    main()
