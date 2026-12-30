/**
 * The figures a note may show, keyed by file name under web/public/figures/.
 *
 * Each file is a copy of the SVG of the same name in results/figures/, drawn
 * (with its phone version, name.narrow.svg) by the script named here from
 * stored results (docs/DESIGN.md section 6: every figure links to the script
 * that drew it). The findings are the entries in docs/research/FINDINGS.md
 * whose numbers the figure shows.
 *
 * A note that shows an image under /figures/ without an entry here fails the
 * build (see src/lib/remark-figures.mjs).
 */

/** @typedef {{ script: string, findings: string[] }} FigureRecord */

/** @type {Record<string, FigureRecord>} */
export const FIGURES = {
  "fig1_h2_cell_a.svg": {
    script: "scripts/fig_h2_svg.py",
    findings: ["F-004"],
  },
  "fig2_h2_settings.svg": {
    script: "scripts/fig_h2_svg.py",
    findings: ["F-005", "F-015", "F-018"],
  },
  "fig3_copy_quality.svg": {
    script: "scripts/fig_h2_svg.py",
    findings: ["F-004"],
  },
};
