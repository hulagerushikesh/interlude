import katex from "katex";

/**
 * Render TeX to HTML at build time. A mistake in the TeX fails the build
 * instead of printing red source text on the page.
 */
export function renderMath(tex: string, display: boolean): string {
  return katex.renderToString(tex, {
    displayMode: display,
    throwOnError: true,
    strict: "error",
    // Inline mathematics keeps MathML for screen readers. Displayed equations
    // carry a written reading instead (see Eq.astro), so they ship HTML only.
    output: display ? "html" : "htmlAndMathml",
  });
}
