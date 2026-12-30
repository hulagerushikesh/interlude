// @ts-check
import { unified } from "@astrojs/markdown-remark";
import mdx from "@astrojs/mdx";
import { defineConfig } from "astro/config";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";

import remarkFigures from "./src/lib/remark-figures.mjs";
import { REPO_URL } from "./src/lib/site.ts";

// The host is not decided yet (see docs/DECISIONS.md, D-010). Both values come
// from the environment so that choosing one later needs no code change.
const site = process.env.SITE_URL ?? "http://localhost:4321";
const base = process.env.SITE_BASE ?? "/";

export default defineConfig({
  site,
  base,
  output: "static",
  trailingSlash: "always",
  devToolbar: { enabled: false },
  integrations: [mdx()],
  markdown: {
    // Notes write mathematics as $...$ and $$...$$. It is rendered to HTML at
    // build time, so no script reaches the reader, and a mistake in the TeX
    // fails the build. This needs the unified processor: Astro's default one
    // parses mathematics but does not render it.
    processor: unified({
      // A note's figures (Markdown image + italic "Figure N." caption) become
      // <figure> with the caption and links to the script that drew them.
      remarkPlugins: [remarkMath, [remarkFigures, { base, repoUrl: REPO_URL }]],
      rehypePlugins: [[rehypeKatex, { strict: "error", throwOnError: true }]],
    }),
  },
});
