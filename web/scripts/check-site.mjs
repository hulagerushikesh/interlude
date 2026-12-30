/**
 * Checks on the built site, run after `astro build`. Each one enforces a rule
 * from docs/DESIGN.md that is easy to break without noticing:
 *
 *   1. Text and background colours meet WCAG AA contrast in both themes.
 *   2. Content pages ship no JavaScript.
 *   3. The text fonts stay inside the 200 KB budget.
 *   4. Every internal link points at a page or file that exists.
 *   5. No banned phrase, exclamation mark or leftover placeholder is in the text.
 *   6. Every page has exactly one h1, and headings do not skip a level.
 *   7. Figures in public/figures/ are unchanged copies of results/figures/.
 *   8. A draft note is marked as a draft on its own page, asks not to be
 *      indexed, and is linked from neither the home page nor the notes index.
 *
 * Usage: node scripts/check-site.mjs      (from web/, after a build)
 * Exits with status 1 and a list of problems if any check fails.
 */
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = fileURLToPath(new URL("..", import.meta.url));
const DIST = join(WEB, "dist");
const TOKENS = join(WEB, "src/styles/tokens.css");

const AA_NORMAL_TEXT = 4.5;
const FONT_BUDGET_BYTES = 200 * 1024;
const BANNED_PHRASES = [
  "groundbreaking",
  "revolutionary",
  "novel framework",
  "state-of-the-art",
  "state of the art",
  "unlock",
  "the future of",
  "it is well known that",
  "lorem ipsum",
  "todo",
  "tbd",
];

const problems = [];
const fail = (message) => problems.push(message);

// ---------- 1. Contrast ----------

/** Read `--name: #rrggbb` declarations from one CSS block. */
function readColours(block) {
  const colours = {};
  for (const [, name, hex] of block.matchAll(/--([a-z-]+):\s*(#[0-9a-f]{6})\b/gi)) {
    colours[name] = hex;
  }
  return colours;
}

/** Relative luminance of an sRGB colour, WCAG 2.x definition. */
function luminance(hex) {
  const channels = [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16) / 255);
  const [r, g, b] = channels.map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

function checkContrast() {
  const css = readFileSync(TOKENS, "utf8");
  const darkStart = css.indexOf("@media (prefers-color-scheme: dark)");
  if (darkStart === -1) {
    fail("tokens.css: no dark theme block found.");
    return;
  }
  const themes = {
    light: readColours(css.slice(0, darkStart)),
    dark: readColours(css.slice(darkStart)),
  };
  // Every colour that is used for text, against every background it sits on.
  // The figures label the trained network and the copying floor in their own
  // colours, so those two count as text colours too.
  const textColours = ["ink", "ink-soft", "learned", "copy"];
  const backgrounds = ["paper", "paper-sunk"];
  for (const [theme, colours] of Object.entries(themes)) {
    for (const text of textColours) {
      for (const background of backgrounds) {
        if (!colours[text] || !colours[background]) {
          fail(`tokens.css: --${text} or --${background} missing in the ${theme} theme.`);
          continue;
        }
        const ratio = contrast(colours[text], colours[background]);
        if (ratio < AA_NORMAL_TEXT) {
          fail(
            `Contrast: --${text} on --${background} is ${ratio.toFixed(2)}:1 in the ${theme} theme; AA needs ${AA_NORMAL_TEXT}:1.`,
          );
        }
      }
    }
  }
}

// ---------- Helpers for the built pages ----------

function walk(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? walk(path) : [path];
  });
}

/** Visible text of a page: tags, styles and the mathematics markup removed. */
function visibleText(html) {
  return html
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<span class="katex[\s\S]*?<\/span><\/span><\/span>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&[a-z#0-9]+;/gi, " ");
}

// ---------- 2 to 6. Built pages ----------

function checkPages() {
  if (!existsSync(DIST)) {
    fail("dist/ not found. Run `npm run build` first.");
    return;
  }
  const files = walk(DIST);
  const pages = files.filter((file) => file.endsWith(".html"));
  if (pages.length === 0) fail("dist/ contains no pages.");

  for (const page of pages) {
    const name = relative(DIST, page);
    const html = readFileSync(page, "utf8");

    if (/<script\b/i.test(html)) {
      fail(`${name}: ships a <script>. Content pages must ship no JavaScript.`);
    }

    for (const [, target] of html.matchAll(/\s(?:href|src)="([^"]+)"/g)) {
      if (/^(https?:|mailto:|#|data:)/.test(target)) continue;
      const path = target.split("#")[0].split("?")[0];
      const onDisk = join(DIST, path);
      const resolved = path.endsWith("/") ? join(onDisk, "index.html") : onDisk;
      if (!existsSync(resolved)) fail(`${name}: link to "${target}" has no file behind it.`);
    }

    const text = visibleText(html);
    const lower = text.toLowerCase();
    for (const phrase of BANNED_PHRASES) {
      if (new RegExp(`\\b${phrase}\\b`).test(lower)) fail(`${name}: contains the banned phrase "${phrase}".`);
    }
    if (text.includes("!")) fail(`${name}: contains an exclamation mark.`);

    const levels = [...html.matchAll(/<h([1-6])\b/g)].map(([, level]) => Number(level));
    if (levels.filter((level) => level === 1).length !== 1) fail(`${name}: must have exactly one h1.`);
    levels.forEach((level, index) => {
      if (index > 0 && level > levels[index - 1] + 1) {
        fail(`${name}: heading level jumps from h${levels[index - 1]} to h${level}.`);
      }
    });
  }

  // KaTeX's own fonts are counted apart: a page downloads only the few faces its
  // equations use, while the text fonts are needed by every page.
  const fontFiles = files.filter((file) => file.endsWith(".woff2"));
  const bytes = (list) => list.reduce((sum, file) => sum + statSync(file).size, 0);
  const textFonts = fontFiles.filter((file) => !/KaTeX_/.test(file));
  const mathFonts = fontFiles.filter((file) => /KaTeX_(Main-Regular|Math-Italic|Size[12]-Regular)/.test(file));
  const total = bytes(textFonts) + bytes(mathFonts);
  if (total > FONT_BUDGET_BYTES) {
    fail(`Fonts: ${(total / 1024).toFixed(0)} KB of text and common mathematics fonts; the budget is 200 KB.`);
  }
  return { pages: pages.length, fontKb: total / 1024 };
}

// ---------- 7. Figures are unchanged copies of the script outputs ----------

/**
 * Each SVG in public/figures/ must match, byte for byte, the file of the same
 * name in results/figures/, which a script in scripts/ drew from stored
 * results. results/ is not committed, so on a machine without it this check
 * is skipped and says so.
 */
function checkFigures() {
  const copies = join(WEB, "public/figures");
  const originals = join(WEB, "../results/figures");
  if (!existsSync(copies)) return "no figures";
  if (!existsSync(originals)) return "figures not compared (no results/figures/ here)";
  const names = readdirSync(copies);
  for (const name of names) {
    const original = join(originals, name);
    if (!existsSync(original)) {
      fail(`public/figures/${name}: no file of that name in results/figures/.`);
    } else if (!readFileSync(original).equals(readFileSync(join(copies, name)))) {
      fail(`public/figures/${name}: differs from results/figures/${name}. Copy it again.`);
    }
  }
  return `${names.length} figures match results/figures/`;
}

// ---------- 8. Drafts stay unpublished ----------

/** The ids of notes whose front matter says `draft: true`. */
function draftIds() {
  const dir = join(WEB, "src/content/notes");
  return readdirSync(dir)
    .filter((name) => name.endsWith(".mdx"))
    .filter((name) => {
      const front = readFileSync(join(dir, name), "utf8").split(/^---$/m)[1] ?? "";
      return /^draft:\s*true\s*$/m.test(front);
    })
    .map((name) => name.replace(/\.mdx$/, ""));
}

function checkDrafts() {
  const drafts = draftIds();
  for (const id of drafts) {
    const page = join(DIST, "notes", id, "index.html");
    if (!existsSync(page)) {
      fail(`notes/${id}/: the draft has no page.`);
      continue;
    }
    const html = readFileSync(page, "utf8");
    if (!html.includes('class="draft-mark"')) fail(`notes/${id}/: a draft must be marked as a draft on its page.`);
    if (!html.includes('<meta name="robots" content="noindex">')) fail(`notes/${id}/: a draft must ask not to be indexed.`);
    for (const listing of ["index.html", "notes/index.html"]) {
      const path = join(DIST, listing);
      if (existsSync(path) && readFileSync(path, "utf8").includes(`/notes/${id}/`)) {
        fail(`${listing}: links to the draft notes/${id}/, which is not published.`);
      }
    }
  }
  return drafts.length;
}

checkContrast();
const summary = checkPages();
const figures = checkFigures();
const drafts = checkDrafts();

if (problems.length > 0) {
  console.error(`check-site: ${problems.length} problem(s)\n`);
  for (const problem of problems) console.error(`  - ${problem}`);
  process.exit(1);
}
console.log(
  `check-site: ${summary.pages} pages pass (contrast, no JavaScript, links, wording, headings); fonts ${summary.fontKb.toFixed(0)} KB of 200 KB; ${figures}; ${drafts} draft(s) unlisted and marked.`,
);
