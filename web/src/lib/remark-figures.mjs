/**
 * Turns a figure written in a note as plain Markdown,
 *
 *     ![Alt text.](/figures/name.svg)
 *
 *     *Figure 1. What to notice.*
 *
 * into `<figure>` with the SVG drawn into the page and a `<figcaption>` that
 * ends with links to the script that drew it and to its findings
 * (docs/DESIGN.md sections 5 and 6). The note's own words are left exactly
 * as written: the caption is the italic paragraph after the image, unwrapped.
 *
 * The SVG is inlined rather than linked, so that it takes its colours and
 * fonts from the page's tokens and follows the dark theme and the print
 * stylesheet. Each figure has a phone version, name.narrow.svg, drawn at
 * half the width so its text stays legible; the stylesheet shows one of the
 * two. Only the plain elements scripts/svg_figure.py writes are accepted.
 *
 * It fails the build, rather than quietly showing a bare image, when an image
 * under /figures/ has no entry in src/data/figures.mjs, has no file (or no
 * phone version) in public/figures/, or is not followed by a "Figure N."
 * caption.
 */
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { FIGURES } from "../data/figures.mjs";

const PUBLIC_DIR = fileURLToPath(new URL("../../public/", import.meta.url));
const FIGURE_PATH = /^\/figures\/([^/]+)\.svg$/;
const CAPTION_START = /^Figure \d+\. /;

const SVG_ELEMENTS = new Set(["svg", "line", "polyline", "path", "circle", "rect", "text"]);
const SVG_ATTRIBUTES = new Set([
  "xmlns", "viewBox", "class", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "width", "height", "points", "d",
]);

const unescapeXml = (value) =>
  value.replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");

/**
 * Parses the SVG that scripts/svg_figure.py writes into a hast tree: one
 * <svg> holding flat, unnested marks, a <text> holding only text. Anything
 * else is refused, so nothing unexpected can reach the page.
 */
function parseSvg(source, where) {
  const tags = /<(\/?)([a-z]+)((?:\s+[A-Za-z0-9:-]+="[^"]*")*)\s*(\/?)>|([^<]+)/g;
  const stack = [];
  let root = null;
  for (const [, closing, name, attributeText, selfClosing, between] of source.matchAll(tags)) {
    if (between !== undefined) {
      if (stack.at(-1)?.tagName === "text") stack.at(-1).children.push({ type: "text", value: unescapeXml(between) });
      else if (between.trim()) throw new Error(`${where}: stray text in the SVG.`);
      continue;
    }
    if (!SVG_ELEMENTS.has(name)) throw new Error(`${where}: <${name}> is not allowed in a figure.`);
    if (closing) {
      if (stack.pop()?.tagName !== name) throw new Error(`${where}: </${name}> does not match.`);
      continue;
    }
    const properties = {};
    for (const [, key, value] of (attributeText ?? "").matchAll(/([A-Za-z0-9:-]+)="([^"]*)"/g)) {
      if (!SVG_ATTRIBUTES.has(key)) throw new Error(`${where}: attribute ${key} is not allowed in a figure.`);
      if (key === "class") properties.className = value.split(/\s+/);
      else if (key !== "xmlns") properties[key] = unescapeXml(value);
    }
    const node = { type: "element", tagName: name, properties, children: [] };
    if (name === "svg") {
      if (root) throw new Error(`${where}: more than one <svg>.`);
      root = node;
    } else if (!stack.length) throw new Error(`${where}: <${name}> outside the <svg>.`);
    else stack.at(-1).children.push(node);
    if (!selfClosing) stack.push(node);
  }
  if (!root || stack.length) throw new Error(`${where}: the SVG is not complete.`);
  return root;
}

/** The figure's SVG, marked as one image with the note's alt text. */
function readSvg(file, alt, className, where) {
  const path = `${PUBLIC_DIR}figures/${file}`;
  if (!existsSync(path)) throw new Error(`${where}: public/figures/${file} is missing.`);
  const root = parseSvg(readFileSync(path, "utf8"), `public/figures/${file}`);
  root.properties = { ...root.properties, className: [className], role: "img", ariaLabel: alt, focusable: "false" };
  return root;
}

const text = (value) => ({ type: "text", value });
const element = (tagName, properties, children = []) => ({
  type: `figure-${tagName}`,
  data: { hName: tagName, hProperties: properties },
  children,
});

/** The image alone in its paragraph, or null. */
function soleImage(node) {
  if (node?.type !== "paragraph" || node.children.length !== 1) return null;
  const [child] = node.children;
  return child.type === "image" && FIGURE_PATH.test(child.url) ? child : null;
}

/** The emphasised text of a caption paragraph, or null. */
function captionOf(node) {
  if (node?.type !== "paragraph" || node.children.length !== 1) return null;
  const [child] = node.children;
  if (child.type !== "emphasis") return null;
  const first = child.children[0];
  return first?.type === "text" && CAPTION_START.test(first.value) ? child.children : null;
}

/**
 * @param {{ repoUrl: string, branch?: string }} options
 */
export default function remarkFigures({ repoUrl, branch = "main" }) {
  const blob = (path) => `${repoUrl}/blob/${branch}/${path}`;

  return (tree, file) => {
    const where = file.path ?? "a note";
    const children = tree.children;
    for (let index = 0; index < children.length; index++) {
      const image = soleImage(children[index]);
      if (!image) continue;

      const name = FIGURE_PATH.exec(image.url)[1];
      const record = FIGURES[`${name}.svg`];
      if (!record) throw new Error(`${where}: /figures/${name}.svg has no entry in src/data/figures.mjs.`);
      const caption = captionOf(children[index + 1]);
      if (!caption) {
        throw new Error(`${where}: /figures/${name} must be followed by an italic "Figure N. ..." caption.`);
      }
      if (!image.alt) throw new Error(`${where}: /figures/${name} has no alt text.`);
      const art = {
        type: "figure-art",
        data: {
          hName: "div",
          hProperties: { className: ["figure-art"] },
          hChildren: [
            readSvg(`${name}.svg`, image.alt, "figure-wide", where),
            readSvg(`${name}.narrow.svg`, image.alt, "figure-narrow", where),
          ],
        },
        children: [],
      };

      const findingLinks = record.findings.flatMap((id, i) => [
        ...(i > 0 ? [text(", ")] : []),
        { type: "link", url: blob("docs/research/FINDINGS.md"), children: [text(id)] },
      ]);

      const figure = element("figure", { className: ["figure"] }, [
        art,
        element("figcaption", {}, [
          element("p", {}, caption),
          element("p", { className: ["figure-source"] }, [
            element("span", { className: ["label"] }, [text("Script")]),
            text(" "),
            { type: "link", url: blob(record.script), children: [text(record.script.replace(/^scripts\//, ""))] },
            text(" · "),
            element("span", { className: ["label"] }, [text("Findings")]),
            text(" "),
            ...findingLinks,
          ]),
        ]),
      ]);
      children.splice(index, 2, figure);
    }
  };
}
