/**
 * Turns a figure written in a note as plain Markdown,
 *
 *     ![Alt text.](/figures/name.png)
 *
 *     *Figure 1. What to notice.*
 *
 * into `<figure>` with an `<img>` that carries its size and a `<figcaption>`
 * that ends with links to the script that drew it and to its findings
 * (docs/DESIGN.md sections 5 and 6). The note's own words are left exactly
 * as written: the caption is the italic paragraph after the image, unwrapped.
 *
 * It fails the build, rather than quietly showing a bare image, when an image
 * under /figures/ has no entry in src/data/figures.mjs, has no file in
 * public/figures/, or is not followed by a "Figure N." caption.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import { FIGURES } from "../data/figures.mjs";

const PUBLIC_DIR = fileURLToPath(new URL("../../public/", import.meta.url));
const FIGURE_PATH = /^\/figures\/([^/]+\.png)$/;
const CAPTION_START = /^Figure \d+\. /;

/** Width and height of a PNG, read from its header (bytes 16 to 23). */
function pngSize(path) {
  const header = readFileSync(path).subarray(0, 24);
  if (header.toString("latin1", 1, 4) !== "PNG") throw new Error(`${path} is not a PNG file.`);
  return { width: header.readUInt32BE(16), height: header.readUInt32BE(20) };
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
 * @param {{ base?: string, repoUrl: string, branch?: string }} options
 */
export default function remarkFigures({ base = "/", repoUrl, branch = "main" }) {
  const prefix = base.replace(/\/$/, "");
  const blob = (path) => `${repoUrl}/blob/${branch}/${path}`;

  return (tree, file) => {
    const where = file.path ?? "a note";
    const children = tree.children;
    for (let index = 0; index < children.length; index++) {
      const image = soleImage(children[index]);
      if (!image) continue;

      const name = FIGURE_PATH.exec(image.url)[1];
      const record = FIGURES[name];
      if (!record) throw new Error(`${where}: /figures/${name} has no entry in src/data/figures.mjs.`);
      const caption = captionOf(children[index + 1]);
      if (!caption) {
        throw new Error(`${where}: /figures/${name} must be followed by an italic "Figure N. ..." caption.`);
      }
      if (!image.alt) throw new Error(`${where}: /figures/${name} has no alt text.`);
      const { width, height } = pngSize(`${PUBLIC_DIR}figures/${name}`);

      const findingLinks = record.findings.flatMap((id, i) => [
        ...(i > 0 ? [text(", ")] : []),
        { type: "link", url: blob("docs/research/FINDINGS.md"), children: [text(id)] },
      ]);

      const figure = element("figure", { className: ["figure"] }, [
        element("img", {
          src: `${prefix}/figures/${name}`,
          alt: image.alt,
          width,
          height,
          loading: "lazy",
          decoding: "async",
        }),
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
