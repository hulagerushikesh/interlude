/**
 * The project's documents under docs/ are the source of truth. The site reads
 * a few facts straight from them at build time, so a page cannot drift from
 * the record. If a document changes shape, the build fails with a message
 * that says what was expected.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

// Astro runs from web/; the documents live one level up.
const REPO_ROOT = resolve(process.cwd(), "..");

function readDoc(relativePath: string): string {
  const path = resolve(REPO_ROOT, relativePath);
  try {
    return readFileSync(path, "utf8");
  } catch (cause) {
    throw new Error(`Could not read ${relativePath}. Run the site commands from web/.`, { cause });
  }
}

export interface PaperRead {
  /** Authors and short name, as recorded. */
  paper: string;
  arxivId: string;
  /** How much of it was read. */
  depth: string;
  /** True if the paper was in the original plan (spec section 2.1); false if found by following citations. */
  planned: boolean;
}

const READING_FILE = "docs/research/RELATED_WORK.md";
const READING_HEADING = "## Reading status at a glance";
const ARXIV_ID = /^\d{4}\.\d{4,5}$/;

/** The table of papers read, from the related-work file. */
export function papersRead(): PaperRead[] {
  const text = readDoc(READING_FILE);
  const start = text.indexOf(READING_HEADING);
  if (start === -1) {
    throw new Error(`${READING_FILE}: heading "${READING_HEADING}" not found.`);
  }
  // The table is the first run of lines starting with "|" after the heading.
  const tableLines: string[] = [];
  for (const raw of text.slice(start + READING_HEADING.length).split("\n")) {
    const line = raw.trim();
    if (line.startsWith("|")) tableLines.push(line);
    else if (tableLines.length > 0) break;
  }

  // Drop the header row and the |---| separator.
  const rows = tableLines.slice(2).map((line) =>
    line
      .replace(/^\||\|$/g, "")
      .split("|")
      .map((cell) => cell.trim()),
  );
  if (rows.length === 0) {
    throw new Error(`${READING_FILE}: the reading table is empty.`);
  }

  return rows.map((cells, index) => {
    const [paper, arxivId, depth] = cells;
    if (cells.length !== 3 || !paper || !arxivId || !depth || !ARXIV_ID.test(arxivId)) {
      throw new Error(`${READING_FILE}: reading table row ${index + 1} is not "paper | arXiv id | depth".`);
    }
    const planned = !/\(new\)\s*$/.test(paper);
    return { paper: paper.replace(/\s*\(new\)\s*$/, ""), arxivId, depth, planned };
  });
}

export interface FindingsCount {
  /** Findings recorded, not counting the F-000 template. */
  recorded: number;
  /** Of those, how many have passed the sceptic check (with or without changed wording). */
  scepticPassed: number;
}

const FINDINGS_FILE = "docs/research/FINDINGS.md";

/** How many findings are recorded, and how many have passed the sceptic check. */
export function findingsCount(): FindingsCount {
  const text = readDoc(FINDINGS_FILE);
  const sections = text.split(/^## (?=F-\d{3} )/m).slice(1);
  const findings = sections.filter((section) => !section.startsWith("F-000 "));
  if (findings.length === 0) {
    throw new Error(`${FINDINGS_FILE}: no "## F-NNN" sections found.`);
  }
  let scepticPassed = 0;
  for (const section of findings) {
    const id = section.slice(0, 5);
    const status = /^Status: (.+)$/m.exec(section)?.[1];
    if (!status) throw new Error(`${FINDINGS_FILE}: ${id} has no "Status:" line.`);
    if (status.startsWith("sceptic-passed")) scepticPassed += 1;
  }
  return { recorded: findings.length, scepticPassed };
}

/**
 * "Not testable": the hypothesis could not be read as planned in this harness,
 * which is different from being tested and failing ("Not supported") or set
 * aside ("Dropped"). Used for H3 after Gate G2 (D-040).
 */
export type HypothesisStatus = "Open" | "Supported" | "Not supported" | "Not testable" | "Dropped";

export interface HypothesesRecord {
  version: string;
  /** Status of each hypothesis, keyed by "H1", "H2", "H3". */
  status: Record<string, HypothesisStatus>;
}

const HYPOTHESES_FILE = "docs/research/HYPOTHESES.md";
// The recorded "**Status.**" line must start with one of these, exactly as
// written, for example "Not testable as planned (on fresh points) ...".
const STATUSES: HypothesisStatus[] = ["Not supported", "Not testable", "Supported", "Dropped", "Open"];

/** The version in force and each hypothesis's recorded status. */
export function hypothesesRecord(): HypothesesRecord {
  const text = readDoc(HYPOTHESES_FILE);
  const version = /^Version (\d+\.\d+),/m.exec(text)?.[1];
  if (!version) {
    throw new Error(`${HYPOTHESES_FILE}: no "Version N.N," line found.`);
  }

  const status: Record<string, HypothesisStatus> = {};
  const sections = text.split(/^## (?=H\d+\. )/m).slice(1);
  for (const section of sections) {
    const id = /^(H\d+)\. /.exec(section)?.[1];
    const recorded = /^\*\*Status\.\*\* (.+)$/m.exec(section)?.[1];
    const match = STATUSES.find((s) => recorded?.startsWith(s));
    if (!id || !match) {
      throw new Error(`${HYPOTHESES_FILE}: a hypothesis section has no recognisable "**Status.**" line.`);
    }
    status[id] = match;
  }
  return { version, status };
}
