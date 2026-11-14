import { execFileSync } from "node:child_process";

export const SITE_NAME = "Interlude";
export const REPO_URL = "https://github.com/hulagerushikesh/interlude";

export const NAV = [
  { path: "/", label: "Home" },
  { path: "/notes/", label: "Notes" },
  { path: "/question/", label: "The question" },
  { path: "/reading/", label: "Reading log" },
  { path: "/about/", label: "About" },
] as const;

/** Prefix an internal path with the configured base, so the site can live under a sub-path. */
export function href(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/$/, "");
  return `${base}${path}`;
}

export function arxivUrl(id: string): string {
  return `https://arxiv.org/abs/${id}`;
}

/** The commit the site was built from, so a reader can match a page to the code behind it. */
export function buildCommit(): string {
  const fromCi = process.env.GITHUB_SHA;
  if (fromCi) return fromCi.slice(0, 7);
  return execFileSync("git", ["rev-parse", "--short=7", "HEAD"], { encoding: "utf8" }).trim();
}

const DATE_FORMAT = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "long",
  year: "numeric",
  timeZone: "UTC",
});

/** "2026-11-14" -> "14 November 2026". Dates are stored as ISO strings and never parsed in local time. */
export function formatDate(iso: string): string {
  return DATE_FORMAT.format(new Date(`${iso}T00:00:00Z`));
}
