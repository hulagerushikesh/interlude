/**
 * The notes the project has committed to writing, from docs/PROJECT_SPEC.md
 * section 5, and the dated record shown on the home page, from
 * docs/PROGRESS.md and docs/DECISIONS.md. Update these when those change.
 */

export type NoteType = "Study note" | "Reproduction" | "Finding" | "Set aside";

export interface Source {
  authors: string;
  title: string;
  year: number;
  arxivId: string;
}

export interface PlannedNote {
  id: string;
  type: NoteType;
  /** What the note will say, in the spec's words. */
  subject: string;
  state: "Not started" | "Study under way; note not written" | "Finding recorded; note not written";
  sources?: Source[];
}

export const SOURCES = {
  bonnaire: {
    authors: "Bonnaire, Urfin, Biroli and Mézard",
    title: "Why diffusion models don't memorize: the role of implicit dynamical regularization in training",
    year: 2025,
    arxivId: "2505.17638",
  },
  biroli: {
    authors: "Biroli, Bonnaire, de Bortoli and Mézard",
    title: "Dynamical regimes of diffusion models",
    year: 2024,
    arxivId: "2402.18491",
  },
  handke: {
    authors: "Handke, Stančević, Koulischer, Demeester and Ambrogioni",
    title: "The entropic signature of class speciation in diffusion models",
    year: 2026,
    arxivId: "2602.09651",
  },
  kamb: {
    authors: "Kamb and Ganguli",
    title: "An analytic theory of creativity in convolutional diffusion models",
    year: 2025,
    arxivId: "2412.20292",
  },
  marion: {
    authors: "Marion and Wu",
    title: "Understanding diffusion models requires rethinking (again) generalization",
    year: 2026,
    arxivId: "2605.06077",
  },
  urfin: {
    authors: "Urfin, Bonnaire, Biroli and Mézard",
    title: "Double descent and malign overfitting in diffusion models",
    year: 2026,
    arxivId: "2609.26392",
  },
  favero: {
    authors: "Favero, Sclocchi and Wyart",
    title: "Bigger isn't always memorizing: early stopping overparameterized diffusion models",
    year: 2025,
    arxivId: "2505.16959",
  },
  latourelle: {
    authors: "Latourelle-Vigeant, Chewi, Pooladian, Sous and Misiakiewicz",
    title:
      "Generalization, memorization, and overfitting for diffusion models trained in the lazy high-dimensional regime",
    year: 2026,
    arxivId: "2608.23938",
  },
} satisfies Record<string, Source>;

export const PLANNED_NOTES: PlannedNote[] = [
  {
    id: "U1",
    type: "Study note",
    subject: "What a Gaussian mixture is and why it is a useful test bed",
    state: "Study under way; note not written",
  },
  { id: "U2", type: "Study note", subject: "How data turns into noise", state: "Not started" },
  { id: "U3", type: "Study note", subject: "What a diffusion model is trained to do", state: "Not started" },
  {
    id: "U4",
    type: "Study note",
    subject: "The copying solution, and why it is the exact minimiser",
    state: "Not started",
  },
  { id: "U5", type: "Study note", subject: "Generating samples, start to finish", state: "Not started" },
  {
    id: "R1",
    type: "Reproduction",
    subject:
      "Sampling with the exact copying score returns training points; with the true score it returns new points",
    state: "Finding recorded; note not written",
    sources: [SOURCES.kamb],
  },
  {
    id: "R2",
    type: "Reproduction",
    subject:
      "Two training timescales on a Gaussian mixture: a generalisation time that does not depend on the size of the training set, and a memorisation time that grows roughly in proportion to it",
    state: "Finding recorded; note not written",
    sources: [SOURCES.bonnaire],
  },
  {
    id: "R3",
    type: "Reproduction",
    subject:
      "The time during generation when a sample commits to one of two classes, and how that time moves with dimension",
    state: "Not started",
    sources: [SOURCES.biroli, SOURCES.handke],
  },
];

/**
 * The home page's status box, from docs/PROGRESS.md (Phase 3 and 4 lists and
 * the session log, 30 December 2026). The findings line is read from
 * docs/research/FINDINGS.md at build time instead (src/lib/docs.ts).
 */
export const STATUS = {
  phase: "4, writing up; Gate G2 passed on 30 December 2026",
  experiments: "Reproductions R1 and R2 and all three hypotheses tested; no more training planned",
  notes: "One draft, on H2; none published",
};

export interface LogEntry {
  date: string;
  text: string;
}

/** Newest first. Each entry is a fact of record in docs/PROGRESS.md or docs/DECISIONS.md. */
export const LOG: LogEntry[] = [
  {
    date: "2026-12-30",
    text: "First note drafted: sample quality gets worse, then better, on the way to copying (H2). Not published.",
  },
  {
    date: "2026-12-30",
    text: "Every finding has passed an independent sceptic check. Figures drawn, each by its own script from stored results.",
  },
  {
    date: "2026-12-30",
    text: "Gate G2 passed on H2: the dip in quality and its recovery by copying held on fresh seeds in three settings, and, for the dip, in a wider network on denser checkpoints. H1 not supported; H3 not testable as planned. Writing up begins.",
  },
  {
    date: "2026-12-16",
    text: "H1 not supported in this setting: no one-knob smoothing of the training set describes the network better than a mix of the true and copying scores, except narrowly at the smallest training set.",
  },
  {
    date: "2026-11-27",
    text: "Gate G1 passed: reproduction R2 holds in kind in 16 dimensions. Copying starts later in proportion to the size of the training set; good samples barely wait for it.",
  },
  {
    date: "2026-11-15",
    text: "Reproduction R1: sampling with the exact copying score returns training points; with the exact true score it gives new points.",
  },
  {
    date: "2026-11-14",
    text: "Study unit U1 (probability) begun. Its note is not written yet.",
  },
  {
    date: "2026-11-14",
    text: "Instruments in place: the three reference scores, each tested against automatic differentiation of its log density, and a results store that never overwrites a run. No network has been trained.",
  },
  {
    date: "2026-11-14",
    text: "Gate G0 decided: the three gaps in the literature are open or partly open, and the work goes ahead with narrowed hypotheses.",
  },
  {
    date: "2026-11-13",
    text: "Project started. Reading of prior work begun.",
  },
];
