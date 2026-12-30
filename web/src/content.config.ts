import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { z } from "astro/zod";

/**
 * A note is one page that states one result. Its header line (type, date,
 * and for findings a status) is required by docs/DESIGN.md section 7, so the
 * schema refuses a note without it.
 */
const notes = defineCollection({
  loader: glob({ pattern: "**/*.mdx", base: "./src/content/notes" }),
  schema: z
    .object({
      title: z.string().min(1),
      type: z.enum(["Study note", "Reproduction", "Finding", "Set aside"]),
      /** ISO date, for example 2026-11-14. */
      date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/),
      /** The result in plain words, before any equation. Shown in lists. */
      summary: z.string().min(1),
      /** Findings only: the status recorded in docs/research/FINDINGS.md. */
      status: z.enum(["exploratory", "replicated", "sceptic-passed", "published", "withdrawn"]).optional(),
      /** The planned note this fulfils, for example "U1" or "R2". */
      fulfils: z.string().optional(),
      /**
       * A draft is built at its own address and marked as a draft there, but
       * is not listed as published or shown as the latest note, and asks
       * search engines not to index it. Remove the line to publish.
       */
      draft: z.boolean().default(false),
    })
    .refine((note) => note.type !== "Finding" || note.status !== undefined, {
      message: "A finding must carry its status from docs/research/FINDINGS.md.",
    }),
});

export const collections = { notes };
