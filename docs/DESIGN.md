# Interlude: website design rules

Read this before writing any file under `web/`. These rules exist because sites assembled from default components all look alike, and readers have learned to distrust that look.

No list of rules guarantees a good site. Real content and a person making the final calls do most of the work. Treat the checklist in section 9 as a floor.

---

## 1. The idea

The site is a research notebook made public: a set of notes, each of which states one result, shows the derivation or the experiment behind it, and says what it does not show. The model is a well-set physics lecture note, not a product page.

Three consequences:

1. Mathematics and figures are first-class. They are set with the same care as the text, and a reader can check every one.
2. Every note says what kind of thing it is: a study note, a reproduction of someone else's result, a finding of our own, or a note on an idea that was set aside.
3. Nothing decorates. If an element carries no information, remove it.

---

## 2. Typography

| Role | Family (first choice) | Use |
|---|---|---|
| Reading text and headings | STIX Two Text | Body, headings, captions. Chosen because its companion mathematics face matches it. |
| Mathematics | KaTeX, rendered at build time, sized to match the body text | Inline and displayed equations |
| Data and code | IBM Plex Mono | Numbers in tables, axis labels, code, dates |
| Interface labels | IBM Plex Sans Condensed | Navigation, table headers, note-type labels |

Rules:
- Body 18px on desktop, 17px on phones, line height 1.6, measure 60 to 68 characters.
- Headings are the same serif at larger sizes, regular or semibold. No display typeface, no all-caps headings.
- Interface labels may be uppercase at 12 to 13px with slight tracking. This is the only place uppercase appears.
- Numbers use tabular figures, are right-aligned in tables and carry units.
- A modular scale with ratio 1.25: 13, 16, 18, 22, 28, 35, 44.
- Fonts are self-hosted, subset, open licence. Check that inline mathematics sits on the text baseline and matches the x-height; adjust the KaTeX scale until it does.
- Do not use Inter, Geist, Poppins, Space Grotesk or a system-font stack for body text.

---

## 3. Mathematics

- Rendered at build time. A content page ships no mathematics JavaScript.
- Displayed equations are left-aligned with a fixed indent, not centred. Equations referred to later carry a number in the right margin.
- Every symbol is defined in words the first time it appears on a page. Each note that uses more than a few symbols ends with a short notation table.
- Notation is the same across the whole site and matches the code and the spec.
- A wide equation scrolls sideways inside its own block on a phone. The page never scrolls sideways.
- Each displayed equation has a plain-text reading for screen readers.
- Derivations show the steps. A step that is skipped says what was skipped.
- Statements are marked by status in interface type: "Derived here", "Checked numerically", or "From [source], eq. N".

---

## 4. Colour

Paper and ink, plus one accent with one meaning.

```css
:root {
  --paper:      #F7F4EE;
  --paper-sunk: #EEEAE0;
  --ink:        #1B1A17;
  --ink-soft:   #6B675E;
  --rule:       #D8D3C6;
  --learned:    #B43A0E;  /* what the trained network does, and nothing else */
  --true:       #1B1A17;  /* the true distribution or score: solid ink */
  --copy:       #2F5D8A;  /* the copying (training-set) solution */
  --smooth:     #6B675E;  /* smoothed references: grey, dashed */
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper:      #171612;
    --paper-sunk: #201F1A;
    --ink:        #ECE8DD;
    --ink-soft:   #A39E92;
    --rule:       #37352E;
    --learned:    #F0703A;
    --true:       #ECE8DD;
    --copy:       #7FAEDB;
    --smooth:     #A39E92;
  }
}
```

Rules:
- In every figure on the site, the trained network is `--learned`, the true answer is solid ink, the copying solution is `--copy`, and smoothed references are dashed grey. The same four meanings everywhere, so a reader learns them once.
- `--learned` is never used for links, buttons or decoration.
- Links are ink with an underline.
- No gradients. No purple, indigo or violet. No tinted section backgrounds.
- Check every text and background pair for WCAG AA contrast in both themes during the build. The values above are starting points and have not been machine-checked.

---

## 5. Layout

- A 12-column grid, content left-aligned, maximum width about 1,120px.
- Reading text sits in a column 7 or 8 columns wide. The remaining columns are a margin for side notes, equation numbers, figure captions and citations. On phones the margin content drops below its paragraph.
- Figures may break out to full width. Text never does.
- Sections are separated by white space and a hairline rule, never by boxes.
- No cards. No drop shadows. Corner radius 0.
- Tables use horizontal hairlines only, with a sunk header row.
- Figures, tables and equations are numbered. Captions say what to notice.
- Spacing comes from one scale: 4, 8, 12, 16, 24, 32, 48, 72, 112.

---

## 6. Figures

Static figures are produced by the project's Python scripts and exported as SVG, with fonts and colours taken from the same tokens. A figure is a research output: it has a script, a config and a commit behind it.

- Label lines directly. Use a legend only when direct labels cannot fit.
- Axes carry names and units ("training steps", "noise level", "distance to true distribution"). Tick labels in mono. Log axes are labelled as log.
- Show every seed as a thin line and the mean as a thicker one, or show a band; say which in the caption.
- Do not rely on colour alone: the four series meanings also differ in dash pattern.
- Small multiples share axes, and the caption says so.
- Each figure links to its data file and the script that drew it.
- At most one interactive figure per note, and only where moving a control teaches something a static figure cannot (for example a slider over training time showing the learned score field in 2D). It must be operable by keyboard and have a static fallback image.
- No 3D, no pie charts, no animated drawing of lines, no decorative animation.

---

## 7. Writing

- The first paragraph of every note says what the result is, in plain words, before any equation.
- Each note carries a header line: its type (Study note, Reproduction, Finding, Set aside), the date, and for findings their status.
- A reproduction says what was matched and what was not, and links to the original paper.
- A finding states its settings, the number of seeds, and its limits, and links to its entry in the findings file.
- "Limits" is a section in every reproduction and finding.
- Prefer a number with its spread to an adjective.
- Cite with author, title, year and a link; quote equation and section numbers when relying on a result.
- Never write "we prove" for something that was checked numerically.
- Banned words and phrases: groundbreaking, revolutionary, novel framework, state-of-the-art, unlock, "the future of", "it is well known that" without a citation.
- No exclamation marks. No emoji.
- No placeholder text is ever committed.

---

## 8. Things that must not appear

- A centred hero with a large headline and buttons
- A grid of feature cards with icons
- Gradient text or backgrounds, glowing blobs, glass or blur panels
- Sparkle, rocket or lightning icons; pill badges
- Generated or stock illustrations; decorative images of any kind
- Animated counters, scroll-triggered fade-ins, parallax
- A newsletter pop-up, a sign-up wall, a pricing table
- A dark navy and purple colour scheme
- Default component-kit styling left untouched

---

## 9. Pages, build rules and checklist

| Page | Contents |
|---|---|
| Home | Two or three sentences on the research question. The most recent finding or note with one figure. A dated list of all notes with their type. Links to code and paper. |
| Notes | The index, filterable by type. Each note is one page. |
| The question | The research question, the hypotheses with their current status, and what would count as an answer. Updated as the work goes. |
| Reading log | The weekly literature watch: date, search terms, papers with one line each. |
| About | Who writes this, that it is self-funded and done part-time, how to report an error, how to get in touch. |

Engineering:
- Astro, static output, free static hosting. Content pages ship no JavaScript except an interactive figure where one exists.
- Page budget: under 60 KB of JavaScript, under 200 KB of fonts, largest contentful paint under 2 s on a mid-range phone.
- Hand-written CSS using the tokens. No utility framework and no component kit.
- Semantic HTML: one `h1`, ordered headings, `figure` and `figcaption`, real tables.
- Full keyboard access, visible focus states, `prefers-reduced-motion` respected.
- A print stylesheet, so a note prints cleanly as a paper would.

Process:
1. Write `web/src/styles/tokens.css` first and nothing else.
2. Build one real note end to end, with real equations and one real figure.
3. Take screenshots at 375, 768 and 1,440 pixels wide in both themes, and one print preview. Review against the checklist before building any other page.
4. Show the screenshots to the owner before continuing.

Checklist for every page:
- [ ] Does it read well printed in black and white?
- [ ] Is the accent colour used only for the trained network?
- [ ] Is every symbol defined on the page?
- [ ] Does inline mathematics sit on the baseline and match the text size?
- [ ] Does every figure name its axes, show the spread across seeds, and link to its data and script?
- [ ] Does every number come from a finding with status "published"?
- [ ] Is there anything from section 8 on the page?
- [ ] Is there any element that carries no information? Remove it.
- [ ] Does it pass AA contrast in both themes and work by keyboard alone?
- [ ] Does no equation or table cause the page to scroll sideways on a phone?
