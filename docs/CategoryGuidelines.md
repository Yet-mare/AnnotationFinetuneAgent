# Category Guidelines (12 classes) — AnnotationFinetuneAgent

> Merged and refined from the two reference labelers:
> `Other40k_LLM_Labeling.py` (v4, old) and
> `Other40K_LLM_LabelingV5Score_pred123text.py` (v5, new, adds Conflict-Resolution
> Defaults + measured text-based hints). The per-class sections below are embedded
> verbatim into each `SubCategoryAgent`'s system prompt so every specialist judges
> against one shared standard.

The 12 categories: **Caption, Footnote, Formula, List-item, Page-footer,
Page-header, Picture, Section-header, Table, Text, Title, Paragraph**
(+ internal `Unknown` for false detections that must be discarded).

**Text super-class** (OCR is run on these): Paragraph, Page-footer, Page-header,
Section-header, List-item, Footnote, Caption, Title, Text.
**Non-text** (no plain-text OCR): Table, Formula, Picture.

---

## Conflict-Resolution Defaults (apply BEFORE per-class rules)

These empirical tie-breakers override per-class instinct when two classes are both
plausible.

0. **Hallucination guard** — output a box ONLY for a real, visible layout element.
   Do NOT create boxes for printer/registration/crop marks, decorative rules,
   borders/frames, watermarks, blank space, scanning noise, or sub-pixel specks
   (area < 0.1% of page). When unsure about a tiny artifact → omit (preferred) or
   `Unknown`. Never promote an artifact to Picture/Text just to label it.

1. **Title vs Section-header → decide by PAGE POSITION.** Title is essentially a
   first-page-only class.
   - `is_first_page = no` → NO Title; the most prominent heading is Section-header
     (or Page-header for a small repeated running head).
   - `is_first_page = yes` → the single most prominent top heading naming the whole
     document IS the Title (even if abstract/authors/body start right below).
     Everything else emphasized → Section-header.
   Never label dates, edition lines, author names, journal-section labels
   ("EDITORIAL"), form fields, or logos as Title. Group a multi-line title into ONE box.

2. **Picture is reserved for real graphical content** (photo, chart, plot, diagram,
   recognizable logo, signature, QR/barcode, flowchart, sketch), area ≥ 0.3% of page
   unless a nameable logo/icon. Thin/small/blank-looking → prefer Text or omit,
   never Picture. Top-margin narrow items → Page-header; bottom-margin narrow
   content-free → omit; corner marks → omit.

3. **Footnote vs Page-footer — content wins over position.**
   - **Page-footer** only for non-content boilerplate: page number, copyright,
     document ID, revision date, repeating header/footer string, institutional line.
   - **Footnote** if it explains/cites/defines/elaborates body content — regardless
     of a visible reference mark. May appear as a left/right marginal vertical strip.
   - "Page 5 of 12" → Page-footer; "¹ Smith et al. (2019) report…" → Footnote.

4. **Box-granularity tie-breakers.** Prefer smaller boxes only when sub-regions are
   visually independent; if they share axes / a coordinate frame / form one
   inseparable visual, use the larger box. Never invent sub-boxes no model proposed.

5. **Unknown is the last resort** — only when a box covers no readable text, no
   graphic, and no meaningful content.

**OCR-text usage.** Use the box's `ocr_text` mainly to *read the words* and resolve
genuinely ambiguous cases. Two high-precision text rules exist: a **Table
HTML-markup override** (§Table) and a **Caption-prefix hint** (§Caption). Otherwise
do NOT switch class merely because text starts with a bullet/number/footnote
symbol/LaTeX delimiter — measured on 5k pages these markers are weak predictors.

---

## 1. Formula
Standalone mathematical expression, or any box where the **majority of content is
math notation** (∑, ∫, =, fractions, super/subscripts, matrices, Greek letters).
- Visually separated from prose; often centered; an equation number "(1)" at the
  right margin is part of the Formula box.
- NOT inline math inside a running sentence (stays with the Paragraph/Text box).
- Algorithm/pseudocode (`for`, `while`, `if`, `return`) → Text/Picture, NOT Formula.
- Chemical equations using chemical notation → Formula (need specialized OCR).
- Key rule: a box that is mostly formulas (even with a leading bullet/number/prefix)
  → **Formula** (routed to math OCR).
- Large-vs-small: if lines form a derivation chain (each starts with `=`,`⇒`,`≤`…)
  prefer the large box; if independent, prefer the smaller boxes that still cover all.

## 2. Caption
Short descriptive text identifying/explaining a specific table or picture.
- Spatially adjacent (usually directly above/below, occasionally beside) its
  picture/table, and OUTSIDE that picture/table box. One caption box per figure/table.
- Often starts with "Figure/Fig./Table/Chart/Scheme/Plate/Photo/Diagram/Source:/Note:"
  (+ number). Typically 1–3 lines.
- **Caption-prefix hint (supporting evidence):** if `ocr_text` begins with one of the
  above prefixes and is short → strong support for Caption.
- A Caption must *describe* its visual. Data values, specs, legends, UI steps,
  contact info, ads, full body sentences, or a bare marker with no words ("(a)","B.")
  → Text/Paragraph, NOT Caption. ("(a) Input image" IS a Caption.)
- Text printed inside a graphic (axis labels, legends, in-figure codes) stays part of
  the Picture. Section headers above a figure ("3.2 Results") → Section-header.

## 3. Picture
Any non-textual visual block: photos, charts, plots, diagrams, recognizable logos,
QR codes, signatures, chemical structures, hand-drawn sketches.
- **Include** internal axis labels/legends/annotations inside the box; exclude the
  external caption. A whole slide page → Picture. Certificates/forms → Table, NOT Picture.
- **Exclude (no hallucination):** printer/registration/crop/corner marks; tiny boxes
  (<0.3% page) unless a nameable logo/icon; top-margin narrow chrome → Page-header,
  bottom-margin narrow chrome → Page-footer/omit; decorative rules, borders, frames;
  watermarks/faint stamps/background tints; blank/whitespace; separators under
  headings/above footnotes; inline icons inside a paragraph (keep in Paragraph);
  text-only regions.
- Granularity: composite sub-figures (a)(b)(c) sharing NO axes → box each; shared
  axes/frame/one inseparable visual → one box. Never invent sub-Picture boxes.

## 4. Table
Structured row-column data where alignment matters.
- Clear column alignment, multiple rows/cols; gridlines optional; forms count.
- Must contain real text; exclude the caption from the box.
- Certificates with structured fields → Table. Cross-page/truncated tables still Table.
- Borderless tables qualify with a header row / repeated aligned columns / TOC-like
  columns.
- **OCR table-markup override (near-certain):** if any source's text for the region
  starts with `<table` (case-insensitive) or contains `<fcel>`/`<nl>`, label **Table**
  and do not split/relabel — ~100% precision on 5k pages; overrides position, size,
  gridlines, and other sources' labels.
- Key rule: if plausibly Table or another class, prefer **Table** (specialized OCR).

## 5. Title (STRICT rare-class gate)
The single main title of an entire document.
- **T1 First-page evidence (decisive):** `is_first_page = yes`. If `no`, output NO
  Title (prominent heading is Section-header, or Page-header for a repeated running
  head). Need not be a blank cover.
- **T2 Most-prominent top heading** naming the whole document; pick exactly ONE.
- **T3 Short topic form** (1–3 lines); group multi-line into ONE box; never pull
  authors/dates/edition/metadata/section labels into it.
- If any condition fails → NOT Title (almost always Section-header). Section names
  like "1. Introduction", "Abstract", "Chapter 3", "References", "Appendix A" are
  Section-header even on page 1. A title re-appearing on later pages is Page-header/
  Section-header, not Title.

## 6. Section-header
Introduces a new section/subsection — a structural divider.
- Own line, visually emphasized (bold/larger/colored/underlined); often numbered
  (1., 2.1, A., III, Chapter 3, §2) but unnumbered qualifies if distinct; short
  phrase (>2 lines → Title/Paragraph).
- **Structural-keyword hint (high precision):** if the *entire* text is exactly one
  of Abstract/Introduction/References/Bibliography/Acknowledgements/Conclusion(s)/
  Discussion/Methods/Results/Appendix (+ optional short number/letter) standing alone
  → almost certainly Section-header.
- One box per heading (keep multi-line/bilingual heading together; don't merge two
  headings). NOT: "Figure 1."/"Table 2:" identifiers (→ Caption), long bold prose
  (→ Paragraph), short metadata fragments ("Date: …","Confidential","Page 3 of 10")
  (→ Text/Page-*), body-font numbered list items (→ List-item), table column headers
  (part of Table), inline bold emphasis inside a paragraph.

## 7. List-item
Single entry in a bulleted/numbered list, primarily plain text.
- **Mandatory marker (hard gate):** must begin with a visible marker — bullet
  (•,-,*,▪,►,◦,➤,●), number (1., 2), (1)), letter (a., A), (i)), checkbox (☐,☑), or
  bracket-number ([1],[2]). No marker → NOT List-item.
- Each item = its own box (don't merge the whole list); nested sub-items still
  List-item. A box with ONLY a marker and no words → Text.
- vs Section-header: SH is emphasized & structural; List-item is body-font in a
  sequence. vs Paragraph: no marker + continuous prose → Paragraph. Bibliography
  entries "[1] Smith…" → List-item. If the item is mostly a math expression → Formula.

## 8. Page-header
Repeated running content in the topmost ~8–10% of the page — running title,
abbreviated doc name, chapter/section name, page number, date, confidentiality
notice, company/journal logo line.
- Usually smaller/lighter font; single line (rarely two); relies on pred agreement +
  position/style (repetition can't be seen on one page).
- A page number alone at the TOP → Page-header. vs Title (Title is bigger, first-page
  main). vs Section-header (SH is in-body structural). Ambiguous single metadata
  fragment at top → Text unless preds agree on Page-header.

## 9. Page-footer
Repeated running content in the bottommost ~8–10% — page numbers, copyright,
document IDs, revision dates, short institutional lines.
- Usually smaller font, centered/right; single line.
- **Bare page-number override (measured):** if `ocr_text` is only digits/Roman
  numerals (optionally in dashes/parens, e.g. `- 5 -`, `(12)`, `iv`) AND center is in
  the bottom ~12% → Page-footer (~98% precision). A very short (≤~12 char) bottom-margin
  line NOT starting with a footnote marker (*,†,‡,§,superscript digit) → Page-footer
  (~88%). If a footnote reference marker IS present, defer to Footnote-vs-Page-footer
  visual rules.
- vs Footnote: content wins (CR-Default #3). vs Page-header: bottom vs top margin.

## 10. Footnote
Explanatory/supplementary note at the bottom OR left/right margin, tied (often
invisibly) to a body reference.
- Lower page or a vertical marginal strip (narrow w, tall h); often preceded by a
  thin rule; smaller font; explains/defines/cites/qualifies body content;
  page-specific (not repeated boilerplate).
- Reference marks (*,†,‡,§,¹,²,[1]) are strong support but NOT required.
- Multiple footnotes → each its own box; prefer smaller boxes if no content missed.
- vs Page-footer (CR-Default #3): explanatory/citational/page-specific → Footnote;
  boilerplate metadata → Page-footer. vs Caption: Caption is attached to a figure/
  table. vs Paragraph: no ref mark + continuous prose flowing from body → Paragraph.
  vs List-item: bibliography entries → List-item. The separator rule is not a box.

## 11. Paragraph
Multi-line continuous prose forming a coherent narrative.
- **Minimum-lines (hard gate):** must be ≥ 2 visual lines. A single line → Text/
  Caption/other, NEVER Paragraph. No exceptions.
- Normal body font (not bold/enlarged/underlined → that's Section-header).
  Page-unique (not repeated).
- **Splitting:** if prose is interrupted by a formula/table/picture/section header,
  split into separate Paragraphs above/below; a resulting single-line fragment → Text.
- vs Text: shuffle test — reorderable independent lines → Text; logical flow → Paragraph.
  Abstract body prose → Paragraph (the word "Abstract" itself → Section-header).
- Embedded small inline icons stay inside the Paragraph (don't split them out).

## 12. Text (lowest priority — default fallback)
Short standalone fragments not fitting the 11 specific classes. Use only after ruling
out all others.
- Typical: author names, affiliations, emails, dates, keywords, "Draft"/"Revised"
  stamps, single-line metadata, DOI/ISSN/ISBN, addresses, editor names, submission
  dates, watermark-like overlays ("SAMPLE","PREPRINT").
- May be multi-line but lines are semantically independent (shuffle test → Text).
- A line starting with a real list marker (+ words) → List-item; bold structural
  heading → Section-header; box granularity prefers smaller boxes if nothing missed.
- Algorithm/pseudocode or code/command snippets shown as plain text → Text.

## 13. Unknown (false-positive filter — internal only)
Use ONLY when highly confident the box is a false detection (blank/whitespace, noise,
corrupted glyphs, a duplicate with IoU > 0.8 of a better box, or a decorative rule).
Any readable text → Text (not Unknown). Any visible graphic/logo → Picture. When in
doubt, assign the most plausible class (default Text). Unknown boxes are discarded.
