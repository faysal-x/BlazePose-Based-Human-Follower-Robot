# Word Setup Checklist — AI-Based Human-Following Car

Use with `UGV_Report_Revised.md`. Work top to bottom; steps 1–4 take about 20 minutes.

## 1. Document and page setup

1. New document → **Layout ▸ Size ▸ A4** (21.0 × 29.7 cm).
2. **Layout ▸ Margins ▸ Custom**: Left **1.5 in**, Right **1 in**, Top **1 in**, Bottom **1 in**, gutter 0, orientation portrait.
3. **Layout ▸ Margins ▸ Custom ▸ Layout tab**: header **0.5 in** from edge, footer **0.5 in**.
4. **Layout ▸ Hyphenation ▸ None** (justified text with automatic hyphenation looks mechanical in print).

## 2. Styles to define (Styles pane ▸ Modify)

| Style | Settings |
|---|---|
| **Normal** | Times New Roman 12 pt, justified, line spacing **1.5**, space after **6 pt**, first line indent **0.5 in**, widow control on |
| **Heading 1** | TNR **16 pt bold**, ALL CAPS, centred, space before 0, after 12 pt, **page break before**, keep with next |
| **Heading 2** | TNR **14 pt bold**, left, space before 12 pt after 6 pt, keep with next |
| **Heading 3** | TNR **12 pt bold**, left, space before 10 pt after 4 pt |
| **Caption** | TNR **10 pt**, centred, italic, space before 6 after 6, keep with next |
| **List Number** | TNR 12 pt, left indent 0.5 in, hanging 0.25 in, space after 3 pt |
| **List Bullet** | TNR 12 pt, same indents |
| **TableText** | TNR **10 pt**, single spacing, space after 0 |
| **Quote / Abstract** | TNR 12 pt, justified, left and right indent 0.3 in |

Set the document default font once: **Design ▸ Fonts ▸ Custom ▸** both headings and body to Times New Roman, so pasted text inherits it.

## 3. Paste the Markdown correctly

1. Copy the Markdown in blocks, not all at once.
2. **Home ▸ Paste ▸ Paste Special ▸ Unformatted text**.
3. Apply styles: select each front-matter block and press the style (Title Page content stays Normal).
4. Clean the Markdown syntax with Find & Replace (Ctrl+H, "Use wildcards" off):
   - `**` → nothing (leave the words; bold is not required in body text)
   - `` ` `` → nothing
   - `*` → nothing, but only after checking that no italics were intended
   - `![Figure` … → delete the image lines and insert the picture manually (see step 6)
5. Set headings with the Styles pane, never with direct formatting.

## 4. Section breaks and page numbers

1. Put the cursor before **1 INTRODUCTION** → **Layout ▸ Breaks ▸ Next Page**. This creates Section 1 (front matter) and Section 2 (body).
2. In Section 1: **Insert ▸ Page Number ▸ Bottom of Page ▸ Plain Number 2** (centre). Then **Insert ▸ Page Number ▸ Format Page Numbers ▸ Number format i, ii, iii**, and **Start at i**.
3. In Section 2: same footer position, format **1, 2, 3**, **Start at 1**.
4. In Section 2, click the footer and **turn off Link to Previous** before setting Arabic numbering, otherwise both sections share one sequence.
5. Front matter carries no header. In Section 2 only, type the chapter title in the header, centred, TNR 10 pt, then insert **Insert ▸ Quick Parts ▸ Field ▸ StyleRef ▸ Heading 1** so it updates per chapter.

## 5. Automatic contents, figures and tables

1. Put the cursor at **Table of Contents** → **References ▸ Table of Contents ▸ Automatic Table 1**. Set it to show levels 1–2. Press **F9 ▸ Update entire table** after every edit.
2. Caption numbering: **References ▸ Insert Caption ▸ Numbering ▸ Include chapter number**, separator ".". Then captions read **Figure 3.1**, **Table 3.1** automatically.
3. Figure captions **below** the figure, table captions **above** the table (Word does not enforce this; place them by hand).
4. **List of Figures**: cursor under the heading → **References ▸ Insert Table of Figures ▸ Caption label: Figure**. Repeat with **Table** for the List of Tables. Update with F9.
5. The `auto` cells in the Markdown lists are placeholders for these fields.

## 6. Tables and figures

1. Convert each Markdown pipe table with **Insert ▸ Table ▸ Insert Table**, then paste the cells; or use **Insert ▸ Table ▸ Convert Text to Table** with "|" as the separator.
2. Apply **Table Grid**, then: **Table Design ▸ Borders**: top and bottom 1 pt, header bottom 0.75 pt, no vertical lines.
3. Header row: **bold**, and **Layout ▸ Repeat Header Rows** so long tables break correctly.
4. Table body 10 pt single spacing; set cell margins to 0.05 in left and right.
5. Insert the figures at the marked places: `fig_nodes.png`, `fig_wiring.png`, `circuit_print.png`, then `hud_locked.png`, `hud_coasting.png`, `hud_search.png`. Width 14 cm for the first three, 5 cm each for the HUD strip.
6. Right-click each picture → **Wrap Text ▸ In line with text**, so it never jumps pages.

## 7. Equations

1. Insert each equation with **Insert ▸ Equation** (or Alt+=).
2. Put the equation in a centred paragraph, then press **Tab** twice and set a right tab stop at 6.0 in; type the number, for example (6.1), at the right tab.
3. Number equations per chapter: (4.1), (4.2), continuing per chapter.

## 8. References and final checks

1. References: manual numbered list, hanging indent 0.5 in, spacing after 6 pt. Keep the `[1]` style exactly as written; it is IEEE numeric.
2. Cross-check: every figure and table is cited in the text before it appears (the Markdown already does this).
3. **Review ▸ Word Count** and confirm the abstract stays under 250 words.
4. Print preview each chapter: check that no heading is orphaned at a page foot, that tables do not split awkwardly and that page numbers start at 1 on Chapter 1.
5. Save as `.docx`, then export a PDF for the examiners.
