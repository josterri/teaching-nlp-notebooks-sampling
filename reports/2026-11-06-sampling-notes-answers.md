# Compact lecture notes on decoding: questions, answers

Asked 2026-11-06, after the prompt "crate compact lecture notres from the three
notebooks". Recommended options marked (R).

| # | Question | Options | Answer |
|---|---|---|---|
| 1/7 | Format of the notes | A4 PDF from LaTeX (R); Markdown in the repository; Beamer handout | "lecture sldies" (typed) |
| 2/7 | Length | about 8 pages (R); about 4 pages; about 12 to 15 pages | about 8 pages |
| 3/7 | Topics, order | deck order plus min-p, repetition penalty (R); deck order only; notebook order | deck order plus min-p, repetition penalty |
| 4/7 | Mathematics of notebook 02 | result with a proof of 2 to 3 lines (R); results only; full derivations | result with a proof of 2 to 3 lines |
| 5/7 | Questions at the end | questions with answers (R); questions without answers; none | questions with answers |
| 6/7 | Charts | the deck's charts reused (R); no charts; new charts for A4 | the deck's charts reused |
| 7/7 | Delivery | PDF path only (R); upload to Moodle; Moodle, commit, push | PDF path only |
| 8 | Shape meant by "lecture slides" | compact deck of about 24 pages at 100 to 130 words a page (R); compact deck of 8 pages, one dense frame per section, about 300 words; the 82-page deck on A4 with prose under each slide | compact deck of 8 pages |

## Readings taken on answer 8

- Eight frames in all: no title page. The title stands in the footline and in
  the PDF metadata; a title page makes 9 pages.
- No hook, no contents pages, no picture pages, no reveals.
- About 300 words a page is the owner's choice over the 100-word limit of
  `house-lecture`; a check failing on words per page, on the missing title
  page, hook or contents pages follows from this answer and is left as it is.
- Pages 1 to 7 in symbols and schematic charts; every number on page 8,
  "Worked Example: GPT-2 Small" (rule of 2026-11-03).
- The product of the two-step tree printed at the precision of lecture frame
  55: $0.03765 \times 0.4223 = 0.0159$.

## Titles changed by the title-word check

- Page 7: "Six Questions on Four Formulas" (drafted "Six Questions on
  Next-Token Decoding").
- Page 8: "GPT-2 Small After Three Prompts" (drafted "Worked Example: GPT-2
  Small"); every number of the notes stands on this page.

## Check results on `lecture/sampling-notes.tex`

| Check | Result |
|---|---|
| `check_pages.py --strict` | 0 failures, 0 warnings |
| `measure_lecture.py --check --budget 90` | 0 failures, 27 warnings: words per page, "Schematic" wording, no Bloom tag on the bottom notes, sub- and superscripts under 6.9 pt |
| `check_template.py` | 8 failures, all F6: 171 to 288 body words a page against a ceiling of 100 or 130, from answer 8 |
| page-8 numbers | 62 numbers; every one in `2026-11-05-sampling-lecture-numbers.txt` or `2026-11-06-sampling-notes-numbers.txt`, except the axis ticks 0.00 to 0.15 of the GPT-2 chart |
| pages 1 to 7 | digits are formula constants, step and question labels, citation years, page numbers |

## More visuals: questions, answers

Asked 2026-11-06 at 12:44, after the prompt "mroe visuals".

| # | Question | Options | Answer |
|---|---|---|---|
| 1/9 | How the notes get more visuals | a picture page before the text pages (R); stay at 8 pages with a second chart; two picture pages per topic; one overview page in front | a picture page before the text pages |
| 2/9 | Before text page 1 | From Scores to Probabilities (R); A Longer Continuation Has a Smaller Probability; Search, Sampling; One Phrase Repeated | all |
| 3/9 | Before text page 2 | Temperature From Peaked to Flat (R); Two Ends of the Temperature Scale; Slope of the Entropy Curve | all |
| 4/9 | Before text page 3 | Kept Mass M, Cut Mass 1 - M (R); Top-k: a Cut After k Tokens; Top-p: a Fill Line at Mass pi | all |
| 5/9 | Before text page 4 | both, two pages (R); Min-p only; Penalty only | all |
| 6/9 | Before text page 5 | Beam Search: B Paths Kept at Each Step (R); Beam Width B From 1 Upward | all |
| 7/9 | Before text page 6 | Three Tasks, Three Decoding Rules (R); Scores Through Temperature, Top-k, Top-p; Five Rules, Four Parameters | all |
| 8/9 | Before text page 7 | none (R); Scores Through Temperature, Top-k, Top-p | all |
| 9/9 | Before text page 8 | Nucleus at Four Temperatures (R); Three Prompts, Three Shapes; Two First Tokens After the Austen Prompt; One Sentence Six Times | all |

Readings taken:

- "all" is every offered picture: 21 frames copied from `sampling-lecture.tex`,
  29 pages in all.
- The pipeline picture, offered before text pages 6 and 7, stands once, before
  the questions (page 23).
- In the pipeline picture, "50,257 scores" is set as "$|V|$ scores", and its
  bottom note no longer names `next_token_dist`: no number before the GPT-2
  pages 25 to 29. The function name stays on the picture as its label.
- The speaker notes of the copied frames end on the page that now follows them.
- Pages 7, 26, 27 keep the lecture's question marks; the answers stand on text
  page 9 (the two limits) and on page 29 (nucleus sizes, the two first tokens).

Checks on the 29 pages: `check_pages.py --strict` 0 failures; `measure_lecture.py`
0 failures; `check_template.py` 8 failures, all F6 on the 8 text pages. Numbers
stand on pages 25 to 29 alone, beside citation years on page 16.
