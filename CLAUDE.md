# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Three Colab notebooks on GPT-2 small's next-token decoding (greedy, temperature, top-k, top-p, min-p, repetition penalty, beam search), and one Beamer lecture built from them. The repository is public on GitHub, and the Colab links on Moodle point at `main`, so a push changes what students open.

## Commands

The shared interpreter is `~/venvs/py313/bin/python`; it has torch, transformers, nbclient, nbformat and ipywidgets.

```bash
# Notebooks: build from src/, execute, keep the outputs
~/venvs/py313/bin/python tools/build_notebooks.py                 # all three
~/venvs/py313/bin/python tools/build_notebooks.py 02              # one notebook: 01, 02 or 03
~/venvs/py313/bin/python tools/build_notebooks.py 03 --figures reports/YYYY-MM-DD-<slug>   # also write each PNG output

# Decoding rules against Hugging Face transformers; exit code non-zero on the first mismatch
~/venvs/py313/bin/python tools/check_decoding.py

# Lecture charts: images/*.pdf, *.png; an assert stops the run when a slide's computation differs
~/venvs/py313/bin/python -B lecture/generate_sampling_plots.py

# Lecture PDF: run from lecture/
export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"
pdflatex -interaction=nonstopmode sampling-lecture.tex; pdflatex -interaction=nonstopmode sampling-lecture.tex

# Lecture checks: run from lecture/, 0 failures expected in each
Q=~/.claude/skills/question-lecture/scripts; H=~/.claude/skills/house-lecture/scripts
~/venvs/py313/bin/python $Q/check_pages.py sampling-lecture.tex --strict
~/venvs/py313/bin/python $Q/measure_lecture.py sampling-lecture.tex --check --budget 90
~/venvs/py313/bin/python $H/check_template.py sampling-lecture.tex

# Lecture notes, 29 pages (8 text pages, 21 picture frames copied from sampling-lecture.tex):
# last-page numbers absent from the lecture's numbers file, then the PDF from lecture/
~/venvs/py313/bin/python -B lecture/sampling_notes_numbers.py
pdflatex -interaction=nonstopmode sampling-notes.tex; pdflatex -interaction=nonstopmode sampling-notes.tex
# Same three checks on sampling-notes.tex; check_template.py fails F6 on the 8 text pages (about 230 words a page, the owner's choice of 2026-11-06). A picture frame changed in sampling-lecture.tex is copied again by hand.
```

There is no other test suite and no linter.

## Structure

**`src/` is the source of the notebooks; each `.ipynb` is generated.** Edit `src/NN_*.py` and rebuild. A change typed into an `.ipynb` is lost at the next build.

Format of `src/*.py`, read by `tools/build_notebooks.py`:
- `# %% [markdown]` opens a markdown cell, with each line starting `# `.
- `# %%` opens a code cell.
- `# %% include setup.py` inserts `src/setup.py` as a code cell, so each notebook is self-contained and needs no file from the repository in Colab.
- A code cell starting with `# @title` is folded in Colab and JupyterLab.
- Widget views are dropped from the stored file. An error inside a slider's output stops the build.

**`src/setup.py` holds the decoding rules, shared by everything else:** `softmax`, `top_k_filter`, `top_p_filter`, `min_p_filter`, `penalise`, `next_token_dist`, `generate`, plus the prompts `AUSTEN`, `PEAKED`, `FLAT`, `BANK` and the chart helpers. `tools/check_decoding.py` and `lecture/generate_sampling_plots.py` run this file with `exec`, and they extract single functions from the notebook sources by regular expression:
- `check_decoding.py` extracts `beam_search` from `src/02_sampling_mathematics.py`.
- `generate_sampling_plots.py` extracts functions from `src/03_beam_search.py`.

`beam_search` is defined identically in `src/02` and `src/03`; a change goes in both. Renaming or reshaping one of these functions can break the extraction.

**Random draws are seeded per call:** `generate` uses `np.random.default_rng(draw)`, so a rebuild prints the same continuations.

**Lecture (`lecture/`):**
- `sampling-lecture.tex` follows the `house-lecture` skill. Load that skill before changing or adding a slide.
- Numbers appear only in part 6, Worked Example; parts 1 to 5, the hook and the appendix are in symbols and schematic pictures.
- A number on a slide in part 6 comes from the output of `generate_sampling_plots.py`, kept in `reports/2026-11-05-sampling-lecture-numbers.txt`. A new one-line computation on a slide gets a `show()` assert in that script, recomputed from the operands as the slide prints them.
- A one-picture page stands before each titled frame, and `\overview{k}` gives the five-picture page before each part. An overview stands before the part's `\section`, because `check_template.py` wants the contents page next to the `\section`; `\gdef\footpart{...}` puts the name of the part ahead in its footline.
- Speaker notes in `\note{...}` stay out of the PDF. The takeaways note names frame numbers (frames 7, 9, 15, ...); after adding or removing a frame, recompute them from the footline of the built PDF.

## Delivery

- The Moodle course is Text Analytics, `https://moodle.fhgr.ch/course/view.php?id=23239`. The lecture's section is `section.php?id=280578`, the PDF resource is cmid 1039845, and the notebook links are cmids 1039846 to 1039848.
- Moodle holds its own copy of `lecture/sampling-lecture.pdf`, so a rebuilt PDF needs a new upload. Moodle is reached through the owner's Chrome on the DevTools port 127.0.0.1:9333, and the replacement steps are in `predicting-the-next-words-teaching/tools/upload_moodle_lectures.mjs`. At a login page, stop and ask the owner to log in.
- Acrobat keeps its old copy of a PDF rewritten while open, and `open -g` does not refresh it. Close the document and reopen it, then compare Acrobat's page count with `pdfinfo`.
- `reports/` is untracked: answers, delivery notes, the numbers file, rendered pages.

## Open question

Notebook 03 prints `0.038 × 0.422 = 0.0159` in the section 1 answer and the first summary bullet; at the printed precision the product is 0.0160. The owner has not decided whether to change it. Frame 55 of the lecture (PDF page 62) has the operands at higher precision, 0.03765 × 0.4223 = 0.0159.
