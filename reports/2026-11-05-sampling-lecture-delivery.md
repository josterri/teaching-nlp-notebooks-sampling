# Picking the Next Token: delivery, 5 November 2026

PDF: `/Users/joerg/josterri/teaching-nlp-notebooks-sampling/lecture/sampling-lecture.pdf` (82 pages, 75 frames).
Source: `lecture/sampling-lecture.tex`; the charts come from `lecture/generate_sampling_plots.py`.
Git: commits 2e07de6, ef34083, b0fe82a on `main`, pushed to `origin/main` (public on GitHub).

## Parts, pages, minutes

| Part | Learning goal | Pages | Minutes |
|---|---|---|---:|
| title, hook, overview, goals | | 1 to 5 | 3.5 |
| 1 Next-Token Distribution | Compute next-token probabilities from scores; write the probability of a continuation as a product. | 6 to 11 | 7.5 |
| 2 Greedy Decoding | Name the greedy token; explain the repetition loop. | 12 to 18 | 6.5 |
| 3 Temperature | Name the limits of p^(T) as T → 0, T → ∞. | 19 to 27 | 9 |
| 4 Top-k, Top-p | Choose top-k or top-p for a peaked or a flat distribution. | 28 to 36 | 9 |
| 5 Beam Search | Run beam search of width B on a two-step tree. | 37 to 52 | 16 |
| 6 Worked Example: GPT-2 Small | Compute each rule on the numbers of GPT-2 small after one prompt. | 53 to 70 | 18.5 |
| overview, takeaways, closing | | 71 to 73 | 2.5 |
| appendix A2 to A5 | entropy derivative, divergence of a truncation, min-p bound, repetition penalty | 74 to 82 | 8 |

Before the appendix, the minute cues sum to 72.5, against 56.5 on `ef34083`. Each of the 29 visual pages and the 7 overview pages has a cue of 0.5 min. Following answer 3, no cue was shortened.

## Visual pages, overview

One page with one picture is placed before each titled frame of parts 1 to 6, before the hook, and before A2 to A5. Each such page has a title and a bottom note, and has no block and no reveal.

- In parts 1 to 5, the hook and the appendix, the pictures have no number. Every bar picture is labelled "Schematic".
- A page before a Discovery, the checkpoint or the exercise has no answer on it. This covers the repeated phrase, the two limits, the peaked and flat shapes, the two-step tree, the beam width and the four glasses.

The overview page is titled *One Distribution, Five Decoding Rules*. It has five pictures in one row, one per part from 1 to 5, and is shown seven times:
- before the learning goals;
- before the contents page of parts 2 to 6;
- before the takeaways.

How the pictures are marked:

| Where | Marking |
|---|---|
| before parts 1 to 5 | finished parts grey with a check, the part ahead orange, later parts plain |
| before part 6 | all five orange, with "each one on the numbers of GPT-2 small" |
| before the takeaways | all five with a check |

The 29 answers are in `reports/2026-11-05-sampling-lecture-visuals-answers.md`.

## Numbers of part 6

| Frame | Numbers |
|---:|---|
| 48 | `the` 0.182 against all 50,256 other tokens 0.818 |
| 49 | `the` 0.182 after the Austen prompt; five tokens 0.278; 3,784 tokens for 0.9 |
| 50 | p(`the`) = 0.885, 0.182, 0.005 at T = 0.5, 1, 2 |
| 51 | Δ = −87.547 − (−89.120) = 1.573; e^(1.573/T) = 23.2, 4.82, 2.20 at T = 0.5, 1, 2 |
| 52 | largest probability 0.799, 0.182, 0.033 after the peaked, the Austen, the flat prompt |
| 53 | M_5 = 0.992, 0.278, 0.112; k*(0.9) = 2, 3,784, 4,797; 0.033 / 0.112 = 0.295 |
| 54 | `the` 0.182, `there` 0.038; 0.182 / 0.038 = 4.8 |
| 55 | 0.1816 × 0.01472 = 0.0027 (`the United`); 0.03765 × 0.4223 = 0.0159 (`there is`); ratio 5.9 |
| 56, 57 | six greedy copies of `The United States is a nation of immigrants.`: P from 5.268 × 10⁻⁷ to 0.6087 |
| 58, 59 | log P over 20 tokens: −27.77 (B = 1), −27.78 (B = 2), −25.14 (B = 5), −61.53 (T = 0.7), −169.60 (T = 1.5) |
| 60, 61 | 50,257 scores; after the flat prompt, `hospital` 0.0331, top-5 0.295, top-p 4,797 tokens |
| 62, 63 | nucleus of 0.9 at T = 0.5, 0.7, 1.0, 1.5; the answers 2, 42, 3,784, 15,670 are in the speaker note of frame 63 |

Each one-line computation on a slide gives its result at the precision of its printed operands. Operands and results are listed in `reports/2026-11-05-sampling-lecture-numbers.txt`.

## Choices made without a question

The pictures before the hook and A2 to A5 have no question of their own (answer 1):

| Before | Page title | Picture |
|---|---|---|
| hook | *One Question Sent Twice* | two chat windows, one question, two answers |
| A2 | *Slope of the Entropy Curve* | a rising entropy curve over T with a tangent, dH/dT ≥ 0 |
| A3 | *Kept Mass M, Cut Mass 1 − M* | bars before the cut, then the kept bars divided by M |
| A4 | *Min-p: a Line at a Share of the Largest Bar* | bars with a line at p_base · p_max |
| A5 | *Penalty on a Repeated Token* | one score lowered by the penalty |

Two placements:
- The overview of parts 2 to 6 is placed before the part's `\section`, so its contents page is next to the section start. In the footline of the overview is the name of the part ahead.
- In the takeaways note, the frames of the five results are now:
  - result 1: frames 7, 9;
  - result 2: frames 15, 17;
  - result 3: frames 21, 23;
  - result 4: frames 29, 31;
  - result 5: frames 37, 39, 41;
  - the GPT-2 numbers for results 2 and 5: frames 55, 57, 59.

## One number in notebook 03 for you to decide

Notebook 03, in the section 1 answer and the first summary bullet, prints `0.038 × 0.422 = 0.0159`. At the precision printed, the product is 0.0160.

Frame 55 of the deck has the operands 0.03765 × 0.4223 = 0.0159. The notebook is unchanged.

Pages: `reports/2026-11-05-sampling-lecture-v2-sheet-01.png` to `-14.png`, six pages a sheet.
