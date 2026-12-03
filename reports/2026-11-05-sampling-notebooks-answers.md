# Sampling notebooks: the owner's eight answers, 5 November 2026

Asked after the request "for nlp sampling (top k etc) i want a ultra simple notebook, with
visuals, a regular one and a mathemial one. should let students explore the different options
and what that means for predicintg the next word or the next sentnce". Eight questions in two
calls of four, one message.

| # | Question | Options (recommended first) | Answer |
|---|---|---|---|
| 1/8 | Model for the next-word probabilities and the sentences | GPT-2 small; Austen bigram, NumPy; hand-made toy only | GPT-2 small |
| 2/8 | How students change T, k, p | sliders with a static output under each; number cells, re-run | sliders with a static output |
| 3/8 | Temperatures the code may set (global rule: 0 unless asked) | default 0, presets 0.7, 1.0, 1.5; default 0, students only; default 1.0 | default 0, presets 0.7, 1.0, 1.5 |
| 4/8 | Rules beyond greedy, temperature, top-k, top-p | the four only; + min-p, order (math); + beam search (both); + beam, min-p, repetition penalty (math) | + beam search, min-p, repetition penalty 1.2, in the mathematical notebook |
| 5/8 | Depth of the mathematical notebook | formula, derivation, check; formulas with checks only; propositions with proofs | formula, derivation, check |
| 6/8 | Questions to students | predict, run, folded answer; free exploration; course workbook shape | predict, run, folded answer |
| 7/8 | Delivery | local, git init, badge ready; public GitHub repo now; course mirror | public GitHub repo `josterri/teaching-nlp-notebooks-sampling`, now |
| 8/8 | Language | English; German text with English prompts; German with Qwen3-0.6B-Base | English |

A ninth question followed when the pre-push guard `~/.git-hooks/pre-push` refused the push to the new public repository:

| # | Question | Options (recommended first) | Answer |
|---|---|---|---|
| 1/1 | How the notebooks reach the public repository | add the slug to `PUBLIC_OK`, push; push once with `--no-verify`; make the repo private | add `josterri/teaching-nlp-notebooks-sampling` to `PUBLIC_OK`, push |

Plan: `/Users/joerg/.claude/plans/ultrathink-for-nlp-sampling-purring-zephyr.md`.
