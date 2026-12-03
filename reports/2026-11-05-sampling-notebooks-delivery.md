# Sampling notebooks, 5 November 2026

Model: GPT-2 small (124,439,808 parameters, 50,257 tokens). Every temperature in the code starts at 0; each preset above 0 (0.7, 1.0, 1.5) carries its reason in a comment beside the number.

| File | Cells | Colab (after the push) |
|---|---|---|
| `01_sampling_visual.ipynb` | 28 | https://colab.research.google.com/github/josterri/teaching-nlp-notebooks-sampling/blob/main/01_sampling_visual.ipynb |
| `02_sampling_mathematics.ipynb` | 47 | https://colab.research.google.com/github/josterri/teaching-nlp-notebooks-sampling/blob/main/02_sampling_mathematics.ipynb |

Sources: `src/setup.py` (shared setup cell), `src/01_sampling_visual.py`, `src/02_sampling_mathematics.py`; `tools/build_notebooks.py`, `tools/check_decoding.py`. Charts as PNG: `reports/2026-11-05-sampling-render/`.

## 01, greedy decoding, temperature, top-k, top-p

| Section | Question to the student | Folded answer |
|---|---|---|
| 1 Next-token probabilities | likeliest token after `The Prime Minister of the United`, tokens to reach 0.9 | `Kingdom` 0.799, 2 tokens; `I went to the`: `hospital` 0.033, 4,797 tokens |
| 2 Greedy decoding | does greedy decoding loop after `I went to the` | `I was going to be taken to the hospital` four times in 60 tokens, 12 distinct |
| 3 Temperature | probability of `the` at T = 0.5 and 2 | 0.885 and 0.005 (0.182 at T = 1); at T = 2, 9 in 10 tokens below 0.001 |
| 4 Top-k | kept share at k = 5 after the peaked prompt; k = 1 | 0.992 against 0.112; k = 1 is greedy |
| 5 Top-p | nucleus after `I went to the` at p = 0.5 and 0.99 | 209 and 17,247; at 0.9: 2 against 4,797 |
| 6 Combined | lower p at T = 1.5 until the text is English | p = 0.5: 191 tokens at the first step, against 50,257 |

## 02, formulas with derivations, each checked by an `assert`

| Section | Result on GPT-2 |
|---|---|
| 1 Chain rule | greedy $-1.388$ nats per token, a draw at T = 1 $-3.317$ |
| 2 dH/dT = Var(z)/T³ | 3.61, 9.20, 13.20 bits at T = 0.7, 1, 1.5 |
| 3 KL(q‖p) = −log M, TV = 1 − M | relative to the tempered p; 0.925 nats to GPT-2's own p at T = 0.7, top-p 0.9 |
| 4 Top-k, KL ≤ log(\|V\|/k) | 0.005 and 1.792 nats at k = 10 |
| 5 Top-p, KL ≤ −log π; nucleus non-decreasing in T | 42, 3,784, 15,670 tokens at T = 0.7, 1, 1.5 |
| 6 Min-p, \|S\| ≤ 1 + (1 − p_max)/(p_base p_max) | 11 at p_max = 0.5, p_base = 0.1 (10 under a softmax) |
| 7 Repetition penalty and the offset of the scores | 17.5 nats after the Austen prompt, 1.0 nat at `The fact that` |
| 8 Beam search | log P −27.77, −27.78, −27.34, −25.14, −25.14 at B = 1 to 5 |
| 9 dg/dT = −Var/T²; E[log p] higher after a truncation | greedy −1.02, T = 0.7 −2.54, T = 1 −4.23, T = 1.5 −9.25 |

Per-step distributions under temperature, top-k, top-p, min-p and the repetition penalty agree with `transformers` 5.15.1 to $10^{-13}$ (36 settings, four prompts); greedy, penalised greedy and beam search of width 2 to 5 give the same tokens as `model.generate`.

## Open

- `josterri/teaching-nlp-notebooks-sampling` is public, on `main`, and in the `PUBLIC_OK` list of `~/.git-hooks/pre-push` since 5 November 2026; both notebooks answer 200 to a logged-out request on `raw.githubusercontent.com`.
- Not yet seen in Colab: the prompt box (an ipywidgets Combobox; Colab ships ipywidgets 7), LaTeX inside the folded `<details>` answers, the token colouring under Colab's dark theme.
- The commit author address is `joerg@joergs-MacBook-Pro.local`, the machine default.
- `reports/` is not committed.

Questions and answers: `reports/2026-11-05-sampling-notebooks-answers.md`.
