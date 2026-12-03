"""Numbers on page 8 of sampling-notes.tex that are absent from the lecture's numbers file.

The other numbers of that page are printed by generate_sampling_plots.py and kept
in reports/2026-11-05-sampling-lecture-numbers.txt. Each one-line computation here
is recomputed from its operands as the page prints them; an assert stops the run
when the printed result differs.

    ~/venvs/py313/bin/python lecture/sampling_notes_numbers.py
"""
import math


def show(ok, line):
    """Print a number of the notes; stop when the page's computation does not match."""
    assert ok, line
    print(line)


# Min-p after the Austen prompt, p_max = 0.1816 (the), p_base = 0.1
p_max, p_base = 0.1816, 0.1
bound = 1 + (1 - p_max) / (p_base * p_max)
show(f"{p_base * p_max:.5f}" == "0.01816",
     f"min-p, Austen: p_base x p_max = 0.1 x 0.1816 = {p_base * p_max:.5f}")
show(f"{bound:.2f}" == "46.07" and math.floor(bound) == 46,
     f"min-p, Austen: 1 + (1 - 0.1816) / 0.01816 = {bound:.2f}, so at most 46 tokens")
# The bound stays at 46 over the rounding interval of the printed 0.1816.
for pm in (0.18155, 0.18165):
    b = 1 + (1 - pm) / (p_base * pm)
    show(math.floor(b) == 46, f"  p_max = {pm}: bound {b:.3f}, floor 46")

# Top-5 after the flat prompt, kept mass M_5 = 0.112
M = 0.112
show(f"{-math.log(M):.2f}" == "2.19", f"flat, top-5: KL = -log 0.112 = {-math.log(M):.2f} nats")
show(f"{1 - M:.3f}" == "0.888", f"flat, top-5: TV = 1 - 0.112 = {1 - M:.3f}")

# Top-p bound at pi = 0.9
show(f"{-math.log(0.9):.3f}" == "0.105", f"top-p, pi = 0.9: KL <= -log 0.9 = {-math.log(0.9):.3f} nats")
