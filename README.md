# Reproducibility package

This package contains an AI-assisted PRL-style exploratory manuscript on sampling ambiguity in a rotational Ornstein-Uhlenbeck diffusion.

## Files

- `main.tex` and `refs.bib`: manuscript source and references.
- `main.pdf`: compiled REVTeX manuscript draft.
- `supplement.tex` and `supplement.pdf`: derivations, the finite-schedule argument, and numerical details.
- `verify_and_plot.py`: regenerates the figure and Monte Carlo check using NumPy and Matplotlib.
- `figures/aliasing_figure.pdf` and `.png`: generated figure.
- `verification_results.json`: numerical values from the reproducibility script.
- `prl_justification.txt`: 100-word editor justification draft.
- `cover_letter.txt`: cover-letter draft with author fields left for completion.
- `research_note_zh.md`: Chinese research summary and status.

## Reproduction

From this directory, run `python verify_and_plot.py`, then compile `main.tex` with REVTeX 4.2 and BibTeX. The Python script uses a fixed random seed and needs NumPy and Matplotlib.

## Status and author verification

This is an AI-assisted research draft, not a validated or accepted paper. The author and affiliation fields are placeholders. Before any submission, a human author must independently check the derivations, confirm the literature review and novelty, validate that the overdamped model is appropriate for the intended physical regime, complete authorship and conflicts disclosures, and revise the AI Use Disclosure to describe actual oversight. The central claim is limited to the stated model without an externally imposed upper-frequency cutoff. PRL acceptance cannot be guaranteed by template compliance or numerical checks.
