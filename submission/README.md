# Posting the preprint

The route is a Zenodo preprint record; `PREPRINT.md` says why and what to put in the form.

- `../paper/main.pdf` — the file to upload. 12 pages.
- `abstract.txt` — the abstract as plain text with every number filled in. It is written by
  `scripts/make_abstract_txt.py`, which refuses to go over 1920 characters. Regenerate it rather than
  editing it by hand.
- `goldilocks-arxiv.tar.gz` and `arxiv/` — the LaTeX source package: `main.tex`, `numbers.tex`,
  `table1.tex`, `main.bbl` and the figures. It compiles on its own with no `.bib`. The name is from
  an earlier plan; it is kept because any venue that wants source can take it as it is.
