# Posting the v2 preprint to arXiv

Status, 2026-12-05: final. The approved PDF is the build of commit 9ccc59e. Since then `main.tex` has gained
`\pdfoutput=1` in its first line, which makes arXiv compile with pdfLaTeX, and one sentence in the
Acknowledgements, which reports the use of an AI assistant as arXiv's policy asks. The primary category is now
nlin.PS, which fits a paper on energy localization better than nlin.CD, and the endorsement for it has been
requested.

## Upload

Build the archive from the repository root. The `COPYFILE_DISABLE`, `--no-mac-metadata` and `--no-xattrs` options
keep macOS metadata files out of it.

```bash
(cd papers/v2_preprint && COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs -czf ../v2_preprint.tar.gz main.tex main.bbl fig_schematic.tex figures/*.pdf)
```

`papers/v2_preprint.tar.gz` (git-ignored) holds 11 files: `main.tex`, `main.bbl` (arXiv does not run BibTeX),
`fig_schematic.tex` (the TikZ schematic) and the eight figure PDFs. Checked on 2026-12-05: unpacked into an empty
folder, it compiles with pdfLaTeX alone (TeX Live 2025) without warnings into 21 pages, and their text differs
from the approved PDF only by the sentence in the Acknowledgements. All eight DOIs in the bibliography resolve, and
the repository link opens the public repository. After uploading, compare arXiv's preview with the approved PDF
before submitting; the only difference should be that sentence.

## Form values

| Field | Value |
|---|---|
| License | CC BY 4.0, as the repository already licenses the papers in `papers/` |
| Primary category | nlin.PS (Pattern Formation and Solitons) |
| Cross-list | cs.LG (optionally also nlin.CD) |
| Title | Physics-guided machine-learning prediction of spontaneous energy localization in a sine-Gordon pendulum ring |
| Authors | Adrian Mittal |
| Comments | 21 pages, 9 figures, 5 tables. Code and data: https://github.com/adrian0729/sineGordonLocalization |
| Journal-ref, DOI, report number, MSC, ACM | Leave empty |

Abstract, as plain text (1,300 characters; arXiv allows 1,920):

```text
In a ring of torsionally coupled pendulums with a global coupling, a nearly uniform swing is destabilized by a type-III instability and, after several swing periods, concentrates its energy on a few pendulums. In earlier work we predicted where this hotspot forms from early-time data, using spatial smoothing and a convolutional and recurrent neural network. Here we start from the physics of the instability. The Floquet growth spectrum of the uniform swing shows that only a handful of the longest ring modes grow, which explains the optimal smoothing width found before. The localization site is fixed by the initial state, so prediction is limited by measurement precision, not by chaos. Guided by the spectrum, we design a small convolutional network built around the symmetry of the ring. At the settings stated in the earlier work, it halves the error of the network used there with a thousandth of its parameters. We also compare different ways of defining the localization site and find that the center of the hump of energy that forms, taken at the moment the first pendulum swings over the top, can be predicted within one pendulum in 99.4% of runs. Finally, we show that the amplitude and the global coupling affect when and where the energy localizes mainly through the growth spectrum.
```

## After posting

- Add the arXiv identifier to the citation in the root `README.md` and to `papers/README.md`.
- Keep `main` level with `v2-physics-guided`, so the repository link in the paper shows the posted version.
