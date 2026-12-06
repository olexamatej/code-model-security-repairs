# Course paper

[Download the PDF](project.pdf) · [LaTeX source](project.tex) ·
[Historical repair pairs](historical-pairs.tex)

The paper presents the experimental setup and results. Its appendix records
the identifiers and project provenance for the historical repair cohorts.

## Build

From the repository root, use TeX Live and `latexmk`. The IEEEtran class and
bibliography style are bundled.

```bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error text/project.tex
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error presentation/sco.tex
```
