# LaTeX version of the project report

`main.tex` mirrors [`../project_report.md`](../project_report.md); references are in `references.bib`
(style `ieeetr`). Figures are read from `../figures/`. `project_report.pdf` is the compiled output.

Compile locally with [tectonic](https://tectonic-typesetting.github.io/) (it fetches packages on first
run), from this folder:

```
tectonic main.tex
```

On Overleaf, upload the whole `docs/` folder and set `latex/main.tex` as the main document, so that
`../figures/` resolves. Replace the `\author{...}` placeholder before submitting.
