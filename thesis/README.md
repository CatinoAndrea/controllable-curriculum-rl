# Thesis

[Read the thesis (PDF)](thesis.pdf).

The PDF is a public reading copy with a clean academic title page. The scientific content is unchanged. The LaTeX source contains the six chapters, cited bibliography and all nine required figures; no student number or personal email is included.

Compile from this directory using a TeX Live installation with latexmk, pdfLaTeX, Biber, biblatex, Latin Modern (lmodern) and the packages imported by main.tex and sapthesis.cls. On Debian/Ubuntu, a suitable starting package set is latexmk, texlive-latex-extra, texlive-fonts-recommended, texlive-lang-italian, texlive-bibtex-extra, biber and lmodern:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The generated main.pdf and auxiliary files are ignored by Git. The included sapthesis class is version 5.1 by Francesco Biccari (copyright 2008-2022), retained unmodified under LPPL 1.3 or later; see https://ctan.org/pkg/sapthesis and https://www.latex-project.org/lppl/. The public LaTeX source uses an independent title and copyright page, without the university logo or administrative identifiers. No logo file is distributed or required. Sapthesis may emit a harmless missing-logo warning at class load time; the public title does not call the class's branded title macro. The university name identifies the academic affiliation; see https://www.uniroma1.it/it/pagina/impaginazione-della-tesi-e-logo for branding rules.

Compilation was verified with TeX Live 2023, Latin Modern and Biber on Ubuntu 24.04 using the command above, without sapienzalogo.pdf. The compiled document has 62 pages; its 60 pages after the title and copyright pages have identical extracted text to the supplied reading PDF after whitespace normalization. The reading PDF retains its separate clean title pages.
