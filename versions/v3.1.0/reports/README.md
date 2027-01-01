# New Photographs, Familiar Destinations?

[English report](paired-navigation-en.pdf) · [中文实验报告](paired-navigation-zh.pdf)

These reports update the single-frame study with the full paired comparison. The figures and numerical tables use the same frozen round-2,500 checkpoint in both modes. [Evaluation and data](https://github.com/erliangao88-alt/new-photographs-familiar-destinations/tree/v3.1.0/versions/v3.1.0).

For a local rebuild, change to the source directory. Use XeLaTeX from a full TeX Live installation with CTeX, Fandol and Latin Modern. The release PDFs use Windows Chinese fonts when available. Font substitutions can change line breaks. Run each command twice to resolve references.

~~~sh
xelatex -no-shell-escape -halt-on-error report_en.tex
xelatex -no-shell-escape -halt-on-error report_zh.tex
~~~

The compiled files are report_en.pdf and report_zh.pdf. All displayed figures, linked references and included table fragments are present in the source directory.
