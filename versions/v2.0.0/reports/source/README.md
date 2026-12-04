# Build either language offline

The TeX sources, rendered figures, captions, citations and supplemental inputs live in this directory. Use XeLaTeX, fontspec, ctex with Fandol fonts, and the standard LaTeX packages declared in layout.tex. No bibliography service is needed. In this directory run xelatex -halt-on-error front_en.tex twice, or xelatex -halt-on-error front_zh.tex twice. The Windows font selections in the Chinese source have Fandol fallbacks.

The published PDFs sit one directory above. Precomputed figures and result tables suffice for typesetting. Optional data-to-table scripts use the sibling evaluation, unseen, appearance and training_records directories at the version root. To regenerate the two final supplemental JSONs, run python supplemental_analysis.py ../../evaluation . --complete before python build_results.py. Independent numerical verification commands are provided in each study directory.
