# Build either language offline

The TeX sources, rendered figures, captions, citations and supplemental inputs live in this directory. Use XeLaTeX, fontspec, ctex with Fandol fonts, and the standard LaTeX packages declared in layout.tex. No bibliography service is needed. In this directory run xelatex -halt-on-error front_en.tex twice, or xelatex -halt-on-error front_zh.tex twice. The Windows font selections in the Chinese source have Fandol fallbacks.

The published PDFs sit one directory above. Compile the checked-in TeX directly to typeset the reviewed edition. The earlier build_results.py and build_tables.py generators overwrite reviewed text and table formatting. For the original supplemental JSON outputs, run `python supplemental_analysis.py ../../evaluation . --complete` in a separate working copy.

## Reproduce Table 4

From this directory, run `python recompute_table4.py` with NumPy installed. It reads the 26,900 native held-out trials in the repository and prints the 1 m high-minus-low correct-stop differences in percentage points. The 4,000 bootstrap draws resample complete goal photographs within fixed room, similarity and overlap strata. Each photograph retains its ten starts. The same draws produce both columns.

```text
all       room-equal +6.63 [+5.59, +7.70]  pooled +6.41 [+5.53, +7.32]
possible  room-equal +6.53 [+4.43, +8.57]  pooled +6.69 [+4.71, +8.64]
disjoint  room-equal +0.36 [-0.08, +0.82]  pooled +0.40 [+0.04, +0.76]
```
