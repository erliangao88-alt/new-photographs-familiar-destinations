# Single-frame successor-feature navigation

[中文实验报告](single-frame-navigation-zh.pdf) · [English experimental report](single-frame-navigation-en.pdf) · [LaTeX sources](source/)

Both reports have the same twelve-page structure. Page 3 lists all 19 retained training destinations. Page 4 separates visual similarity from spatial overlap. Pages 5–6 give the counterfactual photograph test and the observed kitchen routes. Pages 7–9 describe unseen layouts, local appearance changes and decision diagnostics. The final sections cover interpretation, uncertainty, reproduction and linked references.

The source directory contains the rendered figures, the sampled scene images used in the report and the LaTeX inputs. With XeLaTeX, run the following commands from that directory. Font substitution can change page breaks.

~~~sh
xelatex report_en.tex
xelatex report_en.tex
xelatex report_zh.tex
xelatex report_zh.tex
~~~

The [scoring package](../evaluation/FAMILIAR_REPRODUCTION.md) rebuilds the study metrics without Unity. To regenerate the chart inputs from the repository, run figures.py and trace_case.py from source/ with NumPy and Matplotlib. The published Chinese charts used Microsoft YaHei. The photo pair on page 6 and the material intervention illustrate AI2-THOR observations. See the [attribution file](../../../NOTICE.md) for background and upstream terms.
