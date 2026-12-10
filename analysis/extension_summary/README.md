# Figures and one-page summary of our extensions

**Report figures.** `report_figures/` holds the five figures of report §5a (the extension written for the paper), as PDF
and PNG:
- `fig1_budget_tokens`: where GEPA's optimization tokens go;
- `fig2_gain_vs_tokens`: test gain against tokens per run, GEPA and MIPROv2;
- `fig3_module_swap`: what GEPA's instruction for one step is worth;
- `fig4_hotpotqa_form`: HotpotQA, right form against right content;
- `fig5_gain_made_of`: points won and lost per task, and answers that could not be read.

They come from `make_report_figures.py`: `python -I analysis/extension_summary/make_report_figures.py`. It reads
`token_accounting.json`, `gain_and_cost.json`, `module_swap_results.json`, `answer_format.json` and
`control_answer.json` in `analysis/outputs/`.

Since 10 December they use the format of the original paper's figures, copied from the authors' notebook
(`scripts/generate_figures.ipynb`): the same figure sizes (e.g. 24 x 8 inches), font sizes, colours, bar edges,
hatching, grids and legends. Like the paper's figures they are drawn large and scaled down by LaTeX.

| Our figure | Paper figure (arXiv 2507.19457v2) |
|---|---|
| `fig1_budget_tokens` | Figure 18 (grouped bars per task, value on top) |
| `fig2_gain_vs_tokens` | Figure 17 (scatter, dots with white edges, full grid) |
| `fig3_module_swap` | Figure 16 (solid and hatched bar pairs) |
| `fig4_hotpotqa_form` | Figure 16 (solid and hatched bar pairs, gap marked) |
| `fig5_gain_made_of` | Figure 10 (grouped bars per task, two panels stacked) |
| `../learning_curves/learning_curves_gepa` | Figures 12 to 15 (rollouts against score) |

**One-page summary.** `extensions_summary.pdf` (from `extensions_summary.html`, printed with Edge) covers:
- the log replay (plan §2.15, report §5b) and the team's E1/E2 runs;
- the module swap (plan §2.16, report §5c);
- the cost in tokens and what the gain is made of (plan §2.17, report §5d).

Its plots come from `make_plots.py`: `python -I analysis/extension_summary/make_plots.py`. It reads the same files.
Like the report figures, they use the format of the original paper's figures (10 December). They keep their old
width-to-height ratios, so the page still fits on one A4 page.

`fig_retrieval_vs_answer.png` was Figure 2 of the version of 2 December. It is still made, but it is no longer on the page.
