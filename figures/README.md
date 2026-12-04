# Figures

Figures meant for readers and talks go here. Analysis outputs, `phase1/evaluate.py`'s `fig_*.png` among them, stay
in `results/`, as the line at the top of `results/phase1_cvae/README.md` says.

## Who reads them

A reader with mostly a biology background, such as the project lead, who knows the biology but not the project's
technical side. A figure should be clean and easy to understand at a glance (the user, 2026-12-03 and 2026-12-04).

## Rules

Every figure drawn or redrawn from 2026-12-04 on follows these rules. The figures at the top of this folder and in
`talk/` were drawn before them and stay as they are until they are redrawn.

### What a figure carries

- Only its title, legend, axis and scale labels, panel titles and each panel's summary number. No subtitle paragraphs
  and no text below the plot. Definitions, methods, caveats and sources go in the README entry that records the
  figure.
- End labels on a scale are fine, such as "unrelated" and "measured order", or "counting noise" and "reproducible".
- The title states the finding. When its claim rests on the numbers, the script fills the numbers in from the data,
  or checks the claim and stops without drawing when it doesn't hold.
- Direct forms: dot charts, and bars with their values written beside them. Heatmaps and scatters that take decoding
  are avoided. On 2026-12-04 the per protein heatmaps and the scatter against the ceiling were redrawn as a dot chart
  and bars for this reason.

### Words

- Plain names, defined in the README entry rather than on the figure:
  - "judged" for a meaningful and stable cell type and protein pair (the rule of 2026-12-02 in
    `results/phase1_cvae/README.md`);
  - "best possible" for the ceiling, an upper bound, so a share of it is "at least" that share;
  - "totalVI" for `inner_e1000`;
  - "Full RNA depth (fold medians 1,074 to 1,302 RNA counts per cell)", "RNA as sparse as on Xenium slide 1
    (100153F1S, median 462 RNA counts per cell)" and "RNA as sparse as on Xenium slide 2 (PSRGEN_051_023PA4, median
    289 RNA counts per cell)", with the slide IDs kept;
  - Spearman ρ as how well the model puts cells in the measured order, as in `talk_figures.py`.
- An axis names its measure, such as Spearman ρ, and what a median runs over: "the judged pairs" when the rows are
  cell type and protein pairs, never "proteins" (the 80 judged pairs come from 46 proteins).
- Claims stay exact: "at least" for a share of an upper bound, and "for most proteins and cell types", not "on most
  proteins".
- No hyphens in figure text. Protein names keep theirs (HLA-DR, IgG-Fc), FR-beta is shown as FRβ, clone names are
  dropped (CD45(2D1) is shown as CD45), and the left out antibodies show their common names in brackets, such as
  CD274 (PD-L1).
- Each number is rounded once from its stored value, half away from zero, with a true minus sign (−) and a + on
  signed differences (`fmt` in `phase1/per_protein_tables.py`).

### Colors

- The talk figures' palette (`talk_figures.py`): ink #1f2328, gray #57606a, muted #8c959f, grid #eaeef2 and the
  model's green #2e7a4f.
- The three depths are greens from dark to light: #2e7a4f full depth, #6fb38a slide 1 and #c4e5cf slide 2.
- Set against the model's green, as where totalVI does better or for the antibodies left out of the model:
  ColorBrewer PRGn's purple #762a83 (half tone #b690bd), not the talk figures' wine #b3245a.
- Pairs that aren't judged, or not expressed, are light gray, #e4e7eb.
- Before a figure is shown, every pair of colors a reader must tell apart is checked under simulated color blindness
  (Machado et al. 2009, distances in OKLab × 100). The purple and the green sit 15.5 or more apart for each kind of
  color blindness. The wine and the green sit 0.7 apart for deuteranopes, which is why the wine isn't used against
  the green.

### Making and recording a figure

- A script draws each figure from committed tables, with no new runs, so its numbers are Alpine's and the Mac only
  draws. A script that also writes tables makes them again identical byte for byte to the committed ones.
- The per protein and left out figures are drawn with Matplotlib 3.10.0 (the Mac's ML_env); some older ones were
  drawn with 3.10.6. Another version draws different pixels, so compare a redraw byte for byte only with a figure
  drawn under the same version, which each PNG names in its Software tag.
- The README entry that records a figure describes it, gives its numbers and names its script.
- A new or changed figure is shown as an image and approved before it is committed.

## What's here

| Folder or files | What | Drawn by |
|---|---|---|
| `per_protein_cvae_fixbg_combc_d24_w256_own0.1/` | The model's Spearman for each judged pair (a dot chart), and the model minus totalVI and its share of the best possible, overall and by cell type (bars) | `phase1/per_protein_tables.py` |
| `protein_reliability_left_out/` | The 12 antibodies left out of the model: their reliability by cell type, and all 58 at their highest | `phase1/left_out_figures.py` |
| `talk/` | The 10 minute group meeting talk on the imputation model (2026-11-05) | `talk_figures.py` |
| `stage_a`, `stage_a_explained` | Stage A in one figure, and explained for someone new to the project (2026-10-22) | the script of the same name |
| `imputation_model` | The imputation model in one figure, for readers outside the project | `imputation_model.py` |
| `donor_effect` | The donor effect on the current model | `donor_effect.py` |
| `conformal_contest`, `conformal_heldout` | How conformal calibration's version was chosen, and its held out check | the script of the same name |
| `z_check_<run>/` | The z check's figures, Mac debugging, kept out of git | `phase1/z_donor_check.py` |

The figures at the top of the folder come as .png, .pdf and .svg, each beside its script.
