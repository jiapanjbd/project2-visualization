# Project 2 · Classifier visualization

Use Matplotlib to show what fitted classifiers predict on the Iris dataset. The supplied `main.py` prepares the data, fits the models and calls the plotting functions. Complete the four required functions in `tasks.py`, then add an explained extension of your choice.

The four task links below open the original pages from the lecture. Iris is included with scikit-learn.

| Section | Lecture pages |
| --- | --- |
| Task #1 · Compare classifiers | 43–49 |
| Task #2 · Draw a 3D boundary | 50–52 |
| Task #3 · Draw 3D probabilities | 53; page 54 shows an optional overlay |
| Task #4 · Explain an extension | 55–57; page 54 gives another extension example |
| Checks and submission | 58 |

## Run the starter

Open a terminal in `project2-visualization-student`, then run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The starter loads Iris through scikit-learn and runs the supplied model pipeline. It reports six unfinished plotting calls and produces no completed assignment figures yet. Task #1 calls each of its two plotting functions for two classifiers, so four required functions produce six calls.

After implementing the required functions, run:

```bash
python main.py --completed
```

This flag fails if a required plotting call still raises `NotImplementedError`. Inspect the generated figures yourself. Check the axes, colors and explanations against the figures after running it.

## Task #1

Compare **at least two classifiers** for three species using two features. The starter supplies logistic regression and random forest. Keep the same training/validation split, feature coordinates and plotting limits when comparing them.

The inputs are petal length `x₃` and petal width `x₄`, in centimeters. `X[:, 0]` contains petal length and `X[:, 1]` contains petal width. The supplied stratified split uses 105 training rows and 45 validation rows. The scaler is fitted to the training rows and reused for validation and probe coordinates.

Complete these functions in `tasks.py`.

- `plot_regions(ax, xx, yy, region, X, y)` draws the predicted class regions and the observed flowers.
- `plot_probabilities(axes, xx, yy, probabilities, class_names)` draws one probability panel per species, with a common 0–1 scale and meaningful colorbars.

With the supplied pair of classifiers, the outputs are `outputs/logistic_regions.png`, `outputs/logistic_probabilities.png`, `outputs/forest_regions.png` and `outputs/forest_probabilities.png`. Compare both the visible prediction patterns and the validation results. Match probability columns to species using the model's class order.

[Lecture · slides 43–49](task-sources/Task-1.pdf) · [Open tasks.py](tasks.py)

## Task #2

Draw a 3D view of the binary classifier's decision boundary. Complete `plot_boundary_3d(ax, model, X, y)` with the observed flowers and the plane where `P(virginica) = 0.5`.

The feature order is sepal width `x₂`, petal length `x₃`, then petal width `x₄`, all in centimeters. The supplied binary model uses versicolor and virginica and is fitted to all 100 non-setosa flowers in raw units. Explain its geometry with these same three feature axes. Describe these outputs as views of the fitted model’s geometry.

The output is `outputs/boundary_3d.png`.

[Lecture · slides 50–52](task-sources/Task-2.pdf) · [Open tasks.py](tasks.py)

## Task #3

Show how the same binary classifier's probability changes throughout the three-feature space. Complete `plot_probability_3d(ax, model, X, y)`.

A colored 3D probe grid is one valid approach. Color each probe by a named species probability, label all three feature axes and use a fixed 0–1 probability scale. Probability slices may accompany the required 3D view. The binary model's `classes_` is `[1, 2]`, corresponding to versicolor and virginica, so read its probability columns in that order.

The output is `outputs/probability_3d.png`. Page 54 demonstrates an optional overlay combining the decision plane and probability probes.

[Lecture · slide 53](task-sources/Task-3.pdf) · [Open tasks.py](tasks.py) · [Read the supplied model and data pipeline](main.py)

## Task #4

Add an explained extension that helps the reader answer a question about the classifier. Examples include combining the 3D boundary and probability view, or replaying saved classifier states as an animation.

`draw_frame(ax, state, grid, shape, X, y)` is an optional hook for a saved-state extension. Choose the functions and output filenames appropriate to your own extension. Include its output and explain what you implemented and what it makes visible.

Include your extension output alongside the six core figures and identify your contribution in the report.

For a saved-state replay, use the [saved weights and biases](data/learning_states.npz) and [accuracy history](data/learning_history.csv). Each of the 301 rows in the history records one epoch. At epoch `e`, `weights[e]` has shape `(2, 3)` and `biases[e]` has shape `(3,)`. The states take standardized petal measurements in the order `[petal length, petal width]`. Use the scaler fitted on the supplied training split.

[Lecture · slides 54–57](task-sources/Task-4.pdf) · [Open tasks.py](tasks.py)

## Report and submission

Submit your implementation, the figures for Tasks #1–3, the output for Task #4 and a report connecting your explanations to those figures.

A strong report explains the axes, units and colors, states the evaluation setup, compares the classifiers, discusses an overlap or error, explains the 3D views and identifies the student's contribution. A synthetic probe is a chosen model input. The 3D model uses all 100 binary samples for fitting, while the 2D comparison evaluates the held-out 45 flowers.

Assessment remains **code 30 + report 70**, with the agreed interview factor.

---

## Student implementation — reproduction guide

Everything below is the student's work. The supplied `main.py`, data and lecture
PDFs are unchanged; all plotting lives in `tasks.py` and the optional extension
in `run_extension.py`.

Code comments and docstrings are written in Chinese (the course and the interview
are conducted in Chinese). Figure labels, titles and legends remain in English:
matplotlib's default font has no Chinese glyphs, so Chinese labels would render
as empty squares, and the English terms match the lecture slides and the report.

### Files

| File | Role |
| --- | --- |
| `tasks.py` | The four required plotting functions + the optional `draw_frame` hook. Contains all shared styling (palette, fonts, colour scales). |
| `run_extension.py` | Task #4: replays the 301 saved `(W, b)` states and writes the extension figure and GIF. |
| `main.py` | Supplied data/model pipeline. Do not edit. |
| `outputs/` | All generated figures (6 core + 2 extension). |
| `requirements.txt` | Dependencies: numpy, matplotlib, scikit-learn, Pillow. |

### Reproduce in two commands

Open a terminal in `project2-visualization-student` (PyCharm / VS Code terminal),
select the project interpreter, then:

```bash
python -m pip install -r requirements.txt
python main.py --completed     # six core figures, exits 0 only if all are drawn
python run_extension.py        # Task #4 figure + animation
```

`main.py --completed` prints `Unfinished plotting calls: 0`. Both scripts use the
`Agg` backend, so no window is needed. All figures are written at 160 dpi.

### Generated outputs

| File | Task | What it shows |
| --- | --- | --- |
| `logistic_regions.png` | #1 | Logistic-regression decision regions + measured flowers |
| `logistic_probabilities.png` | #1 | Three class-probability panels, logistic regression |
| `forest_regions.png` | #1 | Random-forest decision regions + measured flowers |
| `forest_probabilities.png` | #1 | Three class-probability panels, random forest |
| `boundary_3d.png` | #2 | Binary flowers and the `P(virginica) = 0.5` plane |
| `probability_3d.png` | #3 | 3D probe lattice coloured by `P(virginica)` |
| `learning_replay.png` | #4 | **Extension**: four training snapshots + accuracy curves |
| `learning_replay.gif` | #4 | **Extension**: 51-frame animation of the learning process |

### Visual language used in every figure

- Blue / amber / rose = measured setosa / versicolor / virginica; pale tints of
  the same three colours = the model's predicted class regions.
- `viridis` on a **fixed 0–1 scale** for all probability pictures; every panel
  has its own labelled colourbar. Dashed contours mark `P = 0.5`.
- Axes always carry names and **cm units** ($x_2$ sepal width, $x_3$ petal
  length, $x_4$ petal width). Measured flowers are drawn on top with dark edges
  so a disagreement with the background colour is easy to spot.
- In `probability_3d.png` the coloured dots are **synthetic probes** (chosen
  model inputs, not flowers); open circles are the real flowers.

### Task #4 extension (student contribution)

**Question:** how do the predicted regions change while `W` and `b` are learned,
if the flowers and the probe grid stay fixed?

`data/learning_states.npz` stores 301 saved states: `weights[e]` is `(2, 3)` and
`biases[e]` is `(3,)`. Inputs are standardized `[petal length, petal width]`, so
`run_extension.py` rebuilds the **same** `StandardScaler` (fit on the 105 training
rows) and the **same** 160×120 probe grid as `main.py`. For each state it computes
`scaler.transform(grid) @ W + b`, takes the argmax, and calls `draw_frame`.
There is **no retraining** — the saved parameters are replayed as-is.

`learning_replay.png` shows snapshots at epochs 0 / 15 / 60 / 300 above the
training and validation accuracy curves from `learning_history.csv` (with the
generalization gap shaded). `learning_replay.gif` animates 51 evenly sampled
epochs. The figures make visible that early states produce implausible regions,
the boundaries sweep across the versicolor/virginica overlap, and the final
validation accuracy reaches 41/45 = 91.1%.

### Facts for the report and the interview

- Split: stratified 105 train / 45 validation, `random_state=42`; the scaler is
  fitted on the training rows only.
- Validation accuracy: logistic regression **41/45 = 91.1%**, random forest
  **43/45 = 95.6%** (same held-out rows).
- The 3D binary model is fitted on **all 100** versicolor/virginica flowers in
  raw cm; the 2D comparison is evaluated on the **45** held-out flowers.
- `classes_` is `[0,1,2]` for the three-species models and `[1,2]` for the binary
  one, so `P(virginica)` is column 2 in 2D but column 1 in 3D. The code locates
  it from `classes_` instead of hard-coding a column.
- The score `s = w·x + b` is linear, therefore `s = 0` (`q = 0.5`) is a plane.
  `boundary_3d.png` clips that plane exactly to the data cube.
- Overlap / error to discuss: versicolor and virginica meet around petal length
  4.8–5.2 cm and petal width 1.5–1.8 cm; several flowers sit on the wrong side
  of the boundary. The random forest also predicts a spurious setosa region in
  the bottom-right corner (`x3 > 5`, `x4 < 0.7`) where no flower was observed —
  a useful extrapolation artefact.
- Report checklist: ≤ 5 pages, explain axes / units / colours and the evaluation
  setup, compare both classifiers and their figures, discuss one overlap or
  error, explain the 3D views, and **highlight the Task #4 contribution in red**.
