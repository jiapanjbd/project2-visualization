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

## 实现说明

四个必做函数写在 `tasks.py`，Task 4 的扩展在 `run_extension.py`。`main.py`、数据文件和讲义 PDF 都没有改动。

### 复现

在项目根目录打开终端：

```bash
python -m pip install -r requirements.txt
python main.py --completed
python run_extension.py
```

`main.py --completed` 打印 `Unfinished plotting calls: 0` 就表示六个绘图调用都完成了，8 个输出文件都在 `outputs/`。两个脚本都用 Agg 后端，不需要图形窗口，图片以 160 dpi 保存。

### 输出文件

| 文件 | 内容 |
| --- | --- |
| `logistic_regions.png`、`forest_regions.png` | Task 1：逻辑回归与随机森林的决策区域 |
| `logistic_probabilities.png`、`forest_probabilities.png` | Task 1：三个类别的概率面板，共用 0–1 色标 |
| `boundary_3d.png` | Task 2：`P(virginica) = 0.5` 的决策平面与观测样本 |
| `probability_3d.png` | Task 3：按 `P(virginica)` 着色的三维探针网格 |
| `learning_replay.png` | Task 4：四个训练快照与准确率曲线 |
| `learning_replay.gif` | Task 4：51 帧动画 |

二维图的背景来自合成探针点：在坐标平面上取 160×120 个假想位置，交给模型预测后铺成颜色；散点才是实测花朵。三条坐标轴的单位都是 cm，蓝、琥珀、玫红分别对应 setosa、versicolor、virginica。概率图的虚线是 `P = 0.5`。

### Task 4：训练状态回放

`data/learning_states.npz` 里存了 301 个 epoch 的 `weights`（形状 `(2, 3)`）和 `biases`（形状 `(3,)`），对应标准化后的 `[花瓣长, 花瓣宽]`。`run_extension.py` 重建了和 `main.py` 一样的 `StandardScaler`（只在 105 个训练样本上 fit）与 160×120 网格，把每个状态的 `W, b` 代回 `s = X @ W + b` 再取 argmax 重画决策区域，没有重新训练模型。

`learning_replay.png` 上面是 epoch 0、15、60、300 的四个快照，下面是 `learning_history.csv` 的训练/验证准确率曲线。可以看到早期边界明显不合理，之后逐渐移过 versicolor 与 virginica 的重叠带。这部分和 `run_extension.py` 是我的自选扩展，报告里单独用红字标出。
