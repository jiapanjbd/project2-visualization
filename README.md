# Project 2 · Classifier visualization

## 中文导读（学生补充）

本项目用 Matplotlib 把 Iris 数据集上训练好的分类器「如何做决策」画出来：二维决策区域与类别概率、三维决策平面与概率探针，另含一个自选扩展（训练过程回放）。

**语言说明**：课程讲义、变量名与命令行工具为英文；考虑到上课与面试均使用中文，本项目的**代码注释、文档字符串、报告正文以及下方「学生实现说明」全部使用中文**。图片内的坐标轴、标题、图例仍保留英文——Matplotlib 默认字体不含中文字形，写中文会显示成方块，且英文术语与讲义、报告一致。

**复现只需三条命令**（在项目根目录的终端执行）：

```bash
python -m pip install -r requirements.txt   # 首次运行需安装依赖
python main.py --completed                  # 生成 6 张核心图
python run_extension.py                     # 生成 Task 4 扩展图与动画
```

成功时打印 `Unfinished plotting calls: 0`，全部图片输出到 `outputs/`（8 个文件）。详细说明见下方「学生实现说明」。

下方英文部分为**课程压缩包自带的原始说明**，保留未改动，便于与讲义逐条对照。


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

## 学生实现说明（复现指南）

以下内容为**学生完成的部分**。课程提供的 `main.py`、数据与讲义 PDF 均未改动；全部绘图代码集中在 `tasks.py`，自选扩展在 `run_extension.py`。

### 文件一览

| 文件 | 作用 |
| --- | --- |
| `tasks.py` | 四个必做绘图函数 + 可选的 `draw_frame` 钩子；包含统一的配色、字体、色标等视觉规范 |
| `run_extension.py` | Task 4 扩展：回放 301 个已保存的 `(W, b)` 状态，输出静态图与 GIF 动画 |
| `main.py` | 课程提供的数据/模型流水线，**请勿修改** |
| `outputs/` | 全部生成图片（6 张核心图 + 2 个扩展输出） |
| `requirements.txt` | 依赖：numpy、matplotlib、scikit-learn、Pillow |

### 两条命令复现

在项目根目录打开终端（PyCharm / VS Code 终端），选好项目解释器后执行：

```bash
python -m pip install -r requirements.txt
python main.py --completed     # 六张核心图；仍有未实现函数时会以非零码退出
python run_extension.py        # Task 4 扩展图 + 动画
```

`main.py --completed` 会打印 `Unfinished plotting calls: 0`。两个脚本都使用 `Agg` 后端，无需图形窗口；所有图片以 160 dpi 保存。

### 输出清单

| 文件 | 任务 | 内容 |
| --- | --- | --- |
| `logistic_regions.png` | #1 | 逻辑回归决策区域 + 实测花朵 |
| `logistic_probabilities.png` | #1 | 三类别概率面板（逻辑回归） |
| `forest_regions.png` | #1 | 随机森林决策区域 + 实测花朵 |
| `forest_probabilities.png` | #1 | 三类别概率面板（随机森林） |
| `boundary_3d.png` | #2 | 二分类样本与 `P(virginica) = 0.5` 决策平面 |
| `probability_3d.png` | #3 | 按 `P(virginica)` 着色的三维探针网格 |
| `learning_replay.png` | #4 | **扩展**：四个训练快照 + 准确率曲线 |
| `learning_replay.gif` | #4 | **扩展**：51 帧学习过程动画 |

### 统一的视觉规范

- 蓝 / 琥珀 / 玫红 = 实测的 setosa / versicolor / virginica；同色系的浅色 = 模型预测的区域。
- 所有概率图使用 `viridis` 且**固定 0–1 色标**，每个面板都有带标签的色条；虚线为 `P = 0.5` 等值线。
- 坐标轴一律标注名称与 **cm 单位**（$x_2$ 萼宽、$x_3$ 瓣长、$x_4$ 瓣宽）。实测花朵用深色描边画在最上层，与背景颜色不一致的错分点一眼可见。
- `probability_3d.png` 中的彩色点是**合成探针**（人为选定的模型输入，不是真花）；空心圆才是真实观测样本。

### Task 4 扩展（学生贡献）

**问题**：在花朵与探针网格固定不变的前提下，随着 `W` 和 `b` 被逐步学习，预测区域如何变化？

`data/learning_states.npz` 保存了 301 个状态：`weights[e]` 形状 `(2, 3)`，`biases[e]` 形状 `(3,)`。输入是标准化后的 `[瓣长, 瓣宽]`，因此 `run_extension.py` 重建了与 `main.py` **完全相同**的 `StandardScaler`（在 105 个训练样本上拟合）和 160×120 探针网格。对每个状态计算 `scaler.transform(grid) @ W + b` 后取 argmax，再调用 `draw_frame`。**全程不重新训练**，只是原样回放已保存的参数。

`learning_replay.png` 上方是 epoch 0 / 15 / 60 / 300 的四个快照，下方是 `learning_history.csv` 的训练/验证准确率曲线（并标出泛化差距）；`learning_replay.gif` 为 51 帧均匀采样的动画。图中可见：早期状态的区域明显不合理，边界在 versicolor/virginica 重叠带扫过，最终验证准确率达到 41/45 = 91.1%。

### 报告与面试要点

- 划分：分层抽样 105 训练 / 45 验证，`random_state=42`；`StandardScaler` **仅在训练集上 fit**。
- 验证准确率：逻辑回归 **41/45 = 91.1%**，随机森林 **43/45 = 95.6%**（同一批留出样本）。
- 三维二分类模型用**全部 100 朵** versicolor/virginica 花朵、以原始 cm 单位拟合；二维对比在 **45 朵**留出花朵上评估。
- 三分类模型 `classes_ = [0,1,2]`，二分类模型 `classes_ = [1,2]`，因此 `P(virginica)` 在二维是第 2 列、在三维是第 1 列；代码通过 `classes_` 定位列，不写死下标。
- 打分 `s = w·x + b` 是线性的，所以 `s = 0`（即 `q = 0.5`）是一个**平面**；`boundary_3d.png` 把该平面精确裁剪到数据盒内。
- 可讨论的重叠 / 错分：瓣长 4.8–5.2 cm、瓣宽 1.5–1.8 cm 附近 versicolor 与 virginica 相互重叠，若干花朵落在边界错误一侧；随机森林还在右下角（`x3 > 5`、`x4 < 0.7`）无样本处预测出虚假的 setosa 区域，是典型的外推伪影。
- 报告自查：≤5 页；解释坐标轴 / 单位 / 颜色与评估设置；比较两个分类器及其图形；讨论一处重叠或错分；解释三维视图；**Task 4 贡献用红色高亮**。
