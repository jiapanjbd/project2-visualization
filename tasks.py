"""完成四个可视化任务。拟合与绘图保持分离：数据/模型流水线在 main.py，本模块只负责画图。

设计说明（针对老师强调的图片美观性）
------------------------------------
六张核心图共用一套视觉语言，使报告里的插图看起来是同一组图：

* 三种鸢尾花固定用蓝 / 琥珀 / 玫红，预测区域用同色系的浅色调；
* 所有概率图统一使用感知均匀的 viridis 色图，并且固定 0--1 色标；
* 每根坐标轴都写明名称与厘米单位，概率图都配有带标签的色条；
* 实测花朵用深色描边、画在模型输出之上，方便一眼看出花朵与背景色不一致的地方；
* 克制的字号、浅色网格线，不堆砌多余装饰。

注意：图内的坐标轴、标题、图例文字仍使用英文。matplotlib 默认字体
DejaVu Sans 不含中文字形，直接写中文会显示成方块，而且英文标签与课程
讲义、Overleaf 报告里的术语一致。代码注释按上课与面试语言改为中文。
"""

from __future__ import annotations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# --------------------------------------------------------------------------- #
# 全局视觉规范
# --------------------------------------------------------------------------- #

INK = "#2B3138"          # 主文字 / 散点描边
MUTED = "#6B7480"        # 次要文字
GRID = "#C9D2DC"         # 网格线
PLANE = "#546A7B"        # 决策平面

# sklearn 固定的类别编号：0 setosa，1 versicolor，2 virginica。
CLASS_COLORS = ["#3E7CB1", "#E0A23C", "#C65F63"]
PALE_COLORS = ["#DCE9F6", "#FAECD3", "#F6DADD"]
CLASS_NAMES = ("setosa", "versicolor", "virginica")
PROB_CMAP = plt.get_cmap("viridis")
PROB_NORM = Normalize(vmin=0.0, vmax=1.0)   # 所有面板共用的固定色标
PROB_LEVELS = np.linspace(0.0, 1.0, 21)     # 所有面板用同一组分档

# 用一组 rcParams 统一所有图的字号与边距，避免每张图风格不一致。
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#9AA6B2",
    "axes.linewidth": 0.7,
    "axes.titlepad": 8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.fontsize": 9,
    "legend.framealpha": 0.92,
    "legend.facecolor": "white",
    "legend.edgecolor": "#DCE3EA",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def _clean_2d(ax):
    """2D 坐标轴的统一轻量化样式：去掉上/右边框，加浅色网格。"""
    ax.set_facecolor("#FCFDFE")
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#AAB4BF")
    ax.tick_params(direction="out", length=3.2, width=0.7, colors=INK)


def _species_handles():
    """可复用的图例句柄：每个实测物种一个彩色圆点。"""
    return [
        Line2D([0], [0], marker="o", linestyle="none", markersize=6.5,
               markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.6,
               label=n)
        for c, n in zip(CLASS_COLORS, CLASS_NAMES)
    ]


def _scatter_flowers(ax, X, y, size=34):
    """叠加实测花朵：颜色表示真实物种，深色描边保证在浅色背景上清晰。"""
    ax.scatter(
        X[:, 0], X[:, 1],
        c=[CLASS_COLORS[int(t)] for t in y],
        s=size, edgecolors=INK, linewidths=0.55, alpha=0.95, zorder=3,
    )


def _plane_polygon(w, b, bounds):
    """求「平面 w.x + b = 0」与轴对齐长方体相交得到的多边形顶点（按序）。

    返回决策平面在可视区域内的那部分。把平面裁到立方体里，比在粗网格上解出
    x4 再画 plot_surface 更干净：结果是一个完整的凸多边形，不会溢出坐标盒，
    也不会出现破洞或锯齿状边缘。做法是求平面与立方体 12 条棱的交点，再按
    平面内的极角排序。
    """
    lo = np.array([v[0] for v in bounds], dtype=float)
    hi = np.array([v[1] for v in bounds], dtype=float)

    # 立方体的 12 条棱，每条只生成一次：从位于该轴低端的角点出发。
    corners = np.array(np.meshgrid(*bounds, indexing="ij")).reshape(3, -1).T
    edges = []
    for corner in corners:
        for axis in range(3):
            if abs(corner[axis] - lo[axis]) < 1e-12:
                neighbour = corner.copy()
                neighbour[axis] = hi[axis]
                edges.append((corner, neighbour))

    points = []
    for p0, p1 in edges:
        f0 = float(w @ p0 + b)
        f1 = float(w @ p1 + b)
        if f0 * f1 < 0:                       # 平面穿过这条棱
            t = f0 / (f0 - f1)
            points.append(p0 + t * (p1 - p0))
        elif abs(f0) < 1e-9:
            points.append(p0.astype(float))
        elif abs(f1) < 1e-9:
            points.append(p1.astype(float))

    if not points:
        return np.empty((0, 3))
    pts = np.array(points)
    # 平面恰好经过角点时会产生重复交点，这里去重。
    keep = [0]
    for i in range(1, len(pts)):
        if np.all(np.linalg.norm(pts[i] - pts[keep], axis=1) > 1e-7):
            keep.append(i)
    pts = pts[keep]
    if len(pts) < 3:
        return pts

    # 用平面内的一组基向量，把顶点按绕质心的角度排序。
    centre = pts.mean(axis=0)
    n = w / np.linalg.norm(w)
    ref = np.array([0.0, 0.0, 1.0])
    if abs(n @ ref) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    d = pts - centre
    angles = np.arctan2(d @ v, d @ u)
    return pts[np.argsort(angles)]


def _style_3d(ax, title, xlabel, ylabel, zlabel):
    """3D 统一样式：浅色面板、细网格、清晰的三轴标签与固定视角。"""
    ax.set_title(title, color=INK, pad=10)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_zlabel(zlabel, labelpad=7)
    ax.tick_params(labelsize=8.5, colors=INK, pad=2)
    ax.grid(True, color=GRID, linewidth=0.45, alpha=0.6)
    for pane, tint in zip(
        (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane),
        ("#F1F5F9", "#F7F9FC", "#EDF2F7"),
    ):
        pane.set_facecolor(tint)
        pane.set_edgecolor("#D8E0E8")
    ax.xaxis.pane.set_alpha(0.9)
    ax.yaxis.pane.set_alpha(0.9)
    ax.zaxis.pane.set_alpha(0.9)
    ax.view_init(elev=21, azim=-58)


# --------------------------------------------------------------------------- #
# 任务 1，讲义 43--46 页：2D 决策区域
# --------------------------------------------------------------------------- #
def plot_regions(ax, xx, yy, region, X, y):
    """在实测花朵背后画出模型预测的分类区域。

    参数
    ----
    xx, yy : (120, 160) 的探针坐标，单位为原始厘米
             （横轴花瓣长度，纵轴花瓣宽度）。
    region : (120, 160) 的预测类别编号（0/1/2），main.py 已由
             predict_proba 的 argmax 结果 reshape 得到。
    X, y   : 全部 150 朵实测花及其真实标签。

    contourf 画出模型在整个空间的回答，scatter 再叠加真实花朵，用来观察
    花朵颜色与背景颜色不一致的地方。绘图范围取自传入的探针网格，因此两个
    分类器使用完全相同的坐标（任务 1 的明确要求）。
    """
    # 离散分档让三类区域呈现干净的纯色块，避免插值造成的杂色。
    ax.contourf(
        xx, yy, region,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=PALE_COLORS, alpha=0.95, zorder=1,
    )
    _scatter_flowers(ax, X, y)

    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel("Petal length  $x_3$  (cm)")
    ax.set_ylabel("Petal width  $x_4$  (cm)")
    ax.set_title("Predicted decision regions and measured flowers")
    _clean_2d(ax)

    ax.legend(handles=_species_handles(), loc="upper left",
              title="Measured species", title_fontsize=8.5,
              borderpad=0.6, handletextpad=0.6)
    ax.text(0.985, 0.02, "shaded background = predicted class",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2))


# --------------------------------------------------------------------------- #
# 任务 1，讲义 47--49 页：每个分类器的类别概率图
# --------------------------------------------------------------------------- #
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """每个物种一张概率面板，全部共用 0--1 色标。

    probabilities 形状为 (120, 160, 3)：第 k 层是各探针处 P(class_names[k])。
    main.py 用 p.reshape(*xx.shape, -1) 构造它，因此列顺序跟随 model.classes_
    （三分类模型为 0, 1, 2）。三个面板使用完全相同的 21 个分档和同一个
    Normalize(0, 1)，这正是三张图可以直接互相比较的原因。虚线 0.5 等高线
    标出该物种与其他类别打成平手的位置。
    """
    axes = np.atleast_1d(axes).ravel()
    for k, ax in enumerate(axes[: probabilities.shape[-1]]):
        name = str(class_names[k])
        p = probabilities[..., k]

        im = ax.contourf(xx, yy, p, levels=PROB_LEVELS,
                         cmap=PROB_CMAP, vmin=0.0, vmax=1.0, zorder=1)
        # 0.5 等高线是该物种的「平手线」，用来解释模型在哪里最不确定。
        ax.contour(xx, yy, p, levels=[0.5], colors=INK,
                   linewidths=1.0, linestyles="--", alpha=0.85, zorder=2)

        ax.set_xlim(float(xx.min()), float(xx.max()))
        ax.set_ylim(float(yy.min()), float(yy.max()))
        ax.set_xlabel("Petal length  $x_3$  (cm)")
        ax.set_ylabel("Petal width  $x_4$  (cm)")
        ax.set_title(f"$P(\\mathrm{{{name}}})$")
        _clean_2d(ax)

        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.9, pad=0.02,
                                  ticks=[0.0, 0.5, 1.0])
        cbar.set_label("probability", fontsize=8.5, color=MUTED, labelpad=3)
        cbar.ax.tick_params(labelsize=8, colors=INK, length=2.5)
        cbar.outline.set_edgecolor("#B9C3CD")

    axes[0].text(0.02, 0.96, "dashed line:  $P = 0.5$",
                 transform=axes[0].transAxes, va="top",
                 fontsize=8.5, color=MUTED,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))


# --------------------------------------------------------------------------- #
# 任务 2，讲义 50--52 页：二分类决策平面
# --------------------------------------------------------------------------- #
def plot_boundary_3d(ax, model, X, y):
    """二分类实测花朵，以及 P(virginica) = 0.5 的那个平面。

    三个特征依次是萼宽 x2、花瓣长 x3、花瓣宽 x4，单位都是原始厘米
    （提供的 model3 就是在原始单位上拟合的）。逻辑回归的得分
    s = w2*x2 + w3*x3 + w4*x4 + b 是线性的，所以 s = 0（即 q = 0.5 平手）
    恰好是一个平面。这里不采用讲义里「解出 x4 再画曲面」的做法，而是精确
    求平面与数据盒的交多边形，画成一个完整、不越界的半透明平面。
    """
    w = model.coef_[0]
    b = float(model.intercept_[0])

    # 平面是无限延伸的，必须裁剪到坐标轴实际显示的长方体内。
    # 与 12 条棱求交得到一个干净的凸多边形，不会出现溢出或破洞。
    pad = 0.15
    bounds = (
        (X[:, 0].min() - pad, X[:, 0].max() + pad),
        (X[:, 1].min() - pad, X[:, 1].max() + pad),
        (X[:, 2].min() - 0.15, X[:, 2].max() + 0.15),
    )
    poly = _plane_polygon(w, b, bounds)
    ax.add_collection3d(Poly3DCollection(
        [poly], facecolor=PLANE, edgecolor="#41576B",
        linewidth=1.1, alpha=0.22, zorder=1,
    ))

    # 两个实测物种：versicolor (y=1) 与 virginica (y=2)。
    # 关闭 depthshade，避免颜色被深度自动调暗，保证类别色准确。
    for cls, color, label in ((1, CLASS_COLORS[1], "versicolor"),
                              (2, CLASS_COLORS[2], "virginica")):
        m = y == cls
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], c=color, s=30,
                   edgecolors=INK, linewidths=0.5, depthshade=False,
                   label=label, zorder=3)

    eq = (f"$s = {w[0]:+.2f}x_2 {w[1]:+.2f}x_3 "
          f"{w[2]:+.2f}x_4 {b:+.2f} = 0$")
    _style_3d(
        ax,
        "Binary decision boundary:  $P(\\mathrm{virginica}) = 0.5$\n" + eq,
        "Sepal width  $x_2$  (cm)",
        "Petal length  $x_3$  (cm)",
        "Petal width  $x_4$  (cm)",
    )
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])

    handles = [Patch(facecolor=PLANE, alpha=0.26, label="$s=0$ plane")] + [
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.6,
               label=n)
        for c, n in ((CLASS_COLORS[1], "versicolor"),
                     (CLASS_COLORS[2], "virginica"))
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.94),
              borderpad=0.6, handletextpad=0.6)


# --------------------------------------------------------------------------- #
# 任务 3，讲义 53 页：三维空间中的概率
# --------------------------------------------------------------------------- #
def plot_probability_3d(ax, model, X, y):
    """用 P(virginica) 给三维探针网格着色，色标固定为 0--1。

    二分类模型的 classes_ 是 [1, 2]。这里从 classes_ 定位 virginica 对应的
    列，而不是硬编码「第 1 列」，这样即使类别顺序改变图仍然正确。探针是
    人为合成的模型输入（覆盖实测数据范围的 11x15x11 栅格），不是真实花朵；
    真实花朵按讲义 53 页的要求画成空心圆圈叠加在上面。
    """
    virginica_id = 2
    q_col = int(np.flatnonzero(model.classes_ == virginica_id)[0])

    # 探针栅格：11 x 15 x 11 = 1815 次查询，与讲义一致；三轴单位均为厘米。
    axes_ranges = [
        np.linspace(X[:, j].min() - 0.15, X[:, j].max() + 0.15, n)
        for j, n in enumerate((11, 15, 11))
    ]
    g2, g3, g4 = np.meshgrid(*axes_ranges, indexing="ij")
    probes = np.column_stack((g2.ravel(), g3.ravel(), g4.ravel()))
    q = model.predict_proba(probes)[:, q_col]      # 每个探针一个 P(virginica)

    ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2],
               c=q, cmap=PROB_CMAP, norm=PROB_NORM,
               s=15, alpha=0.42, depthshade=False,
               edgecolors="none", zorder=1)

    # 空心圆圈 = 实测花朵；上面的彩色点是合成探针。
    ax.scatter(X[:, 0], X[:, 1], X[:, 2],
               facecolors="none", edgecolors=INK, linewidths=0.9,
               s=38, depthshade=False, zorder=3)

    _style_3d(
        ax,
        "$P(\\mathrm{virginica})$ throughout the 3D feature space",
        "Sepal width  $x_2$  (cm)",
        "Petal length  $x_3$  (cm)",
        "Petal width  $x_4$  (cm)",
    )

    cbar = ax.figure.colorbar(
        ScalarMappable(norm=PROB_NORM, cmap=PROB_CMAP), ax=ax,
        shrink=0.62, pad=0.12, ticks=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    cbar.set_label("$P(\\mathrm{virginica})$   (fixed 0--1 scale)",
                   fontsize=9, labelpad=6)
    cbar.ax.tick_params(labelsize=8, colors=INK, length=2.5)
    cbar.outline.set_edgecolor("#B9C3CD")

    ax.text2D(0.02, 0.965,
              "coloured dots: synthetic probes   /   open circles: measured flowers",
              transform=ax.transAxes, fontsize=8.5, color=MUTED)


# --------------------------------------------------------------------------- #
# 任务 4，讲义 54--57 页：保存状态扩展的可选钩子
# --------------------------------------------------------------------------- #
def draw_frame(ax, state, grid, shape, X, y):
    """任务 4 可选钩子：在固定网格上回放某一个保存的 (W, b) 状态。

    run_extension.py 用它生成学习回放图和 GIF。这里不重新训练，参数直接来自
    保存的状态。

    参数
    ----
    state : 字典，包含
        "W"      (2, 3) 该 epoch 的权重矩阵，
        "b"      (3,)   偏置向量，
        "scaler" 在给定训练划分上拟合的 StandardScaler，
        "xx","yy" 原始厘米单位的探针网格（花瓣长度 / 宽度），
        "epoch"  整数，用于标题，
        "train_acc", "val_acc"（可选）用于标题里的准确率。
    grid : (N, 2) 原始厘米单位的探针坐标，列顺序与 X 一致。
    shape : (ny, nx) 预测标签 reshape 的目标形状。
    X, y : 全部 150 朵花（原始厘米）及标签，每一帧都保持不变。

    保存的模型状态接收的是「标准化后」的输入，所以要先
    scaler.transform(grid) 再做矩阵乘法，与讲义的 read_model_states.py 一致。
    """
    W, b = state["W"], state["b"]
    scores = state["scaler"].transform(grid) @ W + b
    labels = scores.argmax(axis=1).reshape(shape)

    ax.contourf(state["xx"], state["yy"], labels,
                levels=[-0.5, 0.5, 1.5, 2.5], colors=PALE_COLORS,
                alpha=0.95, zorder=1)
    _scatter_flowers(ax, X, y, size=26)

    ax.set_xlim(float(state["xx"].min()), float(state["xx"].max()))
    ax.set_ylim(float(state["yy"].min()), float(state["yy"].max()))
    ax.set_xlabel("Petal length  $x_3$  (cm)", fontsize=9)
    ax.set_ylabel("Petal width  $x_4$  (cm)", fontsize=9)
    tr = state.get("train_acc")
    va = state.get("val_acc")
    suffix = (f"   train {tr:.1%} / val {va:.1%}"
              if tr is not None and va is not None else "")
    ax.set_title(f"epoch {state['epoch']}{suffix}", fontsize=10.5)
    _clean_2d(ax)
    ax.tick_params(labelsize=8)
