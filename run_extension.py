"""任务 4 扩展：回放已保存的分类器状态（不重新训练）。

本扩展要回答的问题
--------------------
「如果花朵和探针网格固定不动，随着 W 和 b 被学习出来，预测的决策区域
是如何一步步变化的？」

data/learning_states.npz 保存了 301 组 (W, b)，对应一个在标准化后的
[花瓣长度, 花瓣宽度] 上训练的线性 softmax 分类器。本脚本复用与 main.py
完全相同的 StandardScaler 和同一张探针网格，并调用 tasks.draw_frame()
逐帧绘制。产出两个文件：

    outputs/learning_replay.png   四个快照 + 准确率曲线（放进报告）
    outputs/learning_replay.gif   整个学习过程的短动画

在生成六张核心图之后运行：

    python run_extension.py

所有模型拟合都在 main.py 中完成；本脚本只是回放已保存的参数。
图内文字保持英文，原因见 tasks.py 开头的说明。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # 无窗口渲染，与 main.py 一致
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (CLASS_COLORS, GRID, INK, MUTED, _species_handles,
                   draw_frame)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DATA = ROOT / "data"


def load_pipeline():
    """重建与 main.py 完全一致的划分、scaler 和探针网格。"""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160),
                         np.linspace(-0.1, 2.8, 120))
    # 原始厘米坐标，标准化在 draw_frame 内部完成
    grid = np.c_[xx.ravel(), yy.ravel()]
    return X, y, scaler, xx, yy, grid


def load_states():
    """读取 301 组保存状态以及对应的准确率历史。"""
    states = np.load(DATA / "learning_states.npz")
    history = np.genfromtxt(DATA / "learning_history.csv",
                            delimiter=",", names=True)
    return states["weights"], states["biases"], history


def make_state(e, W, b, scaler, xx, yy, history):
    """把某一 epoch 的参数和固定的绘图上下文打包成一个状态字典。"""
    return {
        "W": W[e], "b": b[e], "scaler": scaler, "xx": xx, "yy": yy,
        "epoch": e,
        "train_acc": float(history["train_accuracy"][e]),
        "val_acc": float(history["val_accuracy"][e]),
    }


# --------------------------------------------------------------------------- #
# 图 A：四个训练快照 + 准确率曲线
# --------------------------------------------------------------------------- #
def make_summary_png(X, y, scaler, xx, yy, grid, W, b, history):
    epochs = [0, 15, 60, 300]
    fig = plt.figure(figsize=(13.6, 9.0), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.02, 0.82])
    fig.suptitle(
        "Learning replay: how decision regions emerge while W and b are learned",
        fontsize=14, color=INK,
    )

    top = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for ax, e in zip(top, epochs):
        draw_frame(ax, make_state(e, W, b, scaler, xx, yy, history),
                   grid, xx.shape, X, y)

    # 整张图共用一个物种图例，放在第一个快照里。
    top[0].legend(handles=_species_handles(), loc="upper left",
                  title="Measured species", title_fontsize=8,
                  fontsize=8, borderpad=0.5, handletextpad=0.5)

    ax = fig.add_subplot(gs[1, :])
    ep = history["epoch"]
    tr = history["train_accuracy"]
    va = history["val_accuracy"]
    ax.plot(ep, tr, color=CLASS_COLORS[0], linewidth=2.2,
            label="Training accuracy (105 flowers)")
    ax.plot(ep, va, color=CLASS_COLORS[2], linewidth=2.2,
            label="Validation accuracy (45 held-out flowers)")
    ax.fill_between(ep, va, tr, color=MUTED, alpha=0.09,
                    label="Generalization gap")
    for e in epochs:
        ax.axvline(e, color=GRID, linewidth=1.0, linestyle="--", zorder=0)
        ax.scatter([e], [va[e]], s=34, color=CLASS_COLORS[2],
                   edgecolors="white", linewidths=0.8, zorder=3)
        # 标签放在标记上方；首尾两个向内侧偏移，避免被坐标轴边缘裁掉。
        if e == 0:
            offset, align = (7, 9), "left"
        elif e == 300:
            offset, align = (-7, 9), "right"
        else:
            offset, align = (0, 9), "center"
        ax.annotate(f"epoch {e}", (e, va[e]), xytext=offset,
                    textcoords="offset points", ha=align,
                    fontsize=8, color=MUTED,
                    bbox=dict(facecolor="white", edgecolor="none",
                              alpha=0.8, pad=1.5))
    ax.set_xlim(0, 300)
    ax.set_ylim(0.2, 1.02)
    ax.set_xlabel("Training epoch (saved state)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy of the same saved states · flowers and probe grid fixed",
                 fontsize=11.5, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#AAB4BF")
    ax.spines["bottom"].set_color("#AAB4BF")
    ax.legend(loc="lower right", ncol=3, frameon=True, fontsize=9)

    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / "learning_replay.png", dpi=160)
    plt.close(fig)
    print("SAVED learning_replay.png")


# --------------------------------------------------------------------------- #
# 图 B：全部状态的 GIF 动画（按步长抽样以控制文件大小）
# --------------------------------------------------------------------------- #
def make_gif(X, y, scaler, xx, yy, grid, W, b, history, step=6):
    fig = plt.figure(figsize=(6.6, 5.0), dpi=110, layout="constrained")
    ax = fig.add_subplot()
    frames = []
    for e in range(0, 301, step):
        ax.clear()
        draw_frame(ax, make_state(e, W, b, scaler, xx, yy, history),
                   grid, xx.shape, X, y)
        ax.set_title(f"Learning replay · epoch {e:3d} / 300 · "
                     f"val {history['val_accuracy'][e]:.1%}",
                     fontsize=11.5, color=INK)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[..., :3].copy()).convert("RGB"))
    plt.close(fig)

    frames[0].save(
        OUT / "learning_replay.gif", save_all=True,
        append_images=frames[1:], duration=110, loop=0, optimize=False,
    )
    print(f"SAVED learning_replay.gif ({len(frames)} frames)")


def main():
    X, y, scaler, xx, yy, grid = load_pipeline()
    W, b, history = load_states()
    make_summary_png(X, y, scaler, xx, yy, grid, W, b, history)
    make_gif(X, y, scaler, xx, yy, grid, W, b, history)


if __name__ == "__main__":
    main()
