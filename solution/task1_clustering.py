# -*- coding: utf-8 -*-
"""任务1：图像无监督聚类

对 Cluster/dataset 下 600 张图像（6 类，每类 100 张）做无监督聚类。
特征：HSV 颜色直方图 + 灰度直方图 + 梯度方向直方图 + GLCM 纹理统计 + 下采样灰度。
模型：KMeans（k=6），先标准化，再用 PCA 降维。
评估：ARI / NMI / 聚类纯度 / 匈牙利匹配准确率。
"""

import json
import os
from glob import glob

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
)
from sklearn.preprocessing import StandardScaler


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DATASET = os.path.join(PROJECT, "Dataset")
BASE = os.path.join(DATASET, "Cluster")
OUT = os.path.join(HERE, "outputs")
CLASSES = ["cable", "tile", "bottle", "pill", "leather", "transistor"]


def color_histogram(img_rgb, size=(96, 96)):
    """HSV 三通道直方图，返回拼接后的归一化向量。"""
    img = img_rgb.resize(size)
    hsv = np.array(img.convert("HSV")).astype(np.float32) / 255.0
    h = np.histogram(hsv[:, :, 0], bins=18, range=(0, 1))[0]
    s = np.histogram(hsv[:, :, 1], bins=8, range=(0, 1))[0]
    v = np.histogram(hsv[:, :, 2], bins=8, range=(0, 1))[0]
    hist = np.concatenate([h, s, v]).astype(np.float32)
    hist /= (hist.sum() + 1e-9)
    return hist


def gray_histogram(gray, bins=16):
    hist = np.histogram(gray, bins=bins, range=(0, 255))[0].astype(np.float32)
    hist /= (hist.sum() + 1e-9)
    return hist


def gradient_orientation_histogram(gray, bins=12):
    """Sobel 梯度方向直方图（按幅值加权），含少量幅值统计。"""
    gx = np.gradient(gray.astype(np.float32), axis=1)
    gy = np.gradient(gray.astype(np.float32), axis=0)
    mag = np.sqrt(gx**2 + gy**2)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)  # [0, 1)
    hist = np.histogram(ang, bins=bins, range=(0, 1), weights=mag)[0].astype(np.float32)
    hist /= (hist.sum() + 1e-9)
    mag_mean = float(mag.mean())
    mag_std = float(mag.std())
    return np.concatenate([hist, np.array([mag_mean / 255.0, mag_std / 255.0], dtype=np.float32)])


def glcm_features(gray, levels=16, offsets=((0, 1), (1, 0), (1, 1), (1, -1))):
    """量化灰度共现矩阵的对比度/能量/同质性/相关性。"""
    g = np.round(gray / 255.0 * (levels - 1)).astype(np.int32)
    feats = []
    for dx, dy in offsets:
        r0 = max(0, -dy)
        r1 = g.shape[0] - max(0, dy)
        c0 = max(0, -dx)
        c1 = g.shape[1] - max(0, dx)
        i = g[r0:r1, c0:c1]
        j = g[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
        glcm = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(glcm, (i.ravel(), j.ravel()), 1.0)
        glcm /= (glcm.sum() + 1e-9)
        ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
        contrast = float(((ii - jj) ** 2 * glcm).sum())
        energy = float((glcm**2).sum())
        homo = float((glcm / (1 + (ii - jj) ** 2)).sum())
        mi, mj = (ii * glcm).sum(), (jj * glcm).sum()
        si = np.sqrt(((ii - mi) ** 2 * glcm).sum()) + 1e-9
        sj = np.sqrt(((jj - mj) ** 2 * glcm).sum()) + 1e-9
        corr = float((((ii - mi) * (jj - mj) * glcm).sum()) / (si * sj))
        feats += [contrast, energy, homo, corr]
    return np.array(feats, dtype=np.float32)


def extract_features(path):
    img_rgb = Image.open(path).convert("RGB")
    gray128 = np.array(img_rgb.convert("L").resize((128, 128)), dtype=np.uint8)
    gray64 = np.array(Image.fromarray(gray128).resize((64, 64)), dtype=np.uint8)
    small = np.array(Image.fromarray(gray128).resize((32, 32)), dtype=np.float32).ravel() / 255.0
    return np.concatenate(
        [
            color_histogram(img_rgb),
            gray_histogram(gray128),
            gradient_orientation_histogram(gray128),
            glcm_features(gray64),
            small,
        ]
    )


def purity(y_true, y_pred):
    n = len(y_true)
    s = 0.0
    for c in np.unique(y_pred):
        mask = y_pred == c
        if mask.sum() == 0:
            continue
        s += np.bincount(y_true[mask]).max()
    return s / n


def cluster_accuracy(y_true, y_pred):
    """把聚类编号与真实类别做最优一对一匹配后的准确率。"""
    cm = np.zeros((len(np.unique(y_pred)), len(np.unique(y_true))), dtype=np.int64)
    for p, t in zip(y_pred, y_true):
        cm[p, t] += 1
    row, col = linear_sum_assignment(-cm)
    return float(cm[row, col].sum() / cm.sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    paths = sorted(glob(os.path.join(BASE, "dataset", "*.png")))
    labels = json.load(open(os.path.join(BASE, "cluster_labels.json"), encoding="utf-8"))
    names = [os.path.basename(p) for p in paths]
    y_true = np.array([CLASSES.index(labels[n]) for n in names])

    print(f"读取 {len(paths)} 张图像，提取特征中...")
    X = np.stack([extract_features(p) for p in paths])
    print("特征维度:", X.shape)

    X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(64, X.shape[0]), random_state=0)
    X_pca = pca.fit_transform(X)
    print(f"PCA 保留方差比例: {pca.explained_variance_ratio_.sum():.4f}")

    km = KMeans(n_clusters=6, n_init=10, random_state=0)
    y_pred = km.fit_predict(X_pca)

    metrics = {
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "homogeneity": float(homogeneity_score(y_true, y_pred)),
        "completeness": float(completeness_score(y_true, y_pred)),
        "v_measure": float(v_measure_score(y_true, y_pred)),
        "purity": float(purity(y_true, y_pred)),
        "accuracy_after_matching": float(cluster_accuracy(y_true, y_pred)),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    with open(os.path.join(OUT, "task1_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 混淆矩阵（行=聚类，列=真实类别）
    cm = np.zeros((6, 6), dtype=np.int64)
    for p, t in zip(y_pred, y_true):
        cm[p, t] += 1
    print("混淆矩阵（行=聚类编号，列=真实类别 cable,tile,bottle,pill,leather,transistor）:")
    print(cm)
    np.savetxt(os.path.join(OUT, "task1_confusion.csv"), cm.astype(int), fmt="%d", delimiter=",")

    # 可视化：PCA 二维散点
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pca2 = PCA(n_components=2, random_state=0).fit_transform(X)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for i, name in enumerate(CLASSES):
        m = y_true == i
        axes[0].scatter(pca2[m, 0], pca2[m, 1], s=8, c=colors[i], label=name, alpha=0.65)
    axes[0].set_title("PCA projection (true labels)")
    axes[0].legend(markerscale=3, fontsize=7)
    for i in range(6):
        m = y_pred == i
        axes[1].scatter(pca2[m, 0], pca2[m, 1], s=8, c=colors[i], label=f"cluster {i}", alpha=0.65)
    axes[1].set_title("PCA projection (KMeans clusters)")
    axes[1].legend(markerscale=3, fontsize=7)
    fig.suptitle("Task 1: image clustering")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "task1_pca.png"), dpi=150)
    plt.close(fig)
    print("图已保存:", os.path.join(OUT, "task1_pca.png"))


if __name__ == "__main__":
    main()
