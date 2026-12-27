# -*- coding: utf-8 -*-
"""任务4：无监督疾病判断

训练集全部是正常样本，测试集包含正常(label=0)与患病(label=1)样本。
思路：只学习正常样本的规律，把与正常规律不一致的样本判为异常（患病）。

对比多种无监督方法：马氏距离、稳健协方差(EllipticEnvelope)、孤立森林、
One-Class SVM、k 近邻距离、LOF。主方法选 ROC-AUC 最高的孤立森林。
评估：ROC-AUC、以及 5% 假阳性率阈值下的精确率/召回率/F1。
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DATASET = os.path.join(PROJECT, "Dataset")
TRAIN = os.path.join(DATASET, "thyroid", "train-set.csv")
TEST = os.path.join(DATASET, "thyroid", "test-set.csv")
OUT = os.path.join(HERE, "outputs")


def mahalanobis_score(X, mu, inv_cov):
    d = X - mu
    return np.sqrt(np.einsum("ij,jk,ik->i", d, inv_cov, d))


def main():
    os.makedirs(OUT, exist_ok=True)
    train = pd.read_csv(TRAIN).to_numpy(dtype=np.float64)
    test = pd.read_csv(TEST)
    X_test = test.iloc[:, :6].to_numpy(dtype=np.float64)
    y_test = test["label"].to_numpy(dtype=np.int64)
    print(f"训练(全部正常) {train.shape}, 测试 {X_test.shape}, 患病样本 {int(y_test.sum())}")

    # ---- 各无监督方法的异常分数 ----
    scores = {}

    mu = train.mean(axis=0)
    inv_cov = np.linalg.pinv(np.cov(train, rowvar=False))
    scores["mahalanobis"] = mahalanobis_score(X_test, mu, inv_cov)

    ee = EllipticEnvelope(contamination=0.05, random_state=0).fit(train)
    scores["elliptic_envelope"] = -ee.decision_function(X_test)

    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=0).fit(train)
    scores["isolation_forest"] = -iso.decision_function(X_test)

    svm = OneClassSVM(nu=0.05, gamma="scale").fit(train)
    scores["one_class_svm"] = -svm.decision_function(X_test)

    nn = NearestNeighbors(n_neighbors=5).fit(train)
    dist, _ = nn.kneighbors(X_test)
    scores["knn_distance"] = dist.mean(axis=1)

    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.05).fit(train)
    scores["lof"] = -lof.decision_function(X_test)

    aucs = {name: float(roc_auc_score(y_test, s)) for name, s in scores.items()}
    print("各方法 ROC-AUC:")
    for name, a in sorted(aucs.items(), key=lambda kv: -kv[1]):
        print(f"  {name:>18}: {a:.4f}")

    # ---- 主方法：孤立森林 ----
    s = scores["isolation_forest"]
    train_scores = -iso.decision_function(train)
    thresh = np.percentile(train_scores, 95)  # 正常样本 5% 假阳性率
    pred = (s > thresh).astype(int)
    main_metrics = {
        "auc": aucs["isolation_forest"],
        "threshold": float(thresh),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }
    print("主方法(孤立森林)指标:", json.dumps(main_metrics, ensure_ascii=False))

    with open(os.path.join(OUT, "task4_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"auc_by_method": aucs, "isolation_forest": main_metrics}, f, ensure_ascii=False, indent=2)

    # ---- 可视化：异常分数分布 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].hist(s[y_test == 0], bins=40, alpha=0.6, label="normal", color="#1f77b4")
    ax[0].hist(s[y_test == 1], bins=40, alpha=0.6, label="disease", color="#d62728")
    ax[0].axvline(thresh, color="black", ls="--", lw=1, label="threshold")
    ax[0].set_xlabel("anomaly score")
    ax[0].set_ylabel("count")
    ax[0].set_title("Isolation Forest score distribution")
    ax[0].legend(fontsize=7)

    names = list(aucs.keys())
    vals = [aucs[n] for n in names]
    ax[1].barh(names, vals, color="#2ca02c")
    ax[1].set_xlim(0.9, 1.0)
    ax[1].set_xlabel("ROC-AUC")
    ax[1].set_title("AUC by method")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "task4_scores.png"), dpi=150)
    plt.close(fig)
    print("图已保存:", os.path.join(OUT, "task4_scores.png"))


if __name__ == "__main__":
    main()
