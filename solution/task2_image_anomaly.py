# -*- coding: utf-8 -*-
"""任务2：图像异常检测（单类异常检测）

对 hazelnut / zipper 两个类别分别建模：只用训练集的正常样本，在测试集上判断正常/异常。

主方法（PatchCore 的简化版）：
1. 用 ImageNet 预训练的 ResNet18 作为特征提取器，把图像编码成局部小块的特征向量；
2. 在正常图像的小块特征上构建“正常特征库”（随机子采样 + 最近邻索引）；
3. 测试图像每个小块到正常特征库的最小距离作为异常分数，图像分数取所有小块的最大值；
4. 用训练集中的正常/异常样本选择阈值（最大化 F1），再应用到测试集输出预测与指标。

基线：ResNet18 全局特征 + One-Class SVM。
评估：ROC-AUC、精确率、召回率、F1。
"""

import json
import os
from glob import glob

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score, precision_score, precision_recall_curve, recall_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DATASET = os.path.join(PROJECT, "Dataset")
ROOT = os.path.join(DATASET, "Image_Anomaly_Detection")
OUT = os.path.join(HERE, "outputs")
CATEGORIES = ["hazelnut", "zipper"]


class ResNetPatchExtractor:
    def __init__(self):
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.eval()
        self.features = {}
        self.model.layer2.register_forward_hook(self._hook)
        self.model.layer3.register_forward_hook(self._hook)
        self.transform = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _hook(self, module, inputs, outputs):
        if module is self.model.layer2:
            self.features["layer2"] = outputs
        elif module is self.model.layer3:
            self.features["layer3"] = outputs

    def extract(self, path):
        img = Image.open(path).convert("RGB")
        x = self.transform(img).unsqueeze(0)
        with torch.no_grad():
            _ = self.model(x)
        l3 = self.features["layer3"]  # (1, 256, 14, 14)
        l2 = torch.nn.functional.adaptive_avg_pool2d(self.features["layer2"], (14, 14))  # (1,128,14,14)
        fused = torch.cat([l2, l3], dim=1)  # (1, 384, 14, 14)
        patch = fused.squeeze(0).reshape(384, -1).permute(1, 0).numpy()  # (196, 384)
        global_feat = fused.mean(dim=(2, 3)).squeeze(0).numpy()  # (384,)
        return patch, global_feat


def image_score(patch_feats, knn):
    dist, _ = knn.kneighbors(patch_feats, n_neighbors=1)
    return float(dist[:, 0].max())


def evaluate_one_category(category, extractor):
    good_dir = os.path.join(ROOT, category, "train", "good")
    bad_dir = os.path.join(ROOT, category, "train", "bad")
    test_dir = os.path.join(ROOT, category, "test")
    labels_json = json.load(open(os.path.join(ROOT, "image_anomaly_labels.json"), encoding="utf-8"))

    good_paths = sorted(glob(os.path.join(good_dir, "*.png")))
    bad_paths = sorted(glob(os.path.join(bad_dir, "*.png")))
    test_paths = sorted(glob(os.path.join(test_dir, "*.png")))
    y_test = np.array(
        [0 if labels_json[f"{category}/test/{os.path.basename(p)}"]["label"] == "good" else 1 for p in test_paths]
    )
    print(f"\n=== {category}: 正常训练 {len(good_paths)}, 异常训练 {len(bad_paths)}, 测试 {len(test_paths)} ===", flush=True)

    normal_patches = []
    global_train = []
    for p in good_paths:
        patches, gf = extractor.extract(p)
        normal_patches.append(patches)
        global_train.append(gf)
    normal_patches = np.concatenate(normal_patches, axis=0)
    global_train = np.stack(global_train)

    rng = np.random.default_rng(0)
    idx = rng.choice(normal_patches.shape[0], size=min(3000, normal_patches.shape[0]), replace=False)
    coreset = normal_patches[idx]
    knn = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="l2")
    knn.fit(coreset)

    scores_good = np.array([image_score(extractor.extract(p)[0], knn) for p in good_paths])
    scores_bad = np.array([image_score(extractor.extract(p)[0], knn) for p in bad_paths])
    scores_test = np.array([image_score(extractor.extract(p)[0], knn) for p in test_paths])

    patch_auc = float(roc_auc_score(y_test, scores_test))
    # 用训练集里的正常/异常样本选择阈值（最大化 F1），再应用到测试集
    y_train = np.concatenate([np.zeros(len(scores_good)), np.ones(len(scores_bad))])
    s_train = np.concatenate([scores_good, scores_bad])
    prec, rec, thresholds = precision_recall_curve(y_train, s_train)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best = int(np.argmax(f1s))
    val_thresh = float(thresholds[best])
    pred = (scores_test > val_thresh).astype(int)
    patch_metrics = {
        "auc": patch_auc,
        "threshold": val_thresh,
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }
    print("PatchCore-lite:", json.dumps(patch_metrics, ensure_ascii=False), flush=True)

    svm = OneClassSVM(nu=0.05, kernel="rbf", gamma="scale")
    svm.fit(global_train)
    global_test = np.stack([extractor.extract(p)[1] for p in test_paths])
    svm_scores = -svm.decision_function(global_test)
    svm_auc = float(roc_auc_score(y_test, svm_scores))
    svm_pred = (svm.predict(global_test) == -1).astype(int)
    svm_metrics = {
        "auc": svm_auc,
        "precision": float(precision_score(y_test, svm_pred, zero_division=0)),
        "recall": float(recall_score(y_test, svm_pred, zero_division=0)),
        "f1": float(f1_score(y_test, svm_pred, zero_division=0)),
    }
    print("Global-OCSVM:", json.dumps(svm_metrics, ensure_ascii=False), flush=True)

    fpr, tpr, _ = roc_curve(y_test, scores_test)
    return {
        "category": category,
        "patchcore": patch_metrics,
        "global_ocsvm": svm_metrics,
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": patch_auc},
        "scores": {
            "good_mean": float(scores_good.mean()),
            "bad_mean": float(scores_bad.mean()),
            "test_good_mean": float(scores_test[y_test == 0].mean()),
            "test_bad_mean": float(scores_test[y_test == 1].mean()),
        },
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    extractor = ResNetPatchExtractor()
    results = [evaluate_one_category(c, extractor) for c in CATEGORIES]
    with open(os.path.join(OUT, "task2_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for i, res in enumerate(results):
        ax[i].plot(res["roc"]["fpr"], res["roc"]["tpr"], color="#1f77b4", lw=2)
        ax[i].plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax[i].set_title(f"{res['category']}  (AUC={res['roc']['auc']:.4f})")
        ax[i].set_xlabel("False positive rate")
        ax[i].set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "task2_roc.png"), dpi=150)
    plt.close(fig)
    print("\n结果已保存:", os.path.join(OUT, "task2_metrics.json"))


if __name__ == "__main__":
    main()
