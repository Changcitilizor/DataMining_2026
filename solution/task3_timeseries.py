# -*- coding: utf-8 -*-
"""任务3：时间序列预测

目标：用过去 2 小时（12 个时间点）的全部 21 个气象指标，预测下一时间点的 CO2 浓度(ppm)。

流程：
1. 按时间排序；对 21 个指标做标准化（统计量只在训练集上拟合）；
2. 滑动窗口切分：每个样本 = 连续 12 个时间点 × 21 个指标，标签 = 下一时间点 CO2；
3. 按时间先后划分训练集(前 80%)与测试集(后 20%)，不随机打乱；
4. 模型：持久化基线(直接沿用窗口内最后一个 CO2)、岭回归(预测 CO2 水平)、
   岭回归(预测 CO2 变化量，再加到最后一个 CO2 上)；
5. 岭回归的 alpha 用训练集内部的时序验证集选择；评估 RMSE / MAE / R2（还原到 ppm）。
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
DATASET = os.path.join(PROJECT, "Dataset")
DATA = os.path.join(DATASET, "weather.csv")
OUT = os.path.join(HERE, "outputs")
WINDOW = 12


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"], format="%Y/%m/%d %H:%M")
    df = df.sort_values("date").reset_index(drop=True)
    print("数据形状:", df.shape)

    feature_cols = [c for c in df.columns if c != "date"]
    co2_col = "CO2 (ppm)"
    data = df[feature_cols].to_numpy(dtype=np.float64)  # 最后 1 列是 CO2
    n = data.shape[0]

    split = int(n * 0.8)
    scaler = StandardScaler().fit(data[:split])
    data_s = scaler.transform(data)

    X, y = [], []
    for i in range(WINDOW, n):
        X.append(data_s[i - WINDOW : i].reshape(-1))
        y.append(data_s[i, -1])  # 下一时间点 CO2（标准化后）
    X = np.stack(X)
    y = np.stack(y)
    # 样本 i 预测时间点 i（0 索引），按预测时间点划分训练/测试
    pred_time = np.arange(WINDOW, n)
    train_mask = pred_time < split
    test_mask = ~train_mask
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    print(f"窗口样本: {X.shape[0]}, 训练 {X_train.shape[0]}, 测试 {X_test.shape[0]}")

    co2_mean = float(scaler.mean_[-1])
    co2_scale = float(scaler.scale_[-1])

    def to_ppm(v):
        return v * co2_scale + co2_mean

    def select_alpha(Xtr, ytr, alphas):
        """时序验证：训练集最后 20% 作为验证集，选 RMSE 最小的 alpha。"""
        cut = int(Xtr.shape[0] * 0.8)
        Xa, Xv = Xtr[:cut], Xtr[cut:]
        ya, yv = ytr[:cut], ytr[cut:]
        best_alpha, best_rmse = alphas[0], float("inf")
        for a in alphas:
            m = Ridge(alpha=a).fit(Xa, ya)
            rmse = float(np.sqrt(mean_squared_error(yv, m.predict(Xv))))
            if rmse < best_rmse:
                best_rmse, best_alpha = rmse, a
        return best_alpha

    # 基线：持久化（直接用窗口最后一个 CO2，标准化后即 X 的最后一列）
    y_base_pred = X_test[:, -1]

    alphas = [0.1, 1.0, 10.0, 100.0, 1000.0]
    a_level = select_alpha(X_train, y_train, alphas)
    ridge = Ridge(alpha=a_level).fit(X_train, y_train)
    y_ridge = ridge.predict(X_test)

    # 变化量建模：预测 CO2 的下一步变化量，再加到最近一个 CO2 上
    last_co2_train = X_train[:, -1]
    last_co2_test = X_test[:, -1]
    y_delta_train = y_train - last_co2_train
    a_delta = select_alpha(X_train, y_delta_train, alphas)
    ridge_delta = Ridge(alpha=a_delta).fit(X_train, y_delta_train)
    y_delta_pred = last_co2_test + ridge_delta.predict(X_test)

    results = {}
    for name, yp in [("persistence", y_base_pred), ("ridge_level", y_ridge), ("ridge_delta", y_delta_pred)]:
        rmse = float(np.sqrt(mean_squared_error(y_test, yp)))
        mae = float(mean_absolute_error(y_test, yp))
        r2 = float(r2_score(y_test, yp))
        results[name] = {"rmse_ppm": rmse, "mae_ppm": mae, "r2": r2}
        print(f"{name:>12}: RMSE={rmse:.4f} ppm, MAE={mae:.4f} ppm, R2={r2:.4f}")
    print(f"选出的 alpha: 水平模型={a_level}, 变化量模型={a_delta}")

    with open(os.path.join(OUT, "task3_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 画测试集前 300 个点的真实值 vs 各模型预测值
    n_plot = 300
    t = np.arange(n_plot)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].plot(t, to_ppm(y_test[:n_plot]), color="black", lw=1.2, label="true")
    ax[0].plot(t, to_ppm(y_ridge[:n_plot]), color="#1f77b4", lw=0.8, label="ridge")
    ax[0].plot(t, to_ppm(y_delta_pred[:n_plot]), color="#ff7f0e", lw=0.8, label="ridge(delta)")
    ax[0].set_title("Predicted vs true CO2 (test set)")
    ax[0].set_xlabel("time step")
    ax[0].set_ylabel("CO2 (ppm)")
    ax[0].legend(fontsize=7)
    ax[1].scatter(to_ppm(y_test), to_ppm(y_ridge), s=4, alpha=0.3, label="ridge")
    ax[1].scatter(to_ppm(y_test), to_ppm(y_delta_pred), s=4, alpha=0.3, label="ridge(delta)")
    lim = [to_ppm(y_test).min(), to_ppm(y_test).max()]
    ax[1].plot(lim, lim, "--", color="gray")
    ax[1].set_xlabel("true CO2 (ppm)")
    ax[1].set_ylabel("predicted CO2 (ppm)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "task3_pred.png"), dpi=150)
    plt.close(fig)
    print("图已保存:", os.path.join(OUT, "task3_pred.png"))


if __name__ == "__main__":
    main()
