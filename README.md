# 数据挖掘导论 2026 大作业 —— 必做任务实现

本目录包含 4 个必做任务的实现代码与实验结果。数据集位于本目录的
`Dataset/` 文件夹，代码放在 `solution/`。所有脚本都会根据自身位置自动定位
数据集与输出目录，因此把整个项目拷到其它计算机后，无需修改路径即可运行。

## 任务与文件对应

| 任务 | 脚本 | 说明 |
| --- | --- | --- |
| 任务1 图像无监督聚类 | `solution/task1_clustering.py` | KMeans + 手工图像特征，聚类 6 类 |
| 任务2 图像异常检测 | `solution/task2_image_anomaly.py` | 预训练 ResNet18 局部特征 + PatchCore 简化版 |
| 任务3 时间序列预测 | `solution/task3_timeseries.py` | 滑动窗口 + 岭回归预测 CO2 |
| 任务4 无监督疾病判断 | `solution/task4_thyroid.py` | 多种无监督异常检测方法，主用孤立森林 |

运行结果（指标 JSON 与图）输出到 `solution/outputs/`。

## 环境配置

建议 Python 3.12。安装依赖：

```bash
pip install -r requirements.txt
# PyTorch 建议使用 CPU 版：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` 已包含 scikit-learn、scipy、matplotlib、pandas、numpy、pillow 等。
任务2 首次运行会自动下载 ImageNet 预训练的 ResNet18 权重（约 45 MB），
缓存到 PyTorch 的默认缓存目录；如需指定缓存位置，可先设置环境变量 `TORCH_HOME`。

## 运行方式

在项目根目录下依次执行：

```bash
python solution/task1_clustering.py
python solution/task2_image_anomaly.py
python solution/task3_timeseries.py
python solution/task4_thyroid.py
```

每个脚本运行结束后，会在控制台打印主要指标，并把详细结果写入 `solution/outputs/`：

- `solution/outputs/task1_metrics.json`、`task1_confusion.csv`、`task1_pca.png`
- `solution/outputs/task2_metrics.json`、`task2_roc.png`
- `solution/outputs/task3_metrics.json`、`task3_pred.png`
- `solution/outputs/task4_metrics.json`、`task4_scores.png`

## 说明

- 所有随机种子均已固定（`random_state=0`），结果可复现。
- 任务2 用训练集中的正常样本建模；训练集中的 50 张异常样本只用于选择判定阈值，
  没有参与模型训练，保持了“单类/无监督”异常检测的设定。
- 任务3 按时间顺序划分训练/测试，不使用未来信息；岭回归的正则系数用训练集内部的
  时序验证集选择。
- 任务4 只学习训练集中正常样本的规律，在测试集上判断是否患病。
