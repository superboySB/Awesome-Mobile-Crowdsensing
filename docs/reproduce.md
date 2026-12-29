# AttConvLSTM · 感知区域未来五步的流入与流出

本实验复现 [BIT-MCS 的 AttConvLSTM](https://github.com/BIT-MCS/AttConvLSTM/tree/63c633fae40c8f7523d71fff26a2e565b22aecf7) 中的时空预测方法，为基座输出未来 75 秒的网格流量。原代码使用外部 HDF5 和预处理文件，仓库没有附原始训练集。本实验用仓库内的旧金山和 KAIST 轨迹，时间粒度、交通对象和数据量均与论文不同。

## 在 Docker 内评测

```bash
git switch jax-attconvlstm
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_flow
for city in sf kaist; do
  ./mcs-docker -m flow test --city "$city" --out "runs/$city"
  ./mcs-docker -m flow.view "runs/$city"
done
```

打开 `runs/sf/index.html`，切换窗口、预测步、流入流出和策略，比较真值、预测和误差。该文件可离线使用。仓库含 [SF](../experiments/flow/sf) 和 [KAIST](../experiments/flow/kaist) 的测试输出，也可直接执行 `./mcs-docker -m flow.view` 并指定已复制到可写 runs 的测试文件夹。

## 从零训练

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m flow train --out runs/models/attention
BACKEND=gpu GPU=0 ./mcs-docker -m flow train --no-attention --out runs/models/last-hidden
for city in sf kaist; do
  ./mcs-docker -m flow test --models runs/models --city "$city" --out "runs/retrain-$city"
  ./mcs-docker -m flow.view "runs/retrain-$city"
done
```

两组在 RTX 4070 Ti SUPER 容器中各训练 3,000 次，批量 16，种子 31，AdamW 初始学习率 0.002，余弦衰减。每 100 次按验证 RMSE 选权重，均选中第 1,800 次。[日志与模型](../experiments/flow/)包含设备、时长和 SHA-256。评测在 CPU 上运行。缩短调试可加 `--steps 3`。各命令要使用新的输出目录。

## 数据与算法

* 每 15 秒比较同一 ID 的两个位置。跨格时向原格的流出通道、目标格的流入通道各计一次。原地停留不计。每座城市 121 帧生成 120 个 32×32×2 流量场，先按时间切成 72、24、24 个时隙，再在段内构造 64、16、16 个滑窗。每窗前四帧为观测，后五帧为标签。相邻窗口有重叠，不能把它们当成独立日期。
* [模型](../flow/model.py)对照上游 `experiment/att_conv_lstm2/train_cnn5.py`。五层卷积降至 8×8×4，3×3 ConvLSTM 编码四个隐藏状态。解码从零图像开始，之后输入上一步预测。四个双线性矩阵分别计算 Luong 注意力，融合上下文与当前隐藏层，再用转置卷积恢复网格。`last-hidden` 固定取末帧。新实现采用 SiLU、非负输出与近期均值残差，取消批归一化和 dropout，损失为 MSE 加 0.03 倍平滑相对绝对误差。未读取未来真值作为解码输入。
* [评测与校准](../flow/__main__.py)使用 SF 训练的参数。额外校准在本城市验证段按预测步各拟合一次岭回归，输入含训练段均值、近期均值、最后一帧、反向流及网络原始预测。只用前六项加常数的 `linear` 用于检查网络是否提供增益。两者最后都截断到非负。KAIST 原始网络为直接迁移，校准结果使用了 KAIST 历史统计，属于本地适配。
* `test.npz` 中 `observed` 形状为 (16,4,32,32,2)，`truth` 与各预测同为 (16,5,32,32,2)，`alpha` 为 (16,5,4)。通道 0 流入、1 流出，行从北到南。用于在线调度时只应输入已有时隙，禁止将 `truth` 或未来窗口当作观测。本实验独立评价预测质量，没有将预测增益计入策略分数。

## 测试 RMSE

| 城市 | 末帧 | 近四帧均值 | 训练段均值 | 末隐藏层 | 注意力 | 校准注意力 | 线性 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SF | 0.61312 | 0.48100 | 0.43624 | 0.45438 | 0.45437 | 0.43097 | 0.43053 |
| KAIST | 0.13746 | 0.10514 | 0.09970 | 0.26354 | 0.26343 | 0.09191 | 0.09190 |

[SF 指标](../experiments/flow/sf/metrics.json)与[KAIST 指标](../experiments/flow/kaist/metrics.json)还包括 MAE、分步 RMSE 和非空格 RMSE。校准是在看到初版直接迁移偏差后追加的探索性对照。注意力的增益很小，两城都是线性方案略优。KAIST 只有约 1% 的网格通道非空，短时间序列不足以支持跨城市普适性结论。
