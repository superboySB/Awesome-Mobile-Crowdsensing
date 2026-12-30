# Edics · 分散执行、卷积观测与多步回报

> 这里保留首轮实验、原始任务与上游差异。当前长训权重、配对复测与逐步回放见[本分支首页](../README.md)。

[Edics 公开源码](https://github.com/BIT-MCS/Edics/tree/8a9f8ec945c6fee857e513a8f933d2bd1564fc82) 和 [DRL-EC3 公开源码](https://github.com/BIT-MCS/DRL-EC3/tree/3f6fc8afe7ddea615e0e8f3f9f0fdfd6a6cd6db6) 的本地源码快照经逐文件比较，仅 README 有差异。两者共用 `experiments/env0`、双机有限数据采集任务和 MADDPG 训练器。保留了 [BIT-MCS 的 MIT 许可](../mcs/ec3/LICENSE)及[原始 256 点](../mcs/ec3/poi.csv)。本实验按 [Edics 论文](https://ieeexplore.ieee.org/document/8664596) 的机制分别检查空间卷积、五步回报和优先回放。

**四组训练各完成 160 万个联合时隙。** 在同一批 64 张未见点位图上，单步回报的 CNN 策略平均能效最高，为 2.60631。五步加优先回放的完整组合为 2.58836。这一训练预算下，多步回报没有提高平均能效。

![Edics 轨迹与配对结果](../experiments/edics/eval/overview.svg)

## Docker 复测

在仓库根目录执行。训练和复测都不依赖上游仓库，不需要在宿主安装 Python 包。

```sh
git switch jax-edics
./mcs-docker build
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_ec3.py tests_jax/test_edics.py
./mcs-docker -m mcs.edics evaluate --run experiments/edics --out runs/edics-check
```

在浏览器打开 `runs/edics-check/replay.html`，两个面板都能切换策略，时间轴同步。仓内包含[回放](../experiments/edics/eval/replay.html)、[逐局记录](../experiments/edics/eval/episodes.csv)、[配对统计](../experiments/edics/eval/summary.json)和[各组权重与训练曲线](../experiments/edics/)。评估加载前检查各组配置及模型 SHA-256。发布结果用 CPU 复测两次，生成的文件逐字节一致。

## 从零训练

```sh
BACKEND=gpu ./mcs-docker build
for variant in full uniform single vector; do
  BACKEND=gpu GPU=0 ./mcs-docker -m mcs.edics train --run runs/edics --variant "$variant"
done
./mcs-docker -m mcs.edics evaluate --run runs/edics --out runs/edics-eval
```

去掉训练命令前的 `BACKEND=gpu GPU=0` 可使用 CPU 镜像。重复训练选用新的 `--run` 路径。用 `--rounds 2` 可快速检查两轮更新，评估要求四组轮数相同。输出包含 `config.json`、每十轮的验证日志、`best.npz` 推理权重和设备记录。正式实验使用共享 RTX 4070 Ti SUPER 和 JAX 0.12.0.1。首次编译会包含 CUDA 算子选择，硬件与舍入差异可能影响轨迹，建议把发布权重复测与重新训练分开。

## 对照设计

1. 每组均使用两台移动终端，初始位置 (8, 8)，感知半径 1.1，每步最多移动 1，16×16 地图含 16 个障碍。成功接触一次最多取原数据量的五分之一。每台初始能量 500，消耗等于实际采集量加 0.1 倍移动距离。报告能效为 `采集率 × Jain(各点已采集量) × 500 / 总消耗`。即使采完全部数据，按绝对量衡量的地理公平性也会因为各点数据量不同而小于 1。
2. [空间编码](../mcs/ec3/vision.py)以自身为中心取 9×9 个半格单元，分别编码剩余数据、障碍及边界、对数访问次数。两层 3×3 卷积均采用步幅 2 和 ReLU，输出 8 维特征，与 20 维路线、覆盖和能量特征拼接。两套 actor 各自有独立权重，无需对方动作和位置。分散执行仍依赖公开地图及共享剩余量，并按东西半区预分工。训练 critic 可见双方的几何特征与联合动作。
3. 四组使用同一连续双轴控制、障碍保护、权重为 0.4 的边界规则模仿损失和同样的 MADDPG 更新。完整组采用五步回报，折扣 0.95，优先级指数 0.5。`uniform` 仅把优先级指数设为 0，`single` 只改成一步，`vector` 只去掉卷积图像分支。回放按 16000 个联合转移对齐，重要性权重用于 critic。每组种子均为 23，200 轮，每轮并行 16 个完整 500 步场景，更新 48 批，每批 128 条。
4. 每轮包含一份原图，其余点位与数据量从训练池种子 10000–10255 重采样。验证使用 20000–20063，在相同评分下选出各组的最佳轮次。测试使用独立种子 40000–40063，每张图生成 256 个合法点，障碍物保持不变。原图随机策略取 64 局均值，确定性策略各运行一次。所有观测时间窗和评分逻辑在验证与测试中保持一致。
5. 公开训练脚本默认 worker 数为 0，却立即读取第一套环境。旧版多步索引和 worker 步长不一致，回放权重也未用于损失。新实现以完整单局计算多步回报，显式处理终止并使用精确五份数据计数。原版 80×80×3 全局图像 CNN 和随机高斯 actor 改为局部卷积、路线特征及确定性 actor，保留像素图导出。详见[共享环境核对与旧版差异](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-ec3/docs/reproduce.md#任务语义与上游核对)。本分支提供 JAX 实验，不兼容旧 TensorFlow 参数，也没有将这些结果当作原论文表格的精确复刻。

## 实测

| 策略 | 选中轮 | 原图能效 | 新图能效 | 新图采集率 | 新图 Jain | 新图消耗 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 均匀随机 | — | 0.9113 | 0.95539 | 60.982% | 0.47493 | 152.21 |
| 边界规则 | — | 2.5855 | 2.59152 | 99.769% | 0.75190 | 144.78 |
| 未训练 CNN | 0 | 2.5465 | 2.54607 | 100% | 0.75348 | 148.02 |
| 均匀回放 | 90 | 2.6142 | 2.59677 | 100% | 0.75348 | 145.13 |
| 单步回报 | 160 | **2.6177** | **2.60631** | 100% | 0.75348 | **144.60** |
| 去掉 CNN | 80 | 2.5643 | 2.59999 | 100% | 0.75348 | 144.96 |
| CNN + 五步 + PER | 100 | 2.5962 | 2.58836 | 100% | 0.75348 | 145.60 |

完整组相对未训练 CNN 的平均能效差为 +0.04229，按地图成对自举 10000 次的 95% 百分位区间为 [0.03698, 0.04754]。相对单步组的差为 −0.01796，区间为 [−0.02277, −0.01318]。相对边界规则的区间包含 0。四组训练后的采集率相同，主要差别来自航程。完整组平均航程为 170.66，单步组为 160.65。可据此优先测试单步设置。一次训练种子和固定障碍布局不足以判断这些机制在其他任务中是否必然有效。
