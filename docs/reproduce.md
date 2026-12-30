# DRL-CEWS · 好奇心驱动的移动感知调度

> 这里保留首轮实验、原始任务与上游差异。当前长训权重、配对复测与逐步回放见[本分支首页](../README.md)。

本分支依据 [BIT-MCS/DRL-CEWS](https://github.com/BIT-MCS/DRL-CEWS/tree/7013a51d3731016f704d12e61645d67b83893c8b) 公开实现复现默认稀疏环境、联合 PPO 和基于位置嵌入的预测误差奖励。重点比较同一策略有无好奇心奖励时的数据采集、公平性、能耗与存活情况。所有数值来自本分支训练。**上游缺少完整实验配置**，下文给出可核查的适配假设，不将结果归作论文原值。

![双机轨迹、训练过程与各组结果](../experiments/cews/eval/overview.svg)

## 用仓内模型复测

宿主只需已有 Git、Docker。在仓库根目录运行。镜像构建完成后，实验容器断网，新增产物均写入 runs。

```sh
git switch jax-drl-cews
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_cews.py
./mcs-docker -m mcs.cews evaluate --run experiments/cews --out runs/cews-check
```

浏览器打开 `runs/cews-check/replay.html`，并排切换控制器，检查两机轨迹、各点剩余数据和两站库存。S 表示采集，C 表示充电。仓内含[离线回放](../experiments/cews/eval/replay.html)、[逐局数据](../experiments/cews/eval/episodes.csv)和[统计汇总](../experiments/cews/eval/summary.json)。评估前会核对两组配置和网络文件 SHA-256。固定使用 CPU 生成发布表格，以便处理器间的浮点差异不影响重查。

## 数据缺口与场景选择

固定提交为 7013a51d3731016f704d12e61645d67b83893c8b。核查时上游只有 main，无 tag。遍历 18 个提交，只找到早期加入的 [common_setting/env_setting.py](https://github.com/BIT-MCS/DRL-CEWS/blob/d60b068a3e25f9ea378d73305d83525329ac5501/common_setting/env_setting.py)，其中仅有绘图 FLAGS。两个环境均依赖缺失的 environment_new/environment_new_uav2_charge2/env_setting.py 内的 Setting。README 指定的 run.py 也未出现在公开历史中。可用下列可选命令复核。日常训练不需要联网或下载旧权重。

```sh
git ls-remote --heads --tags https://github.com/BIT-MCS/DRL-CEWS.git
git clone --bare https://github.com/BIT-MCS/DRL-CEWS.git runs/cews-source.git
git --git-dir=runs/cews-source.git rev-list --all --count
git --git-dir=runs/cews-source.git log --all --oneline --name-status -- '*env_setting*' '*run.py' '*record.json'
```

- 上游 [README](https://github.com/BIT-MCS/DRL-CEWS/blob/7013a51d3731016f704d12e61645d67b83893c8b/README.md) 为两机、两站、100 点。[record.json](https://github.com/BIT-MCS/DRL-CEWS/blob/7013a51d3731016f704d12e61645d67b83893c8b/environment_new/environment_new_uav2_charge2/record.json) 是单机、两站、256 点，且缺少 POWER_INIT。[仓内数据](../mcs/cews/poi.csv) 保存其全部 256 个点经 float16 舍入后的坐标和数据量。训练按 README 的规模，取前 100 个点，复制初始机位 (8, 8)。每站初始库存假定为一架机的满电量 40，可用 `--stock` 覆盖。评估另以一机、256 点运行规则和随机基线，结果独立写入 summary.json 的 record256。
- 原图保留 record 的 16×16 地图、19 个障碍矩形、(4, 12) 与 (12, 10) 两个站、半径 1.1、每次充电上限 10、每点每次最多取初始量的五分之一。优先按机号处理竞争。原图落入障碍的点按种子 1、相同的顺序重采。一个点重采后每份数据量小于上游阈值 0.0001，无法采集。它留在总量与公平性分母中。原图最高数据覆盖率和访问公平性均为 0.99，采集量占比则能接近 1。
- 上游 [params.py](https://github.com/BIT-MCS/DRL-CEWS/blob/7013a51d3731016f704d12e61645d67b83893c8b/uav2_charge2/exper_dppo_curiosity/params.py) 默认启用 [稀疏环境](https://github.com/BIT-MCS/DRL-CEWS/blob/7013a51d3731016f704d12e61645d67b83893c8b/sparse_environment/sparse_environment_uav2_charge2/env.py) 和 EMD。源码也含其他可选模块。此次验证限于该默认组合及其消融，没有采用未发布的模型或额外环境参数。

## 从零训练与好奇心消融

需要已有 NVIDIA 容器支持。仅有 CPU 时去掉 BACKEND 与 GPU 参数即可。每组训练选用未使用的目录。快速冒烟测试可为两组同时追加 `--rounds 2`。

```sh
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m mcs.cews train --run runs/cews --variant emd
BACKEND=gpu GPU=0 ./mcs-docker -m mcs.cews train --run runs/cews --variant plain
./mcs-docker -m mcs.cews evaluate --run runs/cews --out runs/cews-eval
```

仓内 [emd](../experiments/cews/emd/) 与 [plain](../experiments/cews/plain/) 都保存完整配置、验证日志、设备信息、最佳策略 best.npz 及同轮预测器 emd.npz。NPZ 只存网络参数。重新训练从种子 1 开始。

![预测误差、好奇心奖励和验证过程](../experiments/cews/eval/training.svg)

1. 每轮并行 8 个环境，每局 500 步，2500 轮即 1000 万个联合时隙。每轮第一局为上述固定场景，其余从 10000–10255 的地图池抽取。新图保持障碍和站点不变，在无障碍格中重抽全部 100 个点和数据量。每 25 轮在 20000–20063 上按 `能效 + 采集率 + 0.25 × 存活率` 选模。配对测试用 30000–30063。
2. [策略网络](../mcs/cews/policy.py) 用 8×8 全局地图做卷积，六个通道表示障碍、剩余数据、访问、站点库存和两机位置与电量。联合头输出四种采集或充电组合和一个团队价值。每机独立的八分类分布输出导航动作，评分网络共享权重并用各机特征。训练用 Gumbel 最大值采样，测试取最高分。保留上游的模式 log probability 与两机平均导航 log probability 之和。
3. [EMD](https://github.com/BIT-MCS/DRL-CEWS/blob/7013a51d3731016f704d12e61645d67b83893c8b/uav2_charge2/exper_dppo_curiosity/model.py) 对 21×21 个位置做 8 维嵌入，拼接 8 维独热导航动作，通过 128×128 两层 ReLU 网络预测下个位置的嵌入。误差为逐机预测差平方和的一半再取机间平均，当前与下个位置的嵌入都参与训练。预测器损失权重为 `10 × 0.2`，与默认的零逆模型损失对应。外部奖励加上 `0.3 × 预测误差` 后裁剪至 [−5, 10]，计算优势前一次性固定。plain 训练相同的独立预测器，但将好奇心奖励系数置零。两组策略推理都无需预测器。
4. [训练](../mcs/cews/learn.py) 将共享梯度工作进程改为 JAX 同步批量环境。PPO 每轮 4 遍，每遍 4 个批次。策略与价值裁剪幅度均为 0.1，折扣 0.99，GAE 系数 0.95，标准化优势，价值损失系数 0.1，熵系数 0.01。策略和预测器分别用主线优化器，初始学习率 0.0003，余弦衰减，梯度范数上限 0.5。上游配置的梯度上限为 250。固定第 500 步清零 bootstrap，上游外层容器在计数超过 500 后才置 done。
5. 非随机方法均使用当前地图的合法动作掩码和最短路特征。两机按东西半区分工，规则控制器优先服务最近可采目标，低于 20 则转向有库存的站，进站补至 38 或用尽库存。未完成的点、距离与库存均只取当前状态。两组训练都加入权重 0.25 的规则交叉熵监督，可用 `--imitation 0` 关闭。公开网络使用较大的图像输入，本实现额外使用路径信息和行为克隆，因此不能把所有收益归功于好奇心。

## 动力学与奖励核对

每步在八个方向中选择一个，横纵分量为 0 或 ±0.8，没有悬停。原稀疏环境禁用对角限速，故对角移动距离约 1.131。仅检查落点，允许地图边界及障碍矩形的边，碰撞原地停留并保留尝试移动能耗。这里显式吸附完整步长到 0.8 网格，避免浮点舍入把节点送进错误的嵌入桶。单位距离耗电 0.1，数据耗电等于实际获得量，电量不足时按点编号顺序扣除，只记录实际获益的访问。补能时按两机次序分配剩余库存。

外部采集奖励按每 5% 进度给 1，达到 60% 后每个阈值给 5，每个时隙最多推进一个阈值。单机补能超过容量的 20% 且无碰撞时得 1。碰撞、低于 20 电量每项扣 0.1。采用上游 step 最终返回的奖励。内部 episodic_total_uav_reward 另累计了一种按电量和公平性加权的值，公开训练实际取返回值。发布表格的累计奖励排除好奇心奖励。能效按上游 `Jain(各点访问次数) × mean(各机已采量 / 各机总消耗)`。采集率按总数据量加权，覆盖率是各点已取比例的平均。能耗比按每架机消耗除以初始与补入电量之和，再取飞机间平均。

[十步固定轨迹](../tests_jax/cews_source.json) 由上述缺失设置的显式适配器配合上游 Env.step 导出，覆盖双机运动、障碍回退、返航与有限库存。可用以下命令从本地固定提交重新生成。令 `CEWS_SOURCE` 为解包目录绝对路径。日常测试无需该目录。

```sh
mkdir -p runs
docker run --rm --read-only --tmpfs /tmp:size=512m --network none \
  --user "$(id -u):$(id -g)" -v "$PWD:/work:ro" -v "$PWD/runs:/work/runs" \
  -v "$CEWS_SOURCE:/reference:ro" -w /work --entrypoint python mcs-jax:cpu -m mcs.cews.reference
diff -u tests_jax/cews_source.json runs/original.json
```

## 实验结果

两组均用 JAX 0.12.0.1 在 NVIDIA RTX PRO 5000 72GB Blackwell 的 Docker 容器内训练。emd 用时约 168 秒，选中第 2425 轮。plain 用时约 170 秒，选中第 2475 轮。耗时含训练中的编译与验证，硬件可能共享。固定图上确定性策略各测试一局，随机控制器按四种任务模式、各机八个导航方向独立等概率采样 64 局。其余列为同一批 64 张新图的配对均值。

| 方法 | 固定图能效 | 新图采集率 | 新图能效 | 新图公平性 | 新图消耗 | 终局存活率 | 外部奖励 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 0.14723 | 55.38% | 0.15735 | 0.602 | 108.81 | 42.97% | −24.09 |
| 阈值规则 | 0.36365 | 100% | 0.37806 | 1.000 | 132.68 | 100% | 45.35 |
| 未训练网络 | 0 | 13.17% | 0.02247 | 0.147 | 80.07 | 0% | −32.19 |
| PPO | 0.36374 | 100% | 0.37815 | 1.000 | 132.66 | 100% | 45.60 |
| PPO + EMD | 0.36301 | 100% | 0.37808 | 1.000 | 132.68 | 100% | 45.47 |

固定图的 PPO + EMD 采集率为 99.99976%，采走 99 个点全部可用数据。新图规则和两组训练策略均耗尽两站共 80 的库存，完成全部采集。float32 累加会令部分满采局的采集率略高于 1，保留逐局原值供审计。两组都用尽预算并接近同一组指标上限。

在验证日志的第 25 轮，EMD 平均预测误差为 3.158，单步内在奖励均值为 0.959。到第 2500 轮，误差约为 0.000065，内在奖励降至约 0.000020。第 25 轮采集率为 69.24%，无奖励组为 93.44%。预测误差下降本身无法说明好奇心提高了任务表现。

逐图配对并重采样 10000 次，PPO + EMD 相对随机的平均能效差为 +0.22073，95% 百分位区间为 [0.20876, 0.23198]，胜 64/64。相对无内在奖励组差 −0.000073，区间 [−0.000295, 0.000132]，胜 31/64。相对阈值规则差 +0.000012，区间 [−0.000189, 0.000197]。这批图未显示好奇心提升最终能效。区间只反映场景变化，不包含多次训练的差异。规则辅助监督与已有最短路信息可能降低进一步探索的价值。

保留单机 256 点配置后，固定图的阈值规则采集率为 73.97%，能效 0.57937，耗尽初始与两站全部电量。随机策略 64 局平均采集率为 26.55%，能效 0.16579。单机可用能量、站点竞争和数据量都发生改变，单独列出以便核查。
