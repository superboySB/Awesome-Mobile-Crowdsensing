# DRL-MTVCS 的多任务车群感知复现实验

> 这里保留首轮实验、原始任务与上游差异。当前长训权重、配对复测与逐步回放见[本分支首页](../README.md)。

目标是共享一套控制器，在多张地图上提高采集量与地理公平性，并减少移动和采集的总能耗。基准来自 [Liu 等人的 INFOCOM 2020 论文](https://ieeexplore.ieee.org/document/9155393)和 [BIT-MCS/DRL-MTVCS 的固定版本 780e0b4](https://github.com/BIT-MCS/DRL-MTVCS/tree/780e0b41d3fff54c8fa5ea0335979b3f1ec1f225)。分支内保留了 20 份原始任务配置。上游没有提供证明这些坐标来自真实现场采样的材料，因此下文称为原始基准地图。

## 从已训练策略开始

在仓库根目录执行。宿主使用已配置好的 Git、Docker 和可选的 GPU 容器运行时。训练与评测容器在断网模式运行，输出仅写入 `runs/`。

```bash
git switch jax-drl-mtvcs
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_mtvcs.py
base=experiments/mtvcs
./mcs-docker -m mtvcs report runs/verify \
  "$base/transfer" "$base/single" "$base/all" "$base/raw" "$base/no_pc" "$base/no_popart"
```

打开 `runs/verify/replay.html` 查看指定留出任务的首局轨迹，或直接查看本分支的 [结果图](../experiments/mtvcs/paired/results.svg)、[回放](../experiments/mtvcs/paired/replay.html)、[逐任务表](../experiments/mtvcs/paired/by_task.csv)、[每局记录](../experiments/mtvcs/paired/episodes.csv) 和 [各组统计](../experiments/mtvcs/paired/summary.json)。报告程序用第一个模型生成回放、训练曲线和贪心取最大概率动作的 `mode` 诊断项。各目录名用作策略名，输出目录每次应不同。

## 数据来源与再次提取

[mtvcs/tasks.json](../mtvcs/tasks.json) 由 `mcs_envs/env_setting/env_setting_1.py` 至 `env_setting_20.py` 中的配置字典生成。提取器解析常量和分数，保留每份源文件的 SHA-256。仿真器加载前验证整个 JSON 的散列。运行实验时无需联网下载数据。以下可选命令在一个仅用于提取的联网容器中从固定提交重建并逐字节核对这份文件。

```bash
mkdir -p runs
docker run --rm --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp \
  -v "$PWD:/work:ro" -v "$PWD/runs:/work/runs" -w /work \
  mcs-jax:cpu python -m mtvcs.extract
cmp runs/tasks.json mtvcs/tasks.json
```

## 从头训练、选模与评测

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu ./mcs-docker -m mtvcs train runs/transfer
BACKEND=gpu ./mcs-docker -m mtvcs train runs/single --tasks single
BACKEND=gpu ./mcs-docker -m mtvcs train runs/all --tasks all
BACKEND=gpu ./mcs-docker -m mtvcs train runs/raw --shaping 0
BACKEND=gpu ./mcs-docker -m mtvcs train runs/no_pc --pixel 0
BACKEND=gpu ./mcs-docker -m mtvcs train runs/no_popart --popart 0
./mcs-docker -m mtvcs report runs/paired \
  runs/transfer runs/single runs/all runs/raw runs/no_pc runs/no_popart
```

GPU 默认编号 0，可在 `BACKEND=gpu` 前设置 `GPU=1`。去掉 `BACKEND=gpu` 可在 CPU 上运行。每组独立训练 6000 次更新，32 个环境，每段 20 步，共 384 万个向量批中的单环境时隙。已经全员耗尽的环境在 400 步内填充终止状态并屏蔽后续损失。每组训练日志的 `frames` 按固定批量计数，实际有效步数受提前终止影响。上游默认训练 7500 万帧，此处的计算预算、实现与上游不同，结果均属本分支实测。

中途停止再继续的例子如下。相同超参和随机种子可恢复优化器、当前与延迟策略、循环状态、场景和 PopArt 统计。每隔 200 次更新以及提前停止时写入 `last.npz`，只随分支发布评测所需的最佳模型 `best.npz`、`config.json`、`timing.json` 和 `validation.csv`。

```bash
BACKEND=gpu ./mcs-docker -m mtvcs train runs/continued --until 1000
BACKEND=gpu ./mcs-docker -m mtvcs train runs/continued --resume
```

## 仿真机制与上游差异

[mtvcs/world.py](../mtvcs/world.py) 将 20 个 Gym 类共用的转移逻辑合并为 JAX 纯函数。参数对照见 [上游任务 1](https://github.com/BIT-MCS/DRL-MTVCS/blob/780e0b41d3fff54c8fa5ea0335979b3f1ec1f225/mcs_envs/gym_base/data_collection_1.py)。

- 各地图 16 × 16，含 50–256 个带初始数据量的 PoI、不同矩形障碍、5 个站点和一个双机共同起点。任务 2–5 采集半径 1.1，其他为 1.0。航点和站点使用原文件的归一化坐标乘 16，不删除靠近障碍的点。填充到 256 点时会在统计中排除补位项。
- 每个飞行器有 25 个离散动作，两轴各在 −1、−0.5、0、0.5、1 中选择，零位移编号 12。按上游实际执行规则保留对角运动。边界、终点、路径的 1/4、1/3、1/2、2/3、3/4 处均参与碰撞检查。无效移动停在原位并耗费尝试的能量。策略屏蔽无效动作，随机对照分别提供带掩码和无掩码两种。
- 每机初始电量 30，移动消耗 0.1 乘距离，电量不足则缩短位移。接近任一充电站时优先充电，每步最多 6。其余情形按飞行器编号依次采集半径内各点的原始量的至多 20%，每单位数据消耗 1。两机均低于或等于 0.003 电量时终止，最长 400 步。
- 上游先扣点位数据，再依据电量截断实际可用量，这会在低电量时丢失数据，也可能高估末次不足 20% 的采集。本分支把实际需求限制在剩余量内，电量不足时等比例缩减各点扣除量，耗尽的飞行器停止贡献访问次数。算法训练和全部对照都用该修正。
- 原始奖励按机相加。每机的数据量除以本步耗能加 0.0001，再加充电量除以 6，乘以更新后的各点访问次数 Jain 指数。碰撞与移动后电量低于 6 各扣 0.1。总值乘 10，报告中的 `reward` 记录该值的全局累计。
- 评估同时报告采集量比例 C、各点已采集质量的 Jain 指数 F、累计耗电除以 30 的机群总和 E，和能效 C × F / E。充电不会减少累计能耗。Jain 指数为总和的平方除以点数与平方和的乘积，零量情形记 0。访问公平性与已采集质量公平性分开记录，前者用于奖励，后者用于评测。

## 训练方法

[编码器](../mtvcs/agent.py) 和 [学习器](../mtvcs/learn.py) 保留上游 `agent.py`、`experiment.py`、`vtrace.py`、`utils.py` 的核心机制，并按以下方式适配 GPU 并行。

1. 统一控制器读入全局栅格，分开表示障碍、站点、剩余量、访问和两机位置电量，避免上游图像覆盖时丢失信息。把 80 × 80 × 3 显示图压缩为 16 × 16 × 6 网格。残差卷积、上步动作和截断奖励输入 64 维 LSTM，分别输出两机的动作分布。额外编码每个候选动作在当前地图下的可采量、未访问点、剩余量密度、站距、机间距等 13 个量。执行时策略头不读取任务编号。
2. 上游多进程队列与异步 TF actor 在这里改成 `vmap` 并行环境、`lax.scan` 展开序列，行为参数固定滞后一次更新，仍用学习器重新展开每批序列。V-trace 分机估计重要性权重，ρ 和 c 上限均为 1，值目标取两机平均。折扣 0.95，电量耗尽与 400 步截止后不自举。`--lag 0` 可关闭滞后。
3. 任务各有独立的基线输出、均值和二阶矩，PopArt 只更新本批活跃任务的统计量，并重缩放最后一层以保持未标准化预测值不变。上游使用单个标量基线和 `RunningMeanStd`。关闭 PopArt 时仍保留各任务独立基线。
4. 像素控制将相邻帧绝对差按每个 4 × 4 小块平均，得到 16 个空间伪奖励。每机用价值与优势分解的动作 Q 头做多步回归，损失权重 0.1。用小型线性头替换上游的转置卷积。优化器改为 Adam，学习率从 0.0006 线性降到其 15%，全局梯度范数限制 4，熵系数 0.025。未移植上游实验性的 PBT 多进程管理器。
5. `raw` 用原始奖励除以 10 训练。其余组额外加入势函数在相邻步的差。势函数为 50 × C × F + 0.5 × 已采集总量 − 0.25 × 累计尝试移动距离。这一改动激励有效采集与节约移动，在折扣回报下可能改变最优策略。报告对所有组使用完全相同的原始任务指标。

## 配对比较设计

训练种子 1，每次新回合按给定集合均匀采样。每 200 次更新使用固定种子 80317 在任务 15 和 16 上各运行 8 局，按平均能效选择最高点。报告使用独立种子 345678，每个任务重复 16 次。所有随机策略使用配对随机数。地图本身固定，`mode`、`greedy` 和 `frontier` 为确定性策略，重复运行会产生相同结果。配对差标准误按任务均值计算，留出地图只有四张，无法衡量重新训练后的不确定性。

|组别|训练任务|说明|
|---|---|---|
|transfer|1–14|多任务主模型|
|single|1|相同预算的单任务训练|
|raw|1–14|去掉附加训练奖励|
|no_pc|1–14|关闭像素控制|
|no_popart|1–14|关闭自适应归一化|
|all|1–20|包含验证与测试地图，仅作全部任务训练参考|

报告中的 `random` 在全部动作均匀采样，`legal` 仅在合法动作中采样，`greedy` 选最大即时可采量并以短距离破平局，容易停在已经采空的位置。`frontier` 额外偏好新点与附近的剩余量密度，电量低于 20% 后向充电站移动。`initial` 与 `mode` 分别是主模型的初始参数和最佳模型取最高概率动作。默认评测从策略分布采样，`mode` 可能陷入局部循环。

## 实测结果与局限

6 组模型各完成 6000 次更新，在 RTX 4070 Ti SUPER 容器训练，CPU 容器复测。JAX 版本 0.12.0.1。不同 XLA 后端的浮点排序、卷积实现和采样可能造成轨迹分叉。上表任务与评测种子固定，可优先使用随附参数复查。能效先按局计算再平均。

|策略|最佳更新|任务 17–20 能效|采集比例|公平指数|耗能 E|全 20 图能效|
|---|---:|---:|---:|---:|---:|---:|
|random|—|0.04535|42.64%|0.341|3.467|0.06180|
|legal|—|0.04957|45.23%|0.360|3.489|0.06951|
|greedy|—|0.02591|10.04%|0.079|0.329|0.03989|
|frontier|—|0.10707|55.50%|0.414|2.317|0.17980|
|initial|—|0.05234|45.85%|0.370|3.452|0.07060|
|mode|1400|0.04395|16.46%|0.136|0.546|0.04467|
|transfer|1400|0.10054|53.33%|0.411|2.274|0.15226|
|single|1600|0.11520|66.83%|0.513|3.156|0.14464|
|raw|4800|0.08845|65.92%|0.498|4.039|0.14307|
|no_pc|1400|0.11489|57.29%|0.441|2.294|0.15578|
|no_popart|6000|0.09974|48.39%|0.371|1.931|0.19629|
|all|2400|0.11084|50.89%|0.392|1.870|0.17465|

主模型在留出地图的平均能效高于合法随机动作，配对差为 +0.05098 ± 0.00954。相对 `frontier` 的差为 −0.00652 ± 0.02114。在全 20 张地图上，多任务主模型的平均能效高于单任务训练，在留出的 4 张地图上则落后。控制器偶尔过早耗尽电量。关闭像素控制在这 4 张地图上表现更好，当前实验不能证明两项辅助机制带来稳定增益。去除附加训练奖励后采集量较高，但能耗也明显增加。

### 观察到跨地图退化后进行的补充实验

为减少电量不足和原地空转，增加 `--deploy` 评估选项，保持初次训练权重和评测环境不变。该分析在看过上述四张地图的表现后开发，沿用相同地图，改变随机种子，因此只能视作探索性结果。它单独保存在 [deploy](../experiments/mtvcs/deploy/summary.json)，不替换初评或重新选模。

```bash
./mcs-docker -m mtvcs report runs/deploy \
  experiments/mtvcs/transfer experiments/mtvcs/single --deploy --seed 92138
```

`assisted` 在低于 20% 电量时强烈偏好向最近站点移动，位于站内时优先充至 80%，常态时增加即时可采量、新点和剩余量密度的动作评分，降低无效悬停的概率。它依赖当前位置的欧氏距离，遇到障碍可能无法返航。`efficient` 进一步把网络 logits 缩放至一半，按尝试距离扣分，允许在有数据时原地采完，全队累计达到 90% 采集量后只执行原地动作直至原定终止。`rules`、`idle_rules` 分别采用相同规则并将网络输出置零。二者均从调整后的合法分布中采样。

|策略|任务 17–20 能效|采集比例|公平指数|耗能 E|
|---|---:|---:|---:|---:|
|transfer|0.10781|54.98%|0.427|2.279|
|rules|0.11477|79.04%|0.601|4.362|
|assisted|0.10104|68.03%|0.514|3.687|
|idle_rules|0.11630|66.59%|0.501|3.085|
|efficient|0.12855|68.63%|0.517|2.995|

返航优先本身提高了采集量，但也增加了累计移动能耗。加入距离与悬停约束后，`efficient` 对同规则无网络控制的四图配对差为 +0.01225 ± 0.00465，其中三图改善、一图轻微下降。可对照 [逐图数据](../experiments/mtvcs/deploy/by_task.csv) 与 [首局回放](../experiments/mtvcs/deploy/replay.html)。

上游代码与任务配置的 MIT 授权及署名见 [mtvcs/LICENSE.upstream](../mtvcs/LICENSE.upstream)。
