# 复现 DRL-DisasterVC 的学习算法，使用 KAIST 替代场景

**复现边界**　这里提供 JAX 实现的 IMPALA、多头关系注意力、重复经验回放、截断目标网络和像素控制。实验使用 KAIST 静态采集点与自行构造的三维楼体、无线和能耗模型。所有数值都是这套替代场景的实测结果，不能用来核验论文中 DisasterSim 的绝对指标或现场救灾效果。

## 原始资料与缺口

对照 [Wang 等，KDD 2021](https://dl.acm.org/doi/10.1145/3447548.3467070)、[会议报告第 6、8、15–20、22 页](https://cs.njupt.edu.cn/_upload/article/files/10/bd/836ccd0d4d7a9f4f2be9a7f56f15/f60bfc12-2f7a-42ee-b1f2-6df5d4bf5673.pdf) 和 [公开仓库的 6291eea 版本](https://github.com/BIT-MCS/DRL-DisasterVC/tree/6291eea53e28b32995e098ba9d15446fcd6ee261)。报告描述了逐时隙收集、丢弃、能耗、公平性和障碍物以及单独的 DisasterSim。检查公开仓库的 [分支](https://github.com/BIT-MCS/DRL-DisasterVC/branches)、[历史提交](https://github.com/BIT-MCS/DRL-DisasterVC/commits/master)、[发布页](https://github.com/BIT-MCS/DRL-DisasterVC/releases)、[问题记录](https://github.com/BIT-MCS/DRL-DisasterVC/issues/1)及四个公开 fork 后，看到的唯一分支为 master，六个提交的文件树中都没有识别出原始灾区地图、任务文件或 DisasterSim 实现。四个 fork 的 master 均指向 6291eea。上游 `mcs/env` 注册的是 Gym 适配器。这个分支独立实现任务和数值计算，不需要上游运行时、游戏数据或权重。

## 原样复测

使用已有 Git 与 Docker，在仓库根目录执行。主机无需安装 Python 依赖。运行容器断网，只允许写入临时目录与 `runs/`。若只看结果，可直接打开 [验证曲线与配对比较](../experiments/disastervc/paired/results.svg)、[离线双策略回放](../experiments/disastervc/paired/replay.html)、[逐局结果](../experiments/disastervc/paired/episodes.csv) 和 [汇总](../experiments/disastervc/paired/summary.json)。

```bash
git switch jax-drl-disastervc
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_disastervc.py
base=experiments/disastervc
./mcs-docker -m disastervc report runs/verify "$base/full" "$base/no_mhra" \
  "$base/no_repeat" "$base/no_pc" "$base/no_target" "$base/impala"
```

`report` 加载各目录中的 `config.json` 与 `best.npz`，并按 `timing.json` 检查权重文件散列。目录名用作策略名，第一个模型用于回放与训练曲线。评测输出路径每次应不同。回放可拖动时间、旋转视角，垂直方向为了可读性做了放大。路网仅作参照，底图来自项目自带的 KAIST 路网，© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。

## 完整重训

训练 GPU 镜像使用已配置好的 NVIDIA 容器运行时。默认 GPU 0，可用 `GPU=1` 切换。去掉 `BACKEND=gpu` 可在 CPU 上训练。模型间仅改下述命令的参数。

```bash
BACKEND=gpu ./mcs-docker build
BACKEND=gpu ./mcs-docker -m disastervc train runs/full
BACKEND=gpu ./mcs-docker -m disastervc train runs/no_mhra --heads 0
BACKEND=gpu ./mcs-docker -m disastervc train runs/no_repeat --visits 1
BACKEND=gpu ./mcs-docker -m disastervc train runs/no_pc --pixel 0
BACKEND=gpu ./mcs-docker -m disastervc train runs/no_target --target 0
BACKEND=gpu ./mcs-docker -m disastervc train runs/impala --heads 0 --visits 1 --pixel 0 --target 0
./mcs-docker -m disastervc report runs/paired runs/full runs/no_mhra \
  runs/no_repeat runs/no_pc runs/no_target runs/impala
```

每组默认 600 个训练块，每块 12 局、每局 80 步，含终止后屏蔽的填充步，总共 576000 个时隙。每个块使用新采样，默认对每个时隙利用三次。第 0 块及之后每隔 20 块，用固定验证种子 80317 生成的 32 个场景按平均能效选模。训练种子为 1。参数更新、采样和验证使用分开的伪随机流。硬件差异可能导致浮点运算、轨迹与最佳轮次不同。随附训练记录包含设备、JAX 版本、编译与训练时间、验证集曲线。以下命令独立演示中途停止与续训，优化器与滞后策略保存在 `last.npz`。本分支仅发布最佳策略。CPU 小规模检查了分段与连续执行参数完全一致。

```bash
./mcs-docker -m disastervc train runs/short --blocks 3 --every 1 --batch 2 --validation 4 --until 1
./mcs-docker -m disastervc train runs/short --blocks 3 --every 1 --batch 2 --validation 4 --resume
```

## 公开算法与 JAX 的对应关系

|上游代码位置|本实现|
|---|---|
|`mcs/network/net3d/four_conv.py`、`RelationalMHDPA.py`|[network.py](../disastervc/network.py) 处理体素并计算关系注意力。上游实际使用 Conv2d，特征展平后按序列应用下三角掩码。这里使用两层真正的三维卷积，得到 18 个空间单元，每单元 32 维。保留线性 Q/K/V、四头、未缩放点积、下三角掩码、线性输出与残差。|
|`mcs/exp/repetitive_buffer.py`、`mcs/container/actorlearner/learner_container.py`|[learn.py](../disastervc/learn.py) 在每块中冻结目标参数，依次填充四个 20 步片段。每段首次进入时立即更新一次并保存行为与目标动作对数概率，之后依次循环再用两遍。整块结束后才同步目标参数。上游普通经验回放类留空，训练实际调用单独的重复缓冲区。|
|`mcs/learner/impala.py` 的 V-trace 和截断目标|每机计算当前策略与行为策略的概率比，截到 1 后取机群平均用于值修正，用每机权重修正各自策略优势。折扣 0.99，λ 为 0.995，终止后不自举。目标比率及其截断见下文。|
|`mcs/actor/impala.py` 与 `mcs/learner/impala.py` 的像素控制|上游固定使用 21 × 21 区域和 6 动作，且把每一步的最大 Q 都加入递归。这里用 3 × 3 × 2 体素块和 7 动作，按会议报告中的多步目标，仅在序列尾部用最大 Q 自举。每块相邻帧平均绝对变化作为伪奖励，价值与优势分解的 Q 头对每机回归，权重 0.1。|

`mcs/config/default.json` 的默认开关关闭了注意力与像素控制，重复次数为 1。完整方法采用报告第 22 页的四头、三次访问，并开启两个辅助模块。以 π、μ、τ 分别表示学习器、行为和冻结目标策略。混合比率为 `r = min(μ/τ, 2) × π/μ`，代码对后一个比率的对数加 ±20 的数值保护。最大化 `min(r × A, clip(r, 0.6, 1.4) × A)`，A 为 V-trace 修正后的优势。关闭 `target` 后采用直接的 V-trace 加权对数策略梯度。优化器为 Adam，初始学习率 0.0007，线性降到初值 15%，梯度范数截断 0.5，熵系数 0.01。

本实现用 JAX `vmap` 批量运行环境，`lax.scan` 展开时隙与重复回放，行为策略固定落后学习器一次更新。原始 Ray 异步队列、分布式调度及不确定滞后没有移植。策略与价值读入 12 × 12 × 4 的体素张量，三个通道分别是占用、地面剩余数据量与飞行器剩余能量。额外使用九维候选动作特征，包括按当前信道估计的单机采集量、周边待采量、邻机间距、候选高度、可通信时间和能耗等。所有对照均在同一场景和可观测信息下执行，`impala` 保留相同卷积与动作特征，只关闭四项扩展。

## 替代场景的具体假设

以下数值用于使任务可复测，由此实现设定。它们不代表上游缺失的模拟器配置。

- [scene.py](../disastervc/scene.py) 用 `mcs.data.load_scene("kaist", "static", 1)` 从自带 `datasets/KAIST/old_env_config.py` 的 187 个点位中按种子 734 排列，默认取前 96 个。水平范围约 2100 × 2175 米，12 × 12 个单元。高度 45、90、135、180 米。各格以 0.70、0.10、0.12、0.08 的概率阻塞最低 0、1、2、3 层，强制起点畅通。楼体是合成的，地面点位可能处于遮挡区域，甚至全程难以成功上传。
- 默认三机，各 185 kJ。每步 15 秒，可悬停或沿三轴正负方向移动一格。只允许合法相邻动作，失效动作会耗能且不能通信。停机阈值为一整步悬停能耗，停机后只能保持原地。未建模机间碰撞。可用 `--drones` 取 1–5，`--points` 取 1–187，并设置 `--snr-db`、`--battery`、`--terrain-seed`。不同任务配置应单独训练和评测。
- 运动耗能调用基座 `mcs.world.energy_cost` 的 18 m/s 旋翼估算，爬升另加每米 12 J，接收每 Mb 额外消耗 1 J。每点每局初始数据量均匀采样 130–260 Mb，独立阴影项固定于本局，标准差 2 dB。
- 每架飞机移动后剩余时间用于接收，候选距离上限 350 米。沿发射点到接收点的连线取五个样本估计遮挡。沿用基座 28 GHz 的 KAIST 视距和非视距损耗参数，发射功率 20 dBm，合计天线增益 5 dB，带宽 2.5 MHz，噪声系数 7 dB。每点选候选机中信噪比最高者，按机均分通信时间，容量按 Shannon 公式换算，4 dB 以下记作本次丢弃，仍保留待传数据。未引入多用户干扰、回传链路或逐包重传。重复失败时累计丢弃量可能超过原待传量。
- 效率为累计成功接收 Mb 乘各点已采量的 Jain 公平指数，再除以机群消耗 kJ。每步对每机计算成功量除以耗能再乘成功传输比例，机群平均后乘当前公平指数，另减 0.5 倍失效动作比例。训练将奖励除以 10 并限制到 ±1。报告使用原始任务指标。达到时限、全员无法悬停或全部数据采完即结束。

## 留出集与消融

每个布局用 128 个配对种子比较所有策略，种子起点为 345678。首组保留训练楼体并改变需求与信道阴影，第二组换成种子增加 1000 的新楼体，保持相同点位、需求与阴影。差值标准误按配对局计算。这里只训练一个种子、评测两个布局，无法估计重训不确定性或城市间迁移效果。

- `random` 在全部动作中随机选择，`legal` 仅选合法动作。`greedy` 按单机估计的即时采集量与能耗之比选动作，`frontier` 同时考虑附近剩余量和队友间距。
- `initial` 为完整架构的随机初始参数，`mode` 为完整策略取最大概率动作，其余学习策略均按分布采样。
- `no_mhra`、`no_pc`、`no_target` 每次分别移除注意力、空间辅助损失、目标比率。它们与 `full` 各有 7200 次梯度更新。`no_repeat` 和去掉所有这些扩展的 `impala` 只访问每段一次，共 2400 次更新。采集预算相同，计算预算不同。

## 实测结果

下表使用 NVIDIA RTX PRO 5000 72GB Blackwell 上完成训练的六组模型，在 CPU 容器做配对评测。训练与评测均用 JAX 0.12.0.1。效率为按公平性加权的 Mb/kJ，采集量为成功接收量占初始总量的比例。最佳块由原布局验证集选择，未用另一布局调参。

|策略|最佳块|原布局效率|原布局采集量|原布局公平指数|新布局效率|新布局采集量|
|---|---:|---:|---:|---:|---:|---:|
|random|—|1.619|18.46%|0.248|1.234|16.47%|
|legal|—|2.133|21.81%|0.280|1.702|19.53%|
|greedy|—|0.942|15.70%|0.156|0.899|14.69%|
|frontier|—|2.972|28.58%|0.288|1.843|22.75%|
|initial|—|2.261|22.40%|0.289|1.761|19.95%|
|mode|500|10.295|55.03%|0.550|0.496|9.69%|
|full|500|10.711|55.26%|0.570|3.334|28.76%|
|no_mhra|580|12.045|57.04%|0.622|1.932|20.53%|
|no_repeat|580|8.861|48.95%|0.533|4.126|31.85%|
|no_pc|580|11.051|56.00%|0.581|4.522|34.09%|
|no_target|560|11.851|56.92%|0.613|5.453|37.02%|
|impala|480|7.568|45.11%|0.493|4.211|32.29%|

原布局上完整模型相对 IMPALA 的配对效率差为 **+3.142 ± 0.123**，新布局上降至 **−0.877 ± 0.142**，± 后为配对标准误。两组原布局累计耗能约 551 kJ，收益主要来自更多成功采集及更高公平性。原布局中去除注意力的模型表现最好，新布局中去掉目标比率的模型表现最好。完整模型对新楼体的泛化明显偏弱，尤其在执行最高概率动作时容易停滞。该实验无法支持各模块都稳定提高效率的结论。
