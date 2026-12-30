# DRL-MTVCS · 一对无人机在 20 张地图上采集

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

20 个场景使用局部坐标。最短路在合法动作图上计算，任务文件没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

[![第 17 张地图上的双机航迹、采集量和电量](showcase/replay.gif)](showcase/replay.mp4)

在 [BIT-MCS 的 20 份场景](mtvcs/tasks.json)上，两机从同一地点起飞，各自用 25 个动作控制移动，共享 5 座充电站。控制器在前 14 图训练，在第 15、16 图上选模，最终在其余四图取得 **0.28923 效率、99.41% 采集率**。此前同一多任务模型的复测效率为 0.12311。改进主要来自按可采位置规划路线，单独保留规则与初始化网络作对照。

[离线控制台](showcase/replay.html) · [400 次连续决策](showcase/trace.json) · [本次模型](experiments/mtvcs/cost/best.npz) · [逐图结果](experiments/mtvcs/comparison/by_task.csv) · [原始任务及六组消融](docs/reproduce.md)

## 用 Docker 重建这次飞行

在有 Git 和 Docker 的机器上执行。已有本分支时，从构建镜像开始。计算容器禁用网络，基准、解析器、训练代码和权重都在仓库中。仅构建镜像需要获取依赖。

```bash
git clone -b jax-drl-mtvcs --single-branch https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_showcase.py tests_jax/test_mtvcs.py
```

打开 `runs/replay-check/replay.html`。先拖到第 0 步看共同起点，再逐帧查看两机的 5×5 动作格、充电和数据消耗。页面离线可用，`./replay-task runs/my-flight` 可指定输出目录。默认图为留出任务 17 的 trial 0，种子 7306，直接对应[逐局表](experiments/mtvcs/comparison/episodes.csv)。第 0 帧表示初态，`updated` 按零起点位编号记录更新后的余量比例。每帧的 `command` 是两个动作编号，12 为原地停留。

[校验命令](mcs/verify.py)核对最佳权重的 SHA-256、训练预算、验证曲线选模结果和质量守恒，然后在 CPU 上重新执行 [IMPALA 推理](mcs/task.py)，逐字节比较本任务的 JSON、HTML 与 SVG。模型 SHA-256 是 `eb19e38085cbd6ac45ee5d16b36314bb40fe067e58d7deaf165f67c1ae17589a`。用不同 JAX 版本或 GPU 重训可能使采样路径分叉。

## 这次为什么改变路径规划和训练信号

此前的策略仅按当前可采量和到站距离作局部判断。充电优先于采集，直接飞到靠近充电站的数据点可能一直取不到数据。奖励里反复进站也能加分，导致额外移动。此次保留每个时隙的原始任务奖励用于报告，分两次处理问题。

1. [可采位置与最短路](mtvcs/routing.py)按半单位坐标构造 32×32 有向图。边通过模拟器相同的六处障碍检查，反向多源 Dijkstra 分别求到可采位置和充电位置的路程，精度为 1/8。每机负责一半地图，伙伴耗尽时可接管任务。电量低于 5 时返航，在站内充至至少 25 后可离开。完成本区可达任务后停留。规划用静态地图和当步数据余量，外侧仍由实际仿真器裁剪电量不足的运动。
2. [卷积与 LSTM 策略](mtvcs/agent.py)在每个动作的规划分数上叠加幅度受限的 `2 tanh(logit)`，这让规则和网络贡献可分别评估。迁移训练延续 [V-trace、分任务 PopArt、像素控制](mtvcs/learn.py)。首轮 `routed` 保留原训练奖励，验证效率从 **0.40431 降至 0.39450**，选中的竟是第 0 步。保留[完整曲线](experiments/mtvcs/routed/validation.csv)，表中这行与初始策略相同。
3. 后续 `cost` 用两倍本步采集量减去尝试移动距离，再加 0.01 倍原始奖励，另加权重 0.45 的交叉熵辅助损失，偏好能持续采集的停留和短程动作。同步下调学习率和熵权重。每 227 次更新及末次用任务 15–16 各 16 局验证，在训练过的参数中按平均能效选出第 **4994** 次更新。整个[验证过程](experiments/mtvcs/cost/validation.csv)包含第 0 步，单独报告初始化结果。

## 复查迁移结果

下表是留出任务 17–20 各 16 次的配对均值。效率为每局采集比例乘按采集质量计算的 Jain 公平指数，再除以累计耗能 E，E 按单机满电量 30 归一化。统计时先逐局计算。动作采样按任务和局号共享随机数。初次实验时已经查看过这四张图，因此本轮结果用于后续工程调优，只有四个不同的留出场景。

| 策略 | 能效 ↑ | 采集率 | 公平指数 | E ↓ | 全 20 图能效 |
|---|---:|---:|---:|---:|---:|
|均匀随机|0.04769|43.72%|0.3518|3.458|0.06179|
|合法随机|0.05594|48.37%|0.3870|3.546|0.07302|
|即时贪心|0.02591|10.04%|0.0786|0.329|0.03989|
|前沿规则|0.10707|55.50%|0.4139|2.317|0.17980|
|上一版 transfer|0.12311|58.68%|0.4555|2.328|0.15658|
|零网络路径规则|0.28759|99.41%|0.7563|2.912|0.32383|
|带规划的初始网络|0.28757|99.41%|0.7563|2.911|0.32389|
|首轮 routed，选中第 0 步|0.28757|99.41%|0.7563|2.911|0.32389|
|**cost，选中第 4,994 步**|0.28923|99.41%|0.7563|2.893|0.32616|

与单独的路径规则相比，训练模型的四图平均能效提升 **0.00163**，四张图分别提升 0.00156、0.00225、0.00181、0.00090。主要收益是较少的无效位移。第 19 图平均只完成 97.65%，并未采空所有点。与旧版 transfer 相比，采集更多且公平性提高，但累计耗能从 2.328 升至 2.893。小样本和单训练种子不足以断言在新地图或重训中也稳定占优。

```bash
base=experiments/mtvcs
./mcs-docker -m mtvcs report runs/review "$base/cost" "$base/routed" "$base/transfer" --pairs 16 --seed 7306
for f in episodes.csv by_task.csv summary.json; do cmp "$base/comparison/$f" "runs/review/$f"; done
```

[汇总统计](experiments/mtvcs/comparison/summary.json)给出分组均值与相对合法随机、前沿规则的差值。[训练与评估图](experiments/mtvcs/comparison/results.svg)左侧是留出任务，右侧是验证曲线。首轮的无像素控制、无 PopArt、无额外奖励等实验仍见[详细记录](docs/reproduce.md)。

## 从头训练

下面依次训练上一版、第一次路径试验、代价敏感模型并生成新回放。请使用新目录。两个路径试验都使用种子 1，48 个环境、20 步展开、18,000 次更新，计 **1,728 万个环境时隙**。提前耗尽时填充截止状态并屏蔽之后的损失。验证种子 80317 与报告种子分开。实测在共享的 RTX PRO 5000 72GB Blackwell 上完成，[训练计时](experiments/mtvcs/cost/timing.json)记录 JAX 版本及完整时隙数。

```bash
BACKEND=gpu ./mcs-docker build
export GPU=0
BACKEND=gpu ./mcs-docker -m mtvcs train runs/transfer
BACKEND=gpu ./mcs-docker -m mtvcs train runs/routed --routed 1 --updates 18000 --batch 48 --unroll 20 --entropy .015 --pixel .02 --every 300 --validation 16
BACKEND=gpu ./mcs-docker -m mtvcs train runs/cost --routed 2 --updates 18000 --batch 48 --unroll 20 --learning-rate .00025 --entropy .008 --pixel .02 --every 227 --validation 16
./mcs-docker -m mtvcs report runs/retrained runs/cost runs/routed runs/transfer --pairs 16 --seed 7306
MODEL=runs/cost ./replay-task runs/new-flight
```

GPU 编号按本机设备选择。仅用 CPU 时移除 `BACKEND=gpu`。如何再次从[上游固定提交](https://github.com/BIT-MCS/DRL-MTVCS/tree/780e0b41d3fff54c8fa5ea0335979b3f1ec1f225)提取数据、原实现低电量丢失数据的修复、断点训练与其余差异均见[首轮说明](docs/reproduce.md)。保留 [MIT 授权](mtvcs/LICENSE.upstream)。城市场景、路网与 MABPTT 等共用功能见 [jax 主线](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-mtvcs --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
