# DRL-EC³ · 避障时怎样少走弯路

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

本任务使用 16 × 16 局部地图。回放沿用原始点位、障碍和动作坐标，公开数据没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

[![两架无人机绕开障碍采集，面板显示采集率、覆盖和机间距离](showcase/replay.gif)](showcase/replay.mp4)

在 128 张独立地图上，双机的平均航程由 **160.58 降至 148.30**，采集率达到 **100%**，能效从 2.59832 升到 2.62073。换成同样采用直视路径的固定规则后，能效为 2.61835。

[交互回放](showcase/replay.html) · [逐帧数据](showcase/trace.json) · [推理权重](experiments/ec3/improved/best.npz) · [逐局明细](experiments/ec3/comparison/episodes.csv) · [上游核对及首轮实验](docs/reproduce.md)

采用 [DRL-EC3 的 env0](https://github.com/BIT-MCS/DRL-EC3/tree/3f6fc8afe7ddea615e0e8f3f9f0fdfd6a6cd6db6/experiments/env0) 和[原始 256 个数据点](mcs/ec3/poi.csv)。两架无人机从同一位置出发，各有 500 单位电量，采集半径 1.1。地面数据最多取五份，允许两机同一步取走不同份。

## 重建回放

在已安装 Git 与 Docker 的机器上运行。已有本分支时从构建镜像开始。只有构建镜像需要获取依赖，后续训练、评测与回放在断网容器内执行。

```bash
git clone --single-branch -b jax-drl-ec3 https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_showcase.py tests_jax/test_ec3.py
```

打开 `runs/replay-check/replay.html` 即可离线播放、拖动和逐步检查。也可使用 `./replay-task runs/my-flight` 指定目录。在地图上对照两机航迹与灰色障碍。机间距离不超过 8 个地图单位时记录 `connected=true`。每步的 `gap` 可直接由两个 `pos` 重算。这个量只描述距离，原环境没有链路预算、遮挡衰减或通信奖励。

[推理入口](mcs/task.py)使用留出集的第 1 张图，地图种子 **62000**，策略种子 **7301**。训练好的策略以确定性动作执行。第 0 帧为起点，后续 500 帧逐步记录位置、电量、累计指标与本步采集量。`updated` 以零起点位编号记录变化后的剩余比例。

[校验器](mcs/verify.py)核对参数、训练预算与选模分数，在 CPU 上重跑整局，检查数据守恒并逐字节比较 JSON、HTML 和 SVG。[测试](tests_jax/test_showcase.py)还将回放终局与配对表中的 `tuned` 行按地图种子对应，允许单图与批量计算的浮点舍入差。权重 SHA-256 为 `4be895e992a6f2dcd5d6bc889dafba5b22c60bb09161017c5cf18a91f7cd9752`。

## 避障时怎样少走弯路

此前按栅格最短步数选点，越过格边界就可能先朝格心绕行。本轮 [MADDPG 的局部坐标系](mcs/ec3/policy.py)优先服务半径内的剩余数据，其他候选按直线距离加 0.2 倍栅格步数排序。目标距离小于 4 时沿连线取 17 个样本，全部合法才走直线，否则继续依据栅格航点。采样检查在狭窄拐角仍可能遗漏碰撞，仿真器保留上游的终点检测。

每机独立控制推力与横向修正，训练期的集中式 critic 读取联合信息。两机共享当前剩余量地图，按东西分区，因而需要地图服务。为处理原奖励在高速采集时过于平坦的问题，训练时每机每步按移动距离另扣 0.3 倍成本，边界规则的行为克隆权重从 0.4 调至 1。保留原奖励用于报告。每轮更新 64 批，目标网络软更新，梯度与时间展开由 JAX 编译。

公开代码和 Edics 的 Python 实现相同。旧版 worker 数默认 0、回放索引不对应经历、末次采集可能多计，处理方式见[源码核对](docs/reproduce.md#任务语义与上游核对)。本组连通性仅记录，`--link-weight` 默认 0。

## 128 张新图的配对复测

能效按每局采集率乘采集质量的 Jain 指数，再乘 500 除以两机总耗能。连通率分母为 500 步。 下表对每种方法使用相同的点位和初始数据量。

| 控制器 | 能效 ↑ | 采集率 | 航程 | 耗能 | 连通率 | 碰撞 |
|---|---:|---:|---:|---:|---:|---:|
|均匀随机|0.962198|61.374%|739.53|152.64|52.041%|112.95|
|直视路线的边界规则|2.618352|100.000%|149.60|143.19|27.369%|0.00|
|同配置初始网络|2.549780|99.791%|184.56|146.42|27.573%|0.00|
|无模仿 MADDPG|2.582058|100.000%|169.72|145.21|22.909%|0.00|
|旧路径 + 模仿|2.598322|99.997%|160.58|144.29|25.042%|0.00|
|**直视路径 + 模仿**|2.620729|100.000%|148.30|143.06|27.400%|0.00|

与上一版旧路径 + 模仿相比，能效平均差为 +0.022407，在 109/128 张图上更高。按地图成对自举 10,000 次的 95% 百分位区间为 [0.018498, 0.026324]。相对直视边界规则的平均差为 +0.00238，区间 [−0.00092, 0.00566] 跨过零。直视规划本身贡献较大，尚不能确定学习控制优于这条规则。原路径到新路径的连通率差区间同样包含零。

```bash
./mcs-docker -m mcs.paired --out runs/review
for f in episodes.csv summary.json; do cmp "experiments/ec3/comparison/$f" "runs/review/$f"; done
```

[评估脚本](mcs/paired.py)固定种子 62000–62127，重新生成所有点的位置和数据量，保持边界、障碍不变。[配对统计](experiments/ec3/comparison/summary.json)包含各基线的差值、逐项区间及模型哈希。`wins` 数值表示新模型的该项数值更大，能耗等指标应反向解读。单一训练种子与固定障碍布局限制了结论的外推范围。

## 从头训练

主实验使用种子 23，每轮 16 个环境，每局 500 步，完成 1600 轮，共 **1280 万联合时隙**。每轮第一局使用仓内原图，其他局从种子 10000–10255 的地图池抽取。每 20 轮在 20000–20063 上按 `能效 + 0.65 × 采集率 − 0.0005 × 碰撞次数` 选模，选中第 **1440** 轮。查看[训练配置](experiments/ec3/improved/config.json)、[验证曲线](experiments/ec3/improved/validation.csv)和[设备与耗时](experiments/ec3/improved/run.json)。

下面先重训主模型，再重训两组对照。仅复核本次主模型时，可跳过两行对照训练，并在 `mcs.paired` 命令中去掉 `--previous` 与 `--reference` 两个参数及其路径，使用仓内对照权重。

```bash
BACKEND=gpu ./mcs-docker build
export GPU=0
BACKEND=gpu ./mcs-docker -m mcs.ec3 train --run runs/sight --rounds 1600 --visibility 1 --imitation 1. --batches 64 --every 20
BACKEND=gpu ./mcs-docker -m mcs.ec3 train --run runs/ec3-bc
BACKEND=gpu ./mcs-docker -m mcs.ec3 train --run runs/ec3-plain --imitation 0
./mcs-docker -m mcs.paired --run runs/sight --previous runs/ec3-bc --reference runs/ec3-plain --out runs/retrained
MODEL=runs/sight ./replay-task runs/new-flight
```

使用新的训练目录，按本机设备选择 GPU 编号。仅有 CPU 时去掉 `BACKEND=gpu`。本轮使用共享 RTX PRO 5000 72GB Blackwell 与 JAX 0.12.0.1 训练，在 CPU 镜像评测。不同硬件重新训练时，数值变化可能导致决策分叉。NPZ 保存推理参数，重新训练从种子开始。城市路网、通用通信及 MABPTT 等功能见 [jax 主线](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-ec3 --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
