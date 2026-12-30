# Edics · 在两种尺度下调度采集

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

本任务使用 16 × 16 局部地图。回放沿用原始点位、障碍和动作坐标，公开数据没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

[![两机协作采集及各自两种尺度的局部观测](showcase/replay.gif)](showcase/replay.mp4)

在 128 张独立地图上，双尺度 CNN 与局部航点引导把平均航程从 **169.82 缩短到 151.92**，平均能效从 2.58909 提高到 2.61108。有一局因障碍旁停滞而只完成 53.64%。下面保留这次失败和恢复实验。

[交互回放](showcase/replay.html) · [逐帧数据](showcase/trace.json) · [推理权重](experiments/edics/improved/best.npz) · [逐局明细](experiments/edics/comparison/episodes.csv) · [上游核对及首轮实验](docs/reproduce.md)

[Edics 的公开实现](https://github.com/BIT-MCS/Edics/tree/8a9f8ec945c6fee857e513a8f933d2bd1564fc82)与 DRL-EC3 的 Python 文件逐字相同。本分支单独验证卷积输入、多步目标和优先回放。双机电量各 500，采集半径 1.1，在带障碍的 16×16 场景中遍历[原始 256 点](mcs/ec3/poi.csv)。

## 重建回放

在已安装 Git 与 Docker 的机器上运行。已有本分支时从构建镜像开始。只有构建镜像需要获取依赖，后续训练、评测与回放在断网容器内执行。

```bash
git clone --single-branch -b jax-edics https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_showcase.py tests_jax/test_ec3.py tests_jax/test_edics.py
```

打开 `runs/replay-check/replay.html` 即可离线播放、拖动和逐步检查。也可使用 `./replay-task runs/my-flight` 指定目录。看方框与输入图块。每机实线框是半格分辨率的近景，虚线框是整格分辨率的远景。面板的四张热图由当前状态重新生成，显示两类 9×9 输入的剩余数据量通道。`fine` 和 `wide` 内每个数组有 81 个值，以 x 为第一维。

[推理入口](mcs/task.py)使用留出集的第 2 张图，地图种子 **64001**，策略种子 **7302**。训练好的策略以确定性动作执行。第 0 帧为起点，后续 500 帧逐步记录位置、电量、累计指标与本步采集量。`updated` 以零起点位编号记录变化后的剩余比例。

[校验器](mcs/verify.py)核对参数、训练预算与选模分数，在 CPU 上重跑整局，检查数据守恒并逐字节比较 JSON、HTML 和 SVG。[测试](tests_jax/test_showcase.py)还将回放终局与配对表中的 `tuned` 行按地图种子对应，允许单图与批量计算的浮点舍入差。权重 SHA-256 为 `51b07280c1738d0d9e60179234492b6b4f9a043325bbcb9d9797047d0e97f8e9`。

## 在两种尺度下调度采集

首轮五步回报组的能效落后于单步组，且半格卷积视野容易漏掉障碍另一侧的任务。新的[双尺度观测](mcs/ec3/vision.py)把 0.5 与 1.0 两种采样间隔下的剩余量、障碍与访问密度拼成六通道输入，同一卷积堆栈融合两种尺度。每机独立 actor 时仍使用按东西划分的共享余量地图和静态航点，分散执行依赖这张地图。

[训练器](mcs/ec3/learn.py)在完整轨迹内计算三步回报，折扣自举在终点截断，优先回放指数从 0.5 降至 0.25。每轮采集 16 局，保留最近两轮联合转移，优化 48 批、每批 128 条。集中式 critic、软更新与独立连续动作头沿用原方案，边界规则行为克隆权重从 0.4 增加到 1.2。旧实现中跨 worker 的错误步长与回放权重缺失已在[首轮](docs/reproduce.md)修复。

第一个双尺度实验共训练 1,000 轮、800 万时隙。在 62000–62127 上能效从旧版 2.58416 升到 2.59135，仍低于单步模型 2.59805。单纯扩大视野并未消除格心绕行。后续加入[局部航点引导](mcs/ec3/policy.py)。目标在宽视野中心两轴各四格以内时，按直线距离加 0.2 倍栅格步数、减 0.2 倍未采数据量选点。对直线取 21 个样本，并单独验证下一步全速落点。任一检查不通过就按原栅格路线推进。

保留单步策略为强对照，同时报告旧的单尺度、五步回报主模型。训练长度、观测和监督强度同时改变，不能把新旧差异完全归因于卷积尺度。

## 128 张新图的配对复测

上面提到的先导结果已经用于技术调整，因此本轮改用**另一组**预先固定的地图。保存[先导权重和曲线](experiments/edics/pilot/)、[初评统计](experiments/edics/pilot-comparison/summary.json)以及[逐局初评](experiments/edics/pilot-comparison/episodes.csv)，并在以下新测试集上同时复测先导方案。

每局能效为采集率乘采集质量的 Jain 指数，再乘 500 除以两机累计耗能。点位原始数据量不等，完全采集时 Jain 指数一般小于 1。 下表对每种方法使用相同的点位和初始数据量。

| 控制器 | 能效 ↑ | 采集率 | 公平性 | 航程 | 耗能 |
|---|---:|---:|---:|---:|---:|
|均匀随机|0.929651|59.881%|0.46441|738.05|150.49|
|局部引导边界规则|2.618594|99.914%|0.75040|152.24|143.25|
|同配置初始网络|2.554630|99.980%|0.75098|189.11|147.03|
|单尺度 + 单步|2.601462|99.976%|0.75095|162.63|144.38|
|单尺度 + 五步|2.589089|100.000%|0.75111|169.82|145.13|
|双尺度 + 三步|2.598414|99.969%|0.75089|164.25|144.53|
|**双尺度 + 局部引导**|2.611075|99.638%|0.74833|151.92|142.86|

与上一版单尺度五步模型相比，能效平均差为 +0.021986，在 117/128 张图上更高。按地图成对自举 10,000 次的 95% 百分位区间为 [0.000119, 0.034548]。相对旧单步组的能效差 +0.00961，区间 [−0.01212, 0.02225] 跨零。局部引导规则的平均能效为 2.61859，也高于当前神经网络。不能据此断言三步回报或学习策略优于这些对照。

```bash
./mcs-docker -m mcs.paired --pilot-only --out runs/initial-review
for f in episodes.csv summary.json; do cmp "experiments/edics/pilot-comparison/$f" "runs/initial-review/$f"; done
./mcs-docker -m mcs.paired --out runs/review
for f in episodes.csv summary.json; do cmp "experiments/edics/comparison/$f" "runs/review/$f"; done
```

[评估脚本](mcs/paired.py)固定种子 64000–64127，重新生成所有点的位置和数据量，保持边界、障碍不变。[配对统计](experiments/edics/comparison/summary.json)包含各基线的差值、逐项区间及模型哈希。`wins` 数值表示新模型的该项数值更大，能耗等指标应反向解读。单一训练种子与固定障碍布局限制了结论的外推范围。

## 飞行器在障碍旁停滞时怎么办

地图 64039 的西侧的无人机停在障碍附近，仍有充足电量却不能前进。采集率只有 53.64%。 全推力的第一步经过检查，但 actor 只推进一部分时，较短动作的终点有时正好落入障碍。模拟器拒绝动作，下步再遇到相同局面。

为此增加独立的 `guarded` 执行模式。若当前仍有任务、未到服务范围且实际指令位移小于 0.0001，则重新检查全推力候选。仅当全速落点满足环境合法性判定才沿候选航向推进。 该选项无需重训。上面的配对表和首页回放仍使用原始网络的 `tuned` 模式，便于核对。

64039 恢复到 100% 采集。另用种子 66000–66127 检查，新旧执行方式在新 128 张图上的平均采集率均为 99.9985%，平均能效均为 2.62148。此次修正只解决已观察到的停滞，新批次中没有测得额外收益。 [恢复记录](experiments/edics/recovery/summary.json)中的 `diagnostic` 单独记录原测试集未采完的地图，表中配对差的方向为 `tuned − guarded`。[逐局记录](experiments/edics/recovery/episodes.csv)只含第二批新图。

```bash
./mcs-docker -m mcs.paired --recovery --out runs/recovery-review
for f in episodes.csv summary.json; do cmp "experiments/edics/recovery/$f" "runs/recovery-review/$f"; done
```

## 从头训练

主实验使用种子 23，每轮 16 个环境，每局 500 步，完成 1400 轮，共 **1120 万联合时隙**。每轮第一局使用仓内原图，其他局从种子 10000–10255 的地图池抽取。每 20 轮在 20000–20063 上按 `能效 + 0.65 × 采集率 − 0.0005 × 碰撞次数` 选模，选中第 **420** 轮。查看[训练配置](experiments/edics/improved/config.json)、[验证曲线](experiments/edics/improved/validation.csv)和[设备与耗时](experiments/edics/improved/run.json)。

下面先重训主模型，再重训先导方案和两组早期对照。仅复核本次主模型时，可跳过三行对照训练，并在 `mcs.paired` 命令中去掉 `--pilot`、`--previous` 与 `--reference` 三个参数及其路径，使用仓内对照权重。

```bash
BACKEND=gpu ./mcs-docker build
export GPU=0
BACKEND=gpu ./mcs-docker -m mcs.ec3 train --run runs/local --rounds 1400 --cnn 2 --nstep 3 --alpha .25 --imitation 1.2 --history 2 --batches 48 --batch-size 128 --every 20 --local 1
BACKEND=gpu ./mcs-docker -m mcs.ec3 train --run runs/scales --rounds 1000 --cnn 2 --nstep 3 --alpha .25 --imitation 1.2 --history 2 --batches 48 --batch-size 128 --every 20
BACKEND=gpu ./mcs-docker -m mcs.edics train --run runs/edics --variant full
BACKEND=gpu ./mcs-docker -m mcs.edics train --run runs/edics --variant single
./mcs-docker -m mcs.paired --run runs/local --pilot runs/scales --previous runs/edics/full --reference runs/edics/single --out runs/retrained
MODEL=runs/local ./replay-task runs/new-flight
```

使用新的训练目录，按本机设备选择 GPU 编号。仅有 CPU 时去掉 `BACKEND=gpu`。本轮使用共享 RTX PRO 5000 72GB Blackwell 与 JAX 0.12.0.1 训练，在 CPU 镜像评测。不同硬件重新训练时，数值变化可能导致决策分叉。NPZ 保存推理参数，重新训练从种子开始。城市路网、通用通信及 MABPTT 等功能见 [jax 主线](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-edics --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
