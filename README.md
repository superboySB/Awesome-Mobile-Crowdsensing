# DRL-CEWS · 好奇心预测器如何识别重复访问

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

本任务使用 16 × 16 局部地图。回放沿用原始点位、障碍和动作坐标，公开数据没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

[![两架无人机探索 100 个采集点，预测误差和新颖性奖励随访问次数变化](showcase/replay.gif)](showcase/replay.mp4)

在 128 张独立地图上，带重访折扣的 PPO 平均能效 **0.376520**，上一版为 0.376482，去掉好奇心奖励为 0.376410。三者都采完了可用数据。冻结目标嵌入后，预测信号在长训末期仍可测量，任务能效的差别很小。

[交互回放](showcase/replay.html) · [逐帧数据](showcase/trace.json) · [推理权重](experiments/cews/improved/best.npz) · [逐局明细](experiments/cews/comparison/episodes.csv) · [上游核对及首轮实验](docs/reproduce.md)

[DRL-CEWS 公开源码](https://github.com/BIT-MCS/DRL-CEWS/tree/7013a51d3731016f704d12e61645d67b83893c8b)提供稀疏奖励环境与位置预测器，但未完整发布实验配置。这里采用两机、两站、100 点和 8 个移动方向。**每站初始库存 40 是显式适配假设。**

## 重建回放

在已安装 Git 与 Docker 的机器上运行。已有本分支时从构建镜像开始。只有构建镜像需要获取依赖，后续训练、评测与回放在断网容器内执行。

```bash
git clone --single-branch -b jax-drl-cews https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_showcase.py tests_jax/test_cews.py
```

打开 `runs/replay-check/replay.html` 即可离线播放、拖动和逐步检查。也可使用 `./replay-task runs/my-flight` 指定目录。金色圆圈显示两个站的实时库存，面板列出每机方向和任务模式。`surprise` 是该步位置预测误差，`novelty` 是重访衰减后的奖励值。两者由[选模同轮的 EMD](experiments/cews/improved/emd.npz)对实际动作事后计算，未加进评测的外部回报。`trace.json` 单独记录预测器的路径和 SHA-256。

[推理入口](mcs/task.py)使用留出集的第 5 张图，地图种子 **62004**，策略种子 **7305**。训练好的策略以确定性动作执行。第 0 帧为起点，后续 500 帧逐步记录位置、电量、累计指标与本步采集量。`updated` 以零起点位编号记录变化后的剩余比例。

[校验器](mcs/verify.py)核对参数、训练预算与选模分数，在 CPU 上重跑整局，检查数据守恒并逐字节比较 JSON、HTML 和 SVG。[测试](tests_jax/test_showcase.py)还将回放终局与配对表中的 `tuned` 行按地图种子对应，允许单图与批量计算的浮点舍入差。权重 SHA-256 为 `11dc90038ca91e301ac90ecd8ba448bb461fe2d90e548512a5b141729d51d3dd`。

## 好奇心预测器如何识别重复访问

旧预测器让起点和终点共享可训练嵌入。前向误差可以随嵌入缩小而趋近零，未必表示准确学习了迁移规律。第一轮 EMD 到第 2,500 轮只剩 0.000065 平均误差，平均奖励约 0.000020。[本轮学习器](mcs/cews/learn.py)冻结 441×8 个随机位置特征，用起点向量和方向的独热编码预测终点向量，单独优化前向网络。每轮的 500 步各自统计两机所在格子的访问次数。

训练时对每架机求预测向量误差平方和的一半，再对两机取均值，乘 0.3 后截到 0.2。再乘当步各机访问次数平方根倒数的平均值，以及位置变化的机器占比。这样原地不动没有奖励，重复移动也逐渐降权。额外按对角动作比例扣 0.08，保持 PPO、外部里程碑和规则模仿，外部评价口径不变。第 5,000 轮平均预测误差 0.14570，平均奖励 0.02511。误差保留并不能证明探索更好，仍需比较任务指标。

上游的 [record.json](https://github.com/BIT-MCS/DRL-CEWS/blob/7013a51d3731016f704d12e61645d67b83893c8b/environment_new/environment_new_uav2_charge2/record.json)保存一机和 256 点，和上游 README 的设置不同。训练中固定图取[点表](mcs/cews/poi.csv)前 100 个，机位按 (8,8) 复制，障碍内的数据点按种子 1 重抽。[单机 256 点对照和源文件核查](docs/reproduce.md)保留在首轮记录。

## 128 张新图的配对复测

能效按两机各自的采集量与累计耗能之比取平均，再乘按访问次数计算的 Jain 指数。存活率是终局仍有电的飞机比例。八方向没有悬停，完成采集后仍会移动。 下表对每种方法使用相同的点位和初始数据量。

| 控制器 | 能效 ↑ | 采集率 | 耗能 | 公平性 | 存活率 | 外部奖励 |
|---|---:|---:|---:|---:|---:|---:|
|均匀随机|0.153367|54.844%|108.66|0.60222|41.406%|-25.54|
|阈值规则|0.376411|100.000%|132.23|1.00000|100.000%|46.06|
|同配置初始网络|0.015424|10.216%|80.00|0.10932|0.000%|-32.93|
|PPO，无内在奖励|0.376410|100.000%|132.23|1.00000|100.000%|46.12|
|原始 EMD|0.376482|100.000%|132.20|1.00000|100.000%|46.23|
|**冻结嵌入与重访折扣**|0.376520|100.000%|132.19|1.00000|100.000%|46.23|

与第一轮 EMD相比，能效平均差为 +0.000037，在 75/128 张图上更高。按地图成对自举 10,000 次的 95% 百分位区间为 [-0.000108, 0.000183]。区间跨过零。规则模仿、冻结嵌入、访问衰减和移动惩罚同时起作用，当前证据无法分离各项贡献，也没有证实长训必然优于原版。

```bash
./mcs-docker -m mcs.paired --out runs/review
for f in episodes.csv summary.json; do cmp "experiments/cews/comparison/$f" "runs/review/$f"; done
```

[评估脚本](mcs/paired.py)固定种子 62000–62127，重新生成所有点的位置和数据量，保持边界、障碍和站点不变。[配对统计](experiments/cews/comparison/summary.json)包含各基线的差值、逐项区间及模型哈希。`wins` 数值表示新模型的该项数值更大，能耗等指标应反向解读。单一训练种子与固定障碍布局限制了结论的外推范围。

## 从头训练

主实验使用种子 1，每轮 8 个环境，每局 500 步，完成 5000 轮，共 **2000 万联合时隙**。每轮第一局使用仓内原图，其他局从种子 10000–10255 的地图池抽取。每 25 轮在 20000–20063 上按 `能效 + 采集率 + 0.25 × 存活率` 选模，选中第 **2000** 轮。查看[训练配置](experiments/cews/improved/config.json)、[验证曲线](experiments/cews/improved/validation.csv)和[设备与耗时](experiments/cews/improved/run.json)。

下面先重训主模型，再重训两组对照。仅复核本次主模型时，可跳过两行对照训练，并在 `mcs.paired` 命令中去掉 `--previous` 与 `--reference` 两个参数及其路径，使用仓内对照权重。

```bash
BACKEND=gpu ./mcs-docker build
export GPU=0
BACKEND=gpu ./mcs-docker -m mcs.cews train --run runs/frozen --variant emd --rounds 5000 --stabilized
BACKEND=gpu ./mcs-docker -m mcs.cews train --run runs/cews --variant emd
BACKEND=gpu ./mcs-docker -m mcs.cews train --run runs/cews --variant plain
./mcs-docker -m mcs.paired --run runs/frozen/emd --previous runs/cews/emd --reference runs/cews/plain --out runs/retrained
MODEL=runs/frozen/emd ./replay-task runs/new-flight
```

使用新的训练目录，按本机设备选择 GPU 编号。仅有 CPU 时去掉 `BACKEND=gpu`。本轮使用共享 RTX PRO 5000 72GB Blackwell 与 JAX 0.12.0.1 训练，在 CPU 镜像评测。不同硬件重新训练时，数值变化可能导致决策分叉。NPZ 保存推理参数，重新训练从种子开始。城市路网、通用通信及 MABPTT 等功能见 [jax 主线](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-drl-cews --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
