# jPPO + ConvNTM · 联合补能和四槽空间记忆

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

本任务使用 16 × 16 局部地图。回放沿用原始点位、障碍和动作坐标，公开数据没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

[![双机采集和充电决策，以及四个 ConvNTM 记忆槽的注意力变化](showcase/replay.gif)](showcase/replay.mp4)

在 128 张新图上，联合 PPO 与卷积外部记忆保持 **100% 采集率**。结合动态返航阈值与直达检查后，平均能效从 1.29353 提升到 **1.31793**，接受补能的机时隙数从 22.94 降至 19.01。

[交互回放](showcase/replay.html) · [逐帧数据](showcase/trace.json) · [推理权重](experiments/jppo/improved/best.npz) · [逐局明细](experiments/jppo/comparison/episodes.csv) · [上游核对及首轮实验](docs/reproduce.md)

[jPPO-ConvNTM 公开训练入口](https://github.com/BIT-MCS/jPPO-ConvNTM/tree/4e0b932253c2cda20fb1753eda73e44476d6ca31/code/uav2_charge1/exper_ppo_convmap)采用两机一站，同时处理 256 个地面数据点。每步输出采集或充电的四种联合组合，以及两套连续推进与修正量。

## 重建回放

在已安装 Git 与 Docker 的机器上运行。已有本分支时从构建镜像开始。只有构建镜像需要获取依赖，后续训练、评测与回放在断网容器内执行。

```bash
git clone --single-branch -b jax-jppo-convntm https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_showcase.py tests_jax/test_jppo.py
```

打开 `runs/replay-check/replay.html` 即可离线播放、拖动和逐步检查。也可使用 `./replay-task runs/my-flight` 指定目录。金色圆圈代表共享补能站。右侧面板联动显示 `mode` 任务状态和 ConvNTM 对四个记忆槽的读取权重。`attention` 来自同一次推理的 softmax，决策帧权重之和为 1。第 0 帧还未决策。注意力显示了模型读取哪些槽位，不能据此断定哪一槽导致某次动作。

[推理入口](mcs/task.py)使用留出集的第 4 张图，地图种子 **64003**，策略种子 **7304**。训练好的策略以确定性动作执行。第 0 帧为起点，后续 500 帧逐步记录位置、电量、累计指标与本步采集量。`updated` 以零起点位编号记录变化后的剩余比例。

[校验器](mcs/verify.py)核对参数、训练预算与选模分数，在 CPU 上重跑整局，检查数据守恒并逐字节比较 JSON、HTML 和 SVG。[测试](tests_jax/test_showcase.py)还将回放终局与配对表中的 `tuned` 行按地图种子对应，允许单图与批量计算的浮点舍入差。权重 SHA-256 为 `9d7ef0cff50b03e1146193cf7491248779bad22a69dd1ef0647ee36d87bce416`。

## 联合补能和四槽空间记忆

上游补能奖励在位移接近零时可能非常大，反复进站会放大累计分数。此前将奖励裁剪，并在电量低于 20 时建议返航。新版根据静态障碍路径图，把返航阈值设为 `min(20, 5 + 0.3 × 到站路径格数)`。保留 5 单位电量，再给每格预留三倍标称飞行所需能量。这个信号供策略与模仿规则使用，最终的联合类别和连续动作仍由[同一网络](mcs/jppo/policy.py)输出。

[训练器](mcs/jppo/learn.py)按新增采集量加上 0.025 倍实际补入量，扣除 0.1 倍移动距离和低于 2 单位电量的飞机比例。评测保留原口径和原回报。ConvNTM 用 8×8 全局栅格做卷积，查询 4×4 空间上的四个记忆槽，再以门控方式写回。PPO 每段连续反传 5 步，保留序列起点记忆，规则模仿权重为 2。

仅使用动态阈值的试验训练了 5,000 轮、2,000 万时隙，62000–62127 上平均受电次数由 22.38 降至 19.15，但航程从 313.65 升至 332.14，能效由 1.29781 降至 1.28819。因此又训练了直达版本。优先采集半径内的数据，半径外以直线距离加 0.2 倍栅格步数排序。对五格内的数据点和充电站分别尝试直接接近。沿线 17 个采样点及第一步全推力落点都合法才允许直达。前者可能在格角处漏检，后者对第一步单独把关，详见回归测试。

[原始 256 点](mcs/jppo/poi.csv)中有一个点每份低于阈值，规划会跳过它，统计仍保留。沿用公开训练代码的单站场景。[数据处理与记忆重置消融](docs/reproduce.md)给出原实现差异。

## 128 张新图的配对复测

上面提到的先导结果已经用于技术调整，因此本轮改用**另一组**预先固定的地图。保存[先导权重和曲线](experiments/jppo/pilot/)、[初评统计](experiments/jppo/pilot-comparison/summary.json)以及[逐局初评](experiments/jppo/pilot-comparison/episodes.csv)，并在以下新测试集上同时复测先导方案。

原能效等于采集率乘访问公平指数，再乘总供能与累计耗能之比。总供能包含 80 初始能量和实际补入量。减少补能并不一定提高这个指标，故同时报告耗能和实际受电的机时隙数。 下表对每种方法使用相同的点位和初始数据量。

| 控制器 | 能效 ↑ | 采集率 | 耗能 | 补入量 | 受电次数 | 存活率 |
|---|---:|---:|---:|---:|---:|---:|
|均匀随机|0.124311|38.997%|94.45|21.00|5.51|14.453%|
|路径阈值与直达规则|1.316909|100.000%|158.73|158.73|19.01|100.000%|
|同配置初始网络|0.140828|27.429%|40.54|2.42|16.53|52.344%|
|每步清空记忆|1.295558|100.000%|160.89|160.88|22.66|100.000%|
|固定阈值 + 记忆|1.293525|100.000%|160.87|160.87|22.94|100.000%|
|仅路径阈值|1.289047|100.000%|161.93|161.93|19.25|100.000%|
|**路径阈值 + 直达**|1.317930|100.000%|158.84|158.81|19.01|100.000%|

与上一版固定阈值 + 记忆相比，能效平均差为 +0.024405，在 104/128 张图上更高。按地图成对自举 10,000 次的 95% 百分位区间为 [0.019524, 0.029362]。对比只调返航阈值的先导模型，平均能效提升 0.02888。相对同路线的纯规则方案只高出 0.00102，区间 [−0.00287, 0.00481] 跨零。路线改变本身贡献较大，不能由此断定卷积记忆带来了独立增益。

```bash
./mcs-docker -m mcs.paired --pilot-only --out runs/initial-review
for f in episodes.csv summary.json; do cmp "experiments/jppo/pilot-comparison/$f" "runs/initial-review/$f"; done
./mcs-docker -m mcs.paired --out runs/review
for f in episodes.csv summary.json; do cmp "experiments/jppo/comparison/$f" "runs/review/$f"; done
```

[评估脚本](mcs/paired.py)固定种子 64000–64127，重新生成所有点的位置和数据量，保持边界、障碍和站点不变。[配对统计](experiments/jppo/comparison/summary.json)包含各基线的差值、逐项区间及模型哈希。`wins` 数值表示新模型的该项数值更大，能耗等指标应反向解读。单一训练种子与固定障碍布局限制了结论的外推范围。

## 从头训练

主实验使用种子 1，每轮 8 个环境，每局 500 步，完成 4000 轮，共 **1600 万联合时隙**。每轮第一局使用仓内原图，其他局从种子 10000–10255 的地图池抽取。每 10 轮在 20000–20063 上按 `能效 + 采集率 + 0.25 × 存活率` 选模，选中第 **1500** 轮。查看[训练配置](experiments/jppo/improved/config.json)、[验证曲线](experiments/jppo/improved/validation.csv)和[设备与耗时](experiments/jppo/improved/run.json)。

下面先重训主模型，再重训先导方案和两组早期对照。仅复核本次主模型时，可跳过三行对照训练，并在 `mcs.paired` 命令中去掉 `--pilot`、`--previous` 与 `--reference` 三个参数及其路径，使用仓内对照权重。

```bash
BACKEND=gpu ./mcs-docker build
export GPU=0
BACKEND=gpu ./mcs-docker -m mcs.jppo train --run runs/direct --variant full --rounds 4000 --approach
BACKEND=gpu ./mcs-docker -m mcs.jppo train --run runs/reserve --variant full --rounds 5000 --reserve
BACKEND=gpu ./mcs-docker -m mcs.jppo train --run runs/jppo --variant full
BACKEND=gpu ./mcs-docker -m mcs.jppo train --run runs/jppo --variant reset
./mcs-docker -m mcs.paired --run runs/direct/full --pilot runs/reserve/full --previous runs/jppo/full --reference runs/jppo/reset --out runs/retrained
MODEL=runs/direct/full ./replay-task runs/new-flight
```

使用新的训练目录，按本机设备选择 GPU 编号。仅有 CPU 时去掉 `BACKEND=gpu`。本轮使用共享 RTX PRO 5000 72GB Blackwell 与 JAX 0.12.0.1 训练，在 CPU 镜像评测。不同硬件重新训练时，数值变化可能导致决策分叉。NPZ 保存推理参数，重新训练从种子开始。城市路网、通用通信及 MABPTT 等功能见 [jax 主线](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-jppo-convntm --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
