# e-Divert · 有限电源应补到多少

[完整录屏 MP4](showcase/replay.mp4) · [下载离线交互回放](showcase/replay.html) · [查看模型与逐帧数据](showcase/trace.json) · [原始图解](showcase/preview.svg)

本任务使用 16 × 16 局部地图。回放沿用原始点位、障碍和动作坐标，公开数据没有经纬度边界。 [各任务地图与 MovingPandas 迁移说明](docs/maps.md)

[![两机在采集与补能间切换，五座充电站的剩余能量随之变化](showcase/replay.gif)](showcase/replay.mp4)

在 128 张独立地图上，预估剩余任务量、按可采位置选路后，平均补入量从 **123.01 降到 104.75**，实际受电次数从 22.09 降到 15.97。采集率同时从 99.993% 降至 99.082%。正文给出六张未完成地图的诊断与第二批复测。

[交互回放](showcase/replay.html) · [逐帧数据](showcase/trace.json) · [推理权重](experiments/divert/improved/best.npz) · [逐局明细](experiments/divert/comparison/episodes.csv) · [上游核对及首轮实验](docs/reproduce.md)

依据 [e-Divert 的 data_collection4](https://github.com/BIT-MCS/e-Divert/blob/5259a57948178f0dfe6021c166f479fcb36abe18/experiments/crazy_env/data_collection4.py)搭建双机采集任务。每机和五个站点各有 50 单位初始电量，两机共享有限库存，进入补能区域时暂停采集。

## 重建回放

在已安装 Git 与 Docker 的机器上运行。已有本分支时从构建镜像开始。只有构建镜像需要获取依赖，后续训练、评测与回放在断网容器内执行。

```bash
git clone --single-branch -b jax-e-divert https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./replay-task
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_showcase.py tests_jax/test_divert.py tests_jax/test_ec3.py
```

打开 `runs/replay-check/replay.html` 即可离线播放、拖动和逐步检查。也可使用 `./replay-task runs/my-flight` 指定目录。金色圆盘上标出五站各自的库存，同时可以看到两机实际补入总量。`stock` 是五站余量，`charged` 为两机累计受电量。两者与初始库存的差在每步都应相等。

[推理入口](mcs/task.py)使用留出集的第 3 张图，地图种子 **64002**，策略种子 **7303**。训练好的策略以确定性动作执行。第 0 帧为起点，后续 500 帧逐步记录位置、电量、累计指标与本步采集量。`updated` 以零起点位编号记录变化后的剩余比例。

[校验器](mcs/verify.py)核对参数、训练预算与选模分数，在 CPU 上重跑整局，检查数据守恒并逐字节比较 JSON、HTML 和 SVG。[测试](tests_jax/test_showcase.py)还将回放终局与配对表中的 `tuned` 行按地图种子对应，允许单图与批量计算的浮点舍入差。权重 SHA-256 为 `ef1ab3b02e738f79f7f94e010c434f81b3f7e997db92a5293e58b66bc23903a1`。

## 有限电源应补到多少

旧调度以 14 为低电阈值，达到充电半径后固定充至 40。后半程剩余工作少时，可能专门绕行去充一整块电池。新版[调度器](mcs/divert/policy.py)分别估算两机所属半区的剩余采集量 M 和未完成点位数 N，设目标电量 `min(42, 5 + M + 0.14 N)`。候选站代价为栅格路程、四分之一欧氏距离及 0.15 倍补能缺口之和。用 `5 + 0.2 × 站点代价` 预留返程电量。这个估算不保证最优，飞行中还可能遇到另一架机取走库存。

在 62000–62127 上，第一项按需补能试验将平均补入量从 119.71 减到 115.37，但采集率从 99.965% 降至 99.861%，且能效变化的自举区间跨过零。第二次训练修正站旁点估距与低电量时频繁返站的问题。对每个站内任务，先找到可采又不会自动充电的服务位置。按到服务位置的直线距离加 0.2 倍栅格步数选目标。小于四格时对整段及全速第一步做障碍检测，允许直达。预计剩余电量足够完成本区采集并留出 2 单位裕度时，取消额外返站。两次各运行 1,600 轮。

策略把最近三帧局部图像和 20 维状态特征送入 CNN-LSTM，再由两个独立 MADDPG actor 调节推进和横向位移。训练信号每机每步扣除 0.25 倍路程及 0.025 倍实际补入量，回报报告沿用原环境。规则模仿权重为 2，持续使用集中式 critic。充电优先与同站按机号结算保留。固定地图内的站旁点以寻找服务位置处理，没有移动原始点位。

[原始点表](mcs/divert/poi.csv)、[模拟器](mcs/divert/world.py)及[逐项差异](docs/reproduce.md)记录了上游路径、能量账目和重复帧消融。

## 128 张新图的配对复测

上面提到的先导结果已经用于技术调整，因此本轮改用**另一组**预先固定的地图。保存[先导权重和曲线](experiments/divert/pilot/)、[初评统计](experiments/divert/pilot-comparison/summary.json)以及[逐局初评](experiments/divert/pilot-comparison/episodes.csv)，并在以下新测试集上同时复测先导方案。

能效为采集率乘采集质量的 Jain 指数，再乘 50 除以累计耗能。补入电量与累计耗能分开统计。补能数统计两机真正受电的时隙总数，连续多步也逐步计入。 下表对每种方法使用相同的点位和初始数据量。

| 控制器 | 能效 ↑ | 采集率 | 耗能 | 补入量 | 补能数 | 存活率 |
|---|---:|---:|---:|---:|---:|---:|
|均匀随机|0.092410|59.223%|149.28|122.73|84.80|96.484%|
|按需补能与选址规则|0.260675|100.000%|144.11|102.17|14.37|100.000%|
|同配置初始网络|0.251834|98.714%|145.44|116.13|101.66|100.000%|
|当前帧重复|0.257722|99.989%|145.73|122.29|22.80|100.000%|
|原三帧模型|0.258180|99.994%|145.49|123.01|22.09|100.000%|
|仅按需补能|0.258138|99.945%|145.38|114.56|19.67|100.000%|
|**按需补能 + 服务位置**|0.258781|99.081%|142.52|104.75|15.97|100.000%|

与原三帧模型相比，能效平均差为 +0.000601，在 107/128 张图上更高。按地图成对自举 10,000 次的 95% 百分位区间为 [-0.002153, 0.002680]。区间包含零，且单独使用调度规则的能效更高。受电量减少包含未完成部分任务的影响。下面用不修改权重的恢复机制单独检查这一点。

```bash
./mcs-docker -m mcs.paired --pilot-only --out runs/initial-review
for f in episodes.csv summary.json; do cmp "experiments/divert/pilot-comparison/$f" "runs/initial-review/$f"; done
./mcs-docker -m mcs.paired --out runs/review
for f in episodes.csv summary.json; do cmp "experiments/divert/comparison/$f" "runs/review/$f"; done
```

[评估脚本](mcs/paired.py)固定种子 64000–64127，重新生成所有点的位置和数据量，保持边界、障碍和站点不变。[配对统计](experiments/divert/comparison/summary.json)包含各基线的差值、逐项区间及模型哈希。`wins` 数值表示新模型的该项数值更大，能耗等指标应反向解读。单一训练种子与固定障碍布局限制了结论的外推范围。

## 飞行器在障碍旁停滞时怎么办

第二轮配对表有六张地图未采完，最差的 64118 只采到 56.11%。回看 64118 和 64015 的末段，两机中有一架在障碍附近停下，电量和剩余任务都大于零。 即使已检查全推力时的第一步，actor 只推进一部分时，较短动作的终点有时正好落入障碍。模拟器拒绝动作，下步再遇到相同局面。

为此增加独立的 `guarded` 执行模式。若当前仍有任务、未到服务范围且实际指令位移小于 0.0001，则重新检查全推力候选。要求整段通过与模拟器相同的六处障碍检查，保持补能中的合法停留。 该选项无需重训。上面的配对表和首页回放仍使用原始网络的 `tuned` 模式，便于核对。

六张诊断地图均恢复到 100% 采集。另取 66000–66127 的 128 张新图，原策略采集率为 99.749%，加上恢复动作后为 100%。平均能效从 0.260866 升至 0.261461，原始五站模型为 0.258694。 [恢复记录](experiments/divert/recovery/summary.json)中的 `diagnostic` 单独记录原测试集未采完的地图，表中配对差的方向为 `tuned − guarded`。[逐局记录](experiments/divert/recovery/episodes.csv)只含第二批新图。

```bash
./mcs-docker -m mcs.paired --recovery --out runs/recovery-review
for f in episodes.csv summary.json; do cmp "experiments/divert/recovery/$f" "runs/recovery-review/$f"; done
```

## 从头训练

主实验使用种子 23，每轮 16 个环境，每局 500 步，完成 1600 轮，共 **1280 万联合时隙**。每轮第一局使用仓内原图，其他局从种子 10000–10255 的地图池抽取。每 10 轮在 20000–20063 上按 `能效 + 0.15 × 采集率 + 0.01 × 存活率` 选模，选中第 **420** 轮。查看[训练配置](experiments/divert/improved/config.json)、[验证曲线](experiments/divert/improved/validation.csv)和[设备与耗时](experiments/divert/improved/run.json)。

下面先重训主模型，再重训先导方案和两组早期对照。仅复核本次主模型时，可跳过三行对照训练，并在 `mcs.paired` 命令中去掉 `--pilot`、`--previous` 与 `--reference` 三个参数及其路径，使用仓内对照权重。

```bash
BACKEND=gpu ./mcs-docker build
export GPU=0
BACKEND=gpu ./mcs-docker -m mcs.divert train --run runs/access --rounds 1600 --access
BACKEND=gpu ./mcs-docker -m mcs.divert train --run runs/demand --rounds 1600 --demand
BACKEND=gpu ./mcs-docker -m mcs.divert train --run runs/divert --variant full
BACKEND=gpu ./mcs-docker -m mcs.divert train --run runs/divert --variant repeat
./mcs-docker -m mcs.paired --run runs/access/full --pilot runs/demand/full --previous runs/divert/full --reference runs/divert/repeat --out runs/retrained
MODEL=runs/access/full ./replay-task runs/new-flight
```

使用新的训练目录，按本机设备选择 GPU 编号。仅有 CPU 时去掉 `BACKEND=gpu`。本轮使用共享 RTX PRO 5000 72GB Blackwell 与 JAX 0.12.0.1 训练，在 CPU 镜像评测。不同硬件重新训练时，数值变化可能导致决策分叉。NPZ 保存推理参数，重新训练从种子开始。城市路网、通用通信及 MABPTT 等功能见 [jax 主线](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax)。

## 从模型推理到视频

[录屏清单](showcase/recording.json)记录模型、轨迹、网页、MP4 和 GIF 的 SHA-256 以及每张画面在时间轴上的位置。MP4 由无网络的 Docker Chromium 逐步操作本任务的回放页面生成。长序列等间隔抽取至多 181 帧，保留首尾。完整逐步数据见 HTML。不同浏览器版本可能产生不同像素，复核以同环境下的轨迹和页面文件为准。

先按上文准备数据和 CPU 镜像。下列命令从已发布的模型重新推理，在 `runs/movie/` 生成 MP4 和循环 GIF。动图从录屏中等间隔抽取至多 80 帧，完整时序见交互回放。

```bash
./replay-task runs/replay-check
./mcs-docker -m mcs.recording jax-e-divert --regenerated runs/replay-check
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
# 只用仓库内的 MP4 重新生成 README 动图
scripts/record.sh preview showcase runs/preview
```
