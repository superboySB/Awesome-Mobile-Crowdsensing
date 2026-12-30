# Mobile Crowdsensing · JAX

[地图与轨迹](docs/maps.md) · [18 项实验录屏](docs/gallery.md) · [各任务训练与评测](#6-相关复现) · [多机多车完整复现](docs/convoy.md) · [旧版审计](docs/legacy.md)

无人机和地面车需要在 30 分钟内持续更新 92 位移动用户的数据，同时处理随机出现的应急请求。地面车沿 KAIST 道路行驶，无人机需要车辆中继。谁去响应，谁留下采集，什么时候返航充电，都会影响全队的信息年龄、等待时间和用电。

在路网 0 的 512 局配对评测中，**4 机 4 车**通过协同派单和 MA-BPTT 长训，将应急响应率由 **96.60% 提到 99.00%**，含未响应请求的平均等待从 **7.99 步降到 4.34 步**。新策略按三个训练种子等权平均。[队形迁移、封路与电池对照](#5-实测与边界) · [逐局结果](release/report/convoy.md)

[![4 机 4 车在封路和低电量下的同场对照，左侧启用返航，右侧由模型自行决定](showcase/replay.gif)](showcase/replay.mp4)

这段[实录 MP4](showcase/replay.mp4)来自路网 2 的一次低电量测试。双方使用相同的长训权重、4 机 4 车、8 个子信道和 160 kJ 初始电量。左侧允许低电量控制器接管返航。右侧完全由模型决定是否充电。[离线交互回放](showcase/replay.html)可选六个对照，支持逐步查看充电、航迹、通信与响应。[动作与权重哈希](showcase/trace.json) · [GeoJSON](showcase/replay.geojson) · [场景与统计口径](docs/convoy.md)

这局开返航后响应 **21/21**，结束时无设备耗尽电量。关闭返航后响应 **12/21**，有 5 台设备耗尽。持续工作使全队耗电从 1,043.6 增至 1,499.6 kJ。单局用于检查行为，平均效果见 [512 局配对评测](#5-实测与边界)。

早期的[双机双车实验](#双机双车与算法对照)、[四机四车通信实验](#编队实验)和[封路实验](#完整链路与封路测试)保留了各自的权重和逐局报告。各节的场景和训练预算不同。

### 在街道、校园和楼层上看策略

动图从对应录屏中等间隔抽帧，点击可打开完整 MP4。下载任一 HTML 后在浏览器离线打开。主线地图可同步缩放、拖动和切换策略。打开“人流轨迹”看移动用户，关闭“底图”看车辆真正能走的道路。红色虚线标记 KAIST 封路，蓝色和紫色虚线分别表示成功采集与中继。

| 旧金山 · 4 机 4 车和 536 名移动用户 | NCSU · 双机双车分配中继 |
|---|---|
| [![旧金山市政路网，左栏为专训策略，右栏为直接迁移](showcase/sf/replay.gif)](showcase/sf/replay.mp4) | [![hi-MADRL 在真实道路上分配中继和采集任务](docs/previews/jax-hi-madrl.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-hi-madrl/showcase/replay.mp4) |
| [MP4](showcase/sf/replay.mp4) · [交互地图](showcase/sf/replay.html) · [轨迹和连线](showcase/sf/replay.geojson) · [路网训练与评测](#旧金山市政路网) | [MP4](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-hi-madrl/showcase/replay.mp4) · [交互地图](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-hi-madrl/showcase/replay.html) · [NCSU 与 Purdue 复现](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-hi-madrl) |
| **KAIST · 旋转视角查看四个高度层和模拟楼体** | **Site 2 · 双楼层巡检和电梯换层** |
| [![DisasterVC 的 KAIST 地面和合成楼体](docs/previews/jax-drl-disastervc.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-disastervc/showcase/replay.mp4) | [![PosVCS 的 F3 和 F4 同步楼层图](docs/previews/jax-madrl-posvcs.gif)](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-madrl-posvcs/showcase/replay.mp4) |
| [MP4](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-disastervc/showcase/replay.mp4) · [可旋转场景](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-disastervc/showcase/replay.html) | [MP4](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-madrl-posvcs/showcase/replay.mp4) · [双层平面图](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-madrl-posvcs/showcase/replay.html) |

| KAIST · 6 机 3 车，同队形算法对照 | KAIST · 8 机 8 车，跨队形迁移 |
|---|---|
| [![6 机 3 车的 MA-BPTT 与 MAPPO 飞行和采集轨迹](showcase/6d3c/replay.gif)](showcase/6d3c/replay.mp4) | [![8 机 8 车的专训与迁移轨迹](showcase/8d8c/replay.gif)](showcase/8d8c/replay.mp4) |
| [MP4](showcase/6d3c/replay.mp4) · [交互地图](showcase/6d3c/replay.html) | [MP4](showcase/8d8c/replay.mp4) · [交互地图](showcase/8d8c/replay.html) |

**MovingPandas 和 Folium 的工作现在分为三步。** [NumPy 轨迹表](mcs/tracks.py)按 ID 和时间戳整理数据并计算分段速度，[JAX 仿真](mcs/world.py)执行动作和采集，[离线地图](mcs/atlas.py)和[时间播放器](mcs/replay.py)显示策略并导出 GeoJSON。[各任务地图说明](docs/maps.md)列出坐标来源、真实道路约束、归一化参照、室内平面图和原生栅格场景。

## 1. 先在 CPU 复算一局

需要 Linux x86-64、Git 和 Docker。GPU 训练还要求已有的 NVIDIA 驱动及 Docker GPU 支持。基础场景和已训练策略随仓库提供。以下命令都从仓库根目录执行，无需宿主 Python、Conda、CUDA Toolkit、SSH 服务或实验平台账号。

```bash
git clone -b jax https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./mcs-docker -m mcs inspect --road
./mcs-docker -m mcs.verify
./replay-task
./mcs-docker -m mcs.recording jax --regenerated runs/replay-check
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax
./mcs-docker -m mcs eval --policies greedy MAPPO=release/kaist/mappo/31/best.npz \
  --count 16 --replay --out runs/quickstart
```

`./replay-task` 重建首页录屏对应的 `runs/replay-check/replay.html`。最后一条另外评测双机双车 16 局，回放固定取编号 0。CPU 实测这 16 局 MAPPO 平均 AoI 3.79 步、响应率 95.1%。打开 `runs/quickstart/replay.html`，拖动时间轴、切换策略、检查剩余电量和服务链路。浏览器无需联网。`replay.svg` 可用作静态图，`replay.geojson` 含 WGS84 轨迹和事件，`summary.json` 与 `episodes.csv` 分别记录均值和每局指标。查看网页请先下载 HTML，GitHub 文件页只展示源文。

`mcs-docker` 只读挂载项目，把 `runs/` 单独挂成可写目录，以调用者 UID/GID 运行，临时文件放入容器 tmpfs。构建需要网络，运行阶段禁用网络。镜像锁定 [Python 3.12 基础镜像](Dockerfile)、[JAX 0.12.0.1、NumPy 和 Optax](docker/requirements-cpu.lock) 及 [CUDA 12 运行库](docker/requirements-gpu.lock)。镜像内不复制源码，运行时挂载当前检出版本。Ray 是可选扩展，基础测试会单独跳过其模块，[RLlib 复现说明](docs/rllib.md) 包含专用镜像、官方检查和整局采样。

## 2. 从零训练、恢复、评测

```bash
export BACKEND=gpu GPU=0
./mcs-docker build
./mcs-docker -c 'import jax; print(jax.devices())'
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax

# 先跑到 100 次更新，再用完全相同的计划恢复到 3000 次
args=(--algo mappo --batch 128 --seed 31 --updates 3000 --validation 128 --every 100 --out runs/example)
./mcs-docker -m mcs train "${args[@]}" --until 100
./mcs-docker -m mcs train "${args[@]}" --resume
./mcs-docker -m mcs eval --count 256 --policies greedy random MAPPO=runs/example/best.npz \
  --replay --out runs/example/test
```

`--algo` 可选 `a2c`、`ippo`、`mappo`、`mabptt`。首次训练请用新目录。`last.npz` 记录当前网络、优化器、步数和历史最佳分数，配合固定种子与按步折叠的随机键恢复。`best.npz` 只存验证集最优 actor 和选择信息，可通过 `--init-actor` 用新的优化器微调。训练配置、验证曲线和计时分别写入 `config.json`、`validation.csv`、`timing.json`，TensorBoard 事件在 `tensorboard/`。发布目录保留最佳 actor 和训练记录，不含断点优化器。

### 复现全部实验

当前主线的 12 组长训和 34 组配对评测可用下面的命令重建。建议先用 `--case 4d4c-relay` 复核一组。[多机多车实验说明](docs/convoy.md)列出每项的场景和选模规则。

```bash
export BACKEND=gpu GPU=0
./mcs-docker -u -m mcs.convoy --case 4d4c-relay
./mcs-docker -u -m mcs.convoy
scripts/train_convoy.sh
./mcs-docker -u -m mcs.convoy --root runs --out runs/retrained
```

以下脚本复现之前的算法、通信、城市迁移和部署对照。

```bash
export BACKEND=gpu GPU=0
# 使用发布权重做全套评测，结果放在 runs/report/
scripts/eval_suite.sh all
./mcs-docker -m mcs.curves

# 或从零复训，再用自己训练的模型复算
scripts/train_suite.sh all
ROOT=runs/suite OUTPUT=runs/retrained scripts/eval_suite.sh all
./mcs-docker -m mcs.curves --root runs/suite --out runs/retrained/validation.svg
```

训练套件可分为 `ppo`、`bptt`、`roads`、`sf`、`radio`、`hybrid`、`fleet`、`field`、`a2c`。不同组可在独立卡上并行，`hybrid` 要等 `roads` 的 MAPPO 完成。每次只向容器暴露显式选择的一张卡，关闭 JAX 预占显存。评测分组见 [eval_suite.sh](scripts/eval_suite.sh)。只测 CPU 可设置 `BACKEND=cpu`。共享服务器先核查 Docker 数据目录和空闲 GPU，把整个项目放到数据盘再运行。禁止把凭据放进构建上下文。

## 3. 数据、动作和通信链路

| 输入 | KAIST | San Francisco |
|---|---:|---:|
| 轨迹 ID 数 / 帧数 | 92 / 121 | 536 / 121 |
| 地图宽 × 高，米 | 2100.21 × 2174.93 | 6951 × 7734 |
| 机 / 车感知半径，米 | 200 / 200 | 500 / 250 |
| 常规 AoI 阈值，步 | 10 | 30 |
| 静态目标 | 187 | 251，带权重和到达表 |
| 车辆可选路网 | GraphML，450 个细分节点 | [市政街道](docs/sf-roads.md)，9,037 个节点，18,776 条有向边 |
| 禁飞区 | 无 | 9 个矩形 |

[数据入口](mcs/data.py) 按 ID 和时间戳校验采样完整性，读取以米计的 `x_distance,y_distance`，东、北为正。图中经纬度由地图边界线性还原。KAIST 路网按旧原型建成双向图，路段按长度细分到每步最多 120 米。车辆沿细分节点间的直线移动。旧金山的 `--road` 使用市政路口和街段，保留单行方向。复算旧合成图可加 `--legacy-grid`。默认自由移动时，底图仅供定位。

1. 每步 15 秒，默认 120 步。初始位置在地图中心两侧各 12% 范围内抽样，`--jitter 0` 固定中心。无人机在前、车辆在后。动作 0–8 对应停、东、西、北、南、东北、东南、西北、西南。无人机速度上限 18 m/s，车 8 m/s。路网动作选择实际相邻节点，方位冲突时取最近空闲方向。`World.options` 返回候选位置、合法掩码与能耗。非法动作变为等待。
2. 常规用户 AoI 初始为 1。时隙末用新位置判定采集，成功时用最新已产生数据的真实年龄更新，否则增长 1。默认每步产生新数据。多名合格接收者只记最近一名。混合编队中无人机需有 500 米内的在线车辆中继，单一机型或 `--relay 0` 时直传。负责转发的车辆另得局部奖励，采集总量只记一次。
3. 默认在已过 30、60、90 步时各发布一个批次，每批 `max(1, 智能体数−1)` 个均匀随机位置。发布后才进入观测，下一时隙即可响应，最低等待 1 步。调度器按预计行程、已等待时间和中继距离做一对一派单，其他成员仍能顺路完成请求。只计首响应。等待时间包含截至终局仍未响应的请求。`--interval 0` 关闭应急。
4. 每个体初始 359640 J。无人机采用旋翼功耗模型，车按移动与怠速分别计费。个体电量不足时停止服务，其余成员继续。`--charging` 启用五座站，100 米内等待可按 1500 W 补能，充电时不采集。这里的能耗统计是用电总量，不扣除补入的电量。
5. `--radio range` 使用距离门限。`sinr` 在 28 GHz 路损上加入八子信道同频干扰与 3 Mbps 门限。`scheduled` 再按优先级为每个子信道只挑一个发射源。[公式与 UavNetSim 参考范围](docs/legacy.md) 解释了无线假设。中继目前只判断可达性，未实现完整分组网络。
6. `--dispatch relay` 为已发布的请求分别匹配无人机与可达的车辆。`--staging coverage` 按道路连通区域和服务半径布车。`--reserve` 启用两步 PD 返航规划与车辆电量预留。`--peers` 使用排除自身的队友距离，须搭配相同观察版本的权重。具体约束与旧模型兼容方式见[控制器和场景](docs/convoy.md#控制器和场景)。

```bash
# 真实道路、第二组封路、无人机离散 PD、充电
./mcs-docker -m mcs eval --road --road-map 2 --pd --charging --count 8 --replay \
  --policies random greedy MAPPO=release/road/mappo/31/best.npz --out runs/road-check
# 带权定点与非连续到达，四机四车
./mcs-docker -m mcs eval --city sf --mode arrival --drones 4 --cars 4 --count 8 \
  --policies random greedy MAPPO=release/sf/mappo/31/best.npz --out runs/arrival
# 路网 A* 单独查路，节点不可达时返回空列表
./mcs-docker -c 'from mcs.data import load_scene,route; m=load_scene(); print(route(m,0,20))'
```

其余常用选项包括 `--mode mobile|fixed|random|static|arrival`、`--limit N`、`--data-seed`、`--horizon` 和 `--battery`。fixed 冻结 CSV 首帧，static 读取旧地图点，random 按数据种子生成一张静态图，arrival 仅适用于旧金山。只用车或只用无人机时把另一类型的数量设为零。PD 作用于离散位置指令和上一步速度，禁飞区使用整条线段相交检测，目前没有机间避碰或六自由度飞控。

### 旧金山市政路网

将原来的 4 机 4 车自由移动模型放入同一个有向图，先直接迁移，再分别在有向图上训练。起点吸附到路口或细分点，车辆只能等候或沿下一条出边行驶。飞行器保留九块禁飞区，服务和中继沿用距离门限。应急请求仍在矩形内均匀采样，可能落到水面。地图和权重随仓库发布。

| 策略 | 平均 AoI ↓ | 应急响应率 ↑ | 含未响应的等待步数 ↓ | 用电 kJ ↓ |
|---|---:|---:|---:|---:|
| 贪心 | 23.98 | 14.3% | 52.93 | 1,753 |
| MA-BPTT + PG8 直接迁移 | 21.72 | 38.2% | 42.46 | 2,079 |
| [MA-BPTT + PG8 路网专训](release/road-sf/pg8/73) | 20.95 | **47.0%** | **38.94** | 1,993 |
| MAPPO 直接迁移 | 20.15 | 37.4% | 43.60 | 1,866 |
| [MAPPO 路网专训](release/road-sf/mappo/73) | **18.27** | 43.8% | 40.56 | 2,011 |

[256 局配对报告](release/report/road-sf/summary.json) · [逐局数据](release/report/road-sf/episodes.csv) · [单局决策和权重](showcase/sf/trace.json) · [道路来源、构图及精度](docs/sf-roads.md)

用原模型种子 31 初始化，按种子 73 各训练 2,000 次更新，每次 64 局、每局 120 步，共增加 30,720,000 个团队时隙。每 100 次更新在独立 128 局验证集选模。测试种子 513401，所有方法共享测试局。MA-BPTT 的响应率提高 8.74 个百分点，MAPPO 提高 6.45 个百分点，后者平均每局多耗约 145 kJ。这里每个方法只有一个训练种子。下文较早的旧金山自由移动成绩使用另一套动作约束。

```bash
# 使用仓库里的权重复算 256 局和首页旧金山回放
BACKEND=cpu scripts/sf_streets.sh eval
BACKEND=cpu ./mcs-docker -m mcs.showcase --fleet sf --out runs/sf
./mcs-docker -m mcs.recording jax --variant sf --regenerated runs/sf
# 如需从原自由移动权重重训，先构建 GPU 镜像
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 OUT=runs/fit scripts/sf_streets.sh train
BACKEND=cpu MODELS=runs/fit OUT=runs/retest scripts/sf_streets.sh eval
# 可选，在禁网容器录制生成的页面
scripts/record.sh build
scripts/record.sh runs/sf runs/sf-video
```

## 4. 学习器与实验口径

[旧版审计](docs/legacy.md) 追踪旧 CPU、CUDA、RLlib 的差异、未完成项和训练缺陷。[历史 README 与论文目录](docs/original-readme.md) 及 [旧镜像定义](docker/Dockerfile.warpdrive) 保留供核对。旧版用 PyCUDA 编译 WarpDrive 核，共享 PyTorch 设备缓冲区，按环境和智能体分配线程。线程 0 串行处理不少全局任务，训练还会逐步同步并回传整批数据。

新入口使用同一个 [JAX 状态转移](mcs/world.py)，`vmap` 跨世界并行，`lax.scan` 推进时间，`jit` 编译采样和更新。训练决策无需逐步回传 CPU。actor 共享 18→16→16→1 的候选打分网络，输入包含服务范围内的年龄、队友距离、应急派单、能耗和位置特征。它依赖全队共享的当前信标与调度信息，不读取未来轨迹。不要将结果解释成通信受限的全分散感知。

| 方法 | 实现与差异 |
|---|---|
| A2C | 同步采样，个体价值、整局 GAE 和熵正则。每批新样本只执行一次整批更新，不使用 PPO 比率裁剪。 |
| IPPO | 共享策略，个体价值仅看本机候选特征。 |
| MAPPO | 价值网络另外看全队位置、余电、全局年龄和任务进度。与 IPPO 均缓存采样时的 log-prob，整局反向 GAE，3 轮打乱，每轮 4 个小批次，裁剪比率、熵正则、Huber 价值损失与梯度裁剪。 |
| MA-BPTT | 硬动作和实际采集做前向，反向用 Gumbel 扰动后的 softmax 位移混合、平滑感知和中继边界传梯度。每 8 步截断，重计算时隙降低显存。停止对信标特征反传。路网节点、派单和信道判决的导数是近似，评测统一使用硬规则。 |

技术参考来自 Crazyflow 的 `thu-formation@5265248`（候选策略、离散直通与截断）、`dani-pursuit@fdd08e9`（团队价值与配对预算）、`official-crazymarl@5b18b49`（IPPO）、`official-flycrane@697652a`、`official-flare@73fff02` 和 `raptor@23b7240`（验证选模、原始评测与回放）。本任务直接使用可微近似的感知仿真，没有引入无人机飞行世界模型。细节见 [策略](mcs/policy.py)、[更新](mcs/learn.py) 和 [运行记录](mcs/train.py)。

团队奖励为加权年龄减少量减去 0.025 倍当前加权 AoI、0.12 倍未结请求数和 0.008 倍当步用电 kJ，加上每个响应 1.5 和靠近请求的进展奖励。PPO 再加入 0.6 倍局部服务与中继奖励。MA-BPTT 直接优化团队奖励。选模使用另一套固定业务评分 `−加权 AoI − 0.3 × 含未结的平均等待 + 8 × 响应率 − 0.002 × 总用电 kJ`，这组权重是本分支的实验选择。

## 5. 实测与边界

主线共发布 43 份选中权重、2,991,360,000 个团队时隙和 68 份配对报告。`./mcs-docker -m mcs.verify` 同时检查四段主线录屏，按每一辆车的初始位置和逐步动作核验道路约束。下方历史报告的三个旧播放器保留原设备上的逐帧轨迹和指标，更新底图与交互。旧记录没有单列充电标记，按站内停留重建。不同设备重推时临界动作可能分叉。

### 多机多车、备用电量与封路

[34 组完整报告](release/report/convoy.md) · [逐模型 CSV](release/report/convoy.csv) · [54 组配对差值与区间](release/report/convoy.json) · [训练模型与验证曲线](release/long) · [复算步骤](docs/convoy.md)

本轮增加 12 个模型，训练合计 1,797,120,000 个团队时隙。每组从未参与选模的种子 891203 派生 512 局，沿用 KAIST 的 92 条用户轨迹。每局有 120 个 15 秒时隙、8 个子信道，无人机按离散 PD 指令飞行，车辆沿真实道路行驶。常规工况每 30 步新增一批请求，数量为机车总数减一。等待时间计入到终局仍未完成的请求。AoI 为用户信息年龄，越低表示采集越及时。

![不同队形、路网及电量下的响应率、等待、AoI 和耗电](release/report/convoy.svg)

下表分开比较派单和权重。Field 是旧版四机四车策略，Relay 用协同派单重训四机四车，Mixed 共用一个网络轮换训练四种场景。后两列取三个训练种子的均值。每格列出 **应急响应率 / 平均等待步数**。首列与第三列对应图中前四组。

| 队形 | 旧权重就近派单 | 旧权重协同派单 | Relay 协同派单 | Mixed 协同派单 |
|---|---:|---:|---:|---:|
| [4 机 4 车](release/report/convoy-4d4c-relay/episodes.csv) | 96.60% / 7.99 | 98.74% / 6.11 | 99.00% / 4.34 | 98.99% / 4.59 |
| [6 机 3 车](release/report/convoy-6d3c-relay/episodes.csv) | 95.61% / 9.31 | 98.31% / 6.93 | 97.12% / 6.65 | 98.71% / 5.63 |
| [8 机 8 车](release/report/convoy-8d8c-relay/episodes.csv) | 98.06% / 5.37 | 99.12% / 4.39 | 99.20% / 3.62 | 99.24% / 3.61 |
| [5 机 2 车](release/report/convoy-5d2c-relay/episodes.csv) | 90.92% / 13.95 | 96.13% / 10.85 | 91.50% / 12.17 | 95.23% / 10.53 |

只换派单就解释了四机四车大部分响应率增益。继续重训后，主要变化是等待、AoI 和用电。新旧权重都用协同派单时，AoI 从 7.93 降至 7.23 步，用电从 1,806 降至 1,455 kJ。五机两车没出现在训练中，地面中继较少，旧模型加协同派单仍有最高的响应率。Mixed 缩短了等待，但 AoI 达 10.68 步，比就近派单的 9.40 步高。

六机三车专训时，训练和执行都用协同派单的 NativeRelay 响应率为 **98.97%**，等待 **5.03 步**。训练时用就近派单、执行时换成协同派单，结果为 98.65% 和 5.72 步。所有权重与测试配置见[实验说明](docs/convoy.md)。

采用就近派单时，6 机 3 车的 MA-BPTT 专训策略响应率为 **96.43%**，同预算 MAPPO 为 90.69%，直接迁移 4 机 4 车长训策略为 93.61%。8 机 8 车的专训策略对比直接迁移，平均等待由 4.73 步降至 **3.57 步**，用电由 3,080.7 降至 2,645.2 kJ。两项专训实验各用一个训练种子。

**低电量时的取舍**。在路网 0 上，4 机 4 车使用相同的三组 Relay 权重，电池容量降至每台 160 kJ。启用返航后响应率从 [70.68%](release/report/convoy-160kj-plain/summary.json) 升至 [98.82%](release/report/convoy-160kj-reserve/summary.json)，差值的 95% 配对区间为 +27.58 至 +28.71 个百分点。每局结束时平均耗尽的设备从 4.06 台降至 0。充电站平均补入 540.1 kJ，设备总耗电增加 439.8 kJ。该策略提高了可用时间，依赖补能站持续供能。

**观测与迁移的限制**。排除自身后重新训练的 Peers 在四机四车中将同种子等待从 4.31 降至 4.06 步，五机两车的响应率却下降 3.97 个百分点。另用三套新生成的固定点测试，Relay 相比相同派单的 Field 等待更短，AoI 高出 1.22 至 3.67 步。迁移时应同时检查应急任务和日常采集。

### 封路时怎样分配七台设备

路网 3 被分成 51 个连通区域。以下各组共用 Relay 的三份权重，统一按道路覆盖布车，每 20 步出现 6 个请求，共 30 个。保持队伍规模、应急位置和八个子信道不变。几何上限只检查能否接近目标，忽略到达时间、信道竞争与耗电。

| 队形 | 响应上限 | 实际响应 | 等待步数 | AoI | 用电 kJ |
|---|---:|---:|---:|---:|---:|
| [6 机 1 车](release/report/convoy-surge-6d1c/episodes.csv) | 42.98% | 36.61% | 39.35 | 15.24 | 1,805.6 |
| [5 机 2 车](release/report/convoy-surge/episodes.csv) | 67.83% | 58.27% | 28.88 | 41.98 | 1,644.3 |
| [4 机 3 车](release/report/convoy-surge-4d3c/episodes.csv) | 86.99% | 82.47% | 13.63 | 8.88 | 1,440.3 |
| [3 机 4 车](release/report/convoy-surge-3d4c/episodes.csv) | 93.52% | 90.71% | 9.69 | 10.35 | 1,146.9 |
| [2 机 5 车](release/report/convoy-surge-2d5c/episodes.csv) | 96.36% | 92.56% | 9.19 | 13.86 | 1,048.4 |
| [1 机 6 车](release/report/convoy-surge-1d6c/episodes.csv) | 97.14% | 79.06% | 17.04 | 25.00 | 873.1 |

在这张地图上，应急优先可选 2 机 5 车，兼顾移动用户新鲜度可选 3 机 4 车。继续增加车辆提高了几何上限，但只剩一架飞机时实际响应率下降。这组追加测试源于五机两车的失效案例，使用相同的评测样本，跨地图部署前仍需验证。

### 双机双车与算法对照

KAIST 主实验中 IPPO、MAPPO 和 MA-BPTT 用种子 31、73、211 各训练 3000 次，每次 128 局 × 120 步，即每个模型 4608 万团队时隙。每 100 次在同一批 128 个验证场景（80317）选最优，含第 0 次。测试用 350471 派生的 256 个场景，所有方法配对相同起点和请求。**真实用户轨迹在训练和测试间共享**。独立的是起点、应急位置与随机动作流。表中每种学习算法取三个种子的等权均值，原始结果见 [JSON](release/report/kaist/summary.json)。

| 策略 | AoI ↓ | 超阈率 ↓ | 人时隙覆盖率 ↑ | 响应率 ↑ | 等待步数 ↓ | 用电 kJ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| 随机合法动作 | 30.84 | 65.5% | 9.7% | 41.8% | 41.68 | 1218 |
| 贪心 | 11.32 | 21.6% | 61.7% | 24.0% | 47.54 | 988 |
| IPPO | 4.11 | 9.1% | 58.1% | 61.4% | 29.09 | 684 |
| MAPPO | 3.74 | 9.7% | 59.1% | 94.1% | 10.96 | 1023 |
| MA-BPTT | 3.94 | 9.5% | 52.0% | 91.9% | 13.28 | 1096 |

![验证集上三个种子的均值和范围，从第 100 次更新开始](release/report/validation.svg)

贪心按当前可达的加权年龄和应急价值选动作，覆盖率高，却频繁重复服务密集区域。`coverage` 是成功更新的人时隙占比。超阈按严格大于计算。新鲜度为 `1 − mean(min(AoI / 阈值, 1)²)`。报告同时给出仅已响应请求的等待、连接率、剩余电量和首个方法作为参照的逐局分差。无请求场景的响应与延迟记为 0。

| 额外实验，种子 31 | MAPPO 的 AoI / 响应率 | MA-BPTT 的 AoI / 响应率 |
|---|---:|---:|
| [KAIST 四机四车，直接迁移](release/report/larger/summary.json) | 3.03 / 95.2% | 2.61 / 95.3% |
| [KAIST 真实路网，重新训练](release/report/road/summary.json) | 4.23 / 74.4% | 10.76 / 42.5% |
| [旧金山四机四车，直接迁移](release/report/transfer/summary.json) | 21.24 / 49.2% | 27.07 / 79.3% |
| [旧金山四机四车，重新训练](release/report/sf/summary.json) | 16.99 / 78.7% | 20.80 / 76.3% |

- [路网微调](release/report/hybrid/summary.json) 从 MAPPO 出发再做 1500 次 MA-BPTT 更新，验证集最优仍是第 0 次。优先降低 AoI 时选 MAPPO，优先应急时另见下方 PG8。
- [直接切换同频干扰](release/report/sinr/summary.json) 时 MAPPO 的响应率仅 2.8%。[干扰专项重训](release/report/sinr-fit/summary.json) 后 AoI 22.86、响应率 91.6%。[增加集中信道调度并重训](release/report/scheduled-fit/summary.json) 后 AoI 9.37、响应率 85.0%。改善数据新鲜度与优先响应求助之间存在取舍。
- [静态 187 点](release/report/static/summary.json)、[全部训练计划](scripts/train_suite.sh) 和 [验证脚本](mcs/verify.py) 随仓库提供。早期对照含下方编队实验，合计 29 次训练、1,163,520,000 个团队时隙和 33 份配对报告。KAIST、路网、旧金山与微调在 RTX PRO 5000 72GB 上完成，通信专项在 RTX 4070 Ti SUPER 上完成。服务器复用了已有且 JAX、NumPy、Optax 版本一致的容器。各组的编译、训练、验证时间分别记录，包含共享设备负载，不能直接用来比较不同 GPU。浮点归约与并行度可使重训权重、临界动作和耗时变化。

### 编队实验

真实路网上，四辆车按可行路段移动，四架无人机通过在线车辆中继。92 个移动用户与 3 批各 7 个紧急请求竞争 8 个子信道。信道选择、派单和路口决策有离散跳变，单靠平滑半径传回的梯度很难学会响应求助。这里对 MA-BPTT 加入可选的团队策略梯度。每步按照所有成员实际选择动作的联合对数概率求导，乘以该局从当前时刻起的团队折扣回报与同一步其他 95 局均值之差。回报折扣为 0.94，回报与基线均停止反传。这是两种梯度的加权组合，可能带偏差，硬仿真和前向奖励保持不变。[实现](mcs/learn.py) · [前向与梯度测试](tests_jax/test_learn.py)

```bash
# 直接使用发布权重和原始评测后端，生成 HTML、GeoJSON 和逐局统计
BACKEND=cpu scripts/eval_suite.sh fleet

# 从零复训效果最好的配置之一。每轮 96 个环境，每局 120 步
BACKEND=gpu GPU=0 ./mcs-docker -m mcs train --algo mabptt --team-pg 8 \
  --drones 4 --cars 4 --road --radio scheduled --updates 4000 --batch 96 \
  --seed 31 --every 100 --validation 128 --out runs/team
./mcs-docker -m mcs eval --drones 4 --cars 4 --road --radio scheduled \
  --count 256 --replay --out runs/team-eval --policies greedy PG8=runs/team/best.npz
```

全量复训用 `scripts/train_suite.sh fleet`。评测还读取 `kaist` 和 `road` 的 2+2 MAPPO 作为迁移对照，使用自训权重时先跑 `ppo` 和 `roads`。下表采用 CPU 配对评测。策略种子 31 做消融，MAPPO 与 PG8 取 31、73、211 的等权平均。训练在 RTX PRO 5000 72GB 上进行，每个模型 4608 万团队时隙。训练与测试共用 KAIST 用户轨迹。

| 方法 | AoI 步 | 响应率 | 等待步数 | 总用电 kJ |
|---|---:|---:|---:|---:|
| 贪心 | 14.61 | 19.1% | 49.38 | 1409 |
| 直接迁移 2+2 MAPPO | 23.58 | 21.5% | 47.79 | 1423 |
| 迁移 2+2 路网 MAPPO | 16.30 | 47.3% | 35.89 | 1862 |
| MA-BPTT，权重 0 | 13.07 | 50.6% | 31.69 | 1414 |
| MA-BPTT，权重 1 | 8.36 | 86.8% | 14.56 | 1707 |
| MAPPO | 7.97 | 90.66% | 14.31 | 1842 |
| MA-BPTT，权重 8（PG8） | 7.87 | 95.92% | 9.30 | 1771 |

PG8 相比 MAPPO 平均多响应 5.26 个百分点，等待缩短 5.02 步，少用 70.7 kJ。与贪心相比仍多用约 26% 电。PG8 每步成功更新的常规用户占 7.75%，接近 8 个子信道的容量限制。[配对估计](release/report/fleet/comparison.json)先按场景取三种子的均值，再从 256 个场景有放回抽样 10,000 次，响应率差的 95% 区间为 4.71 至 5.82 个百分点。该区间只描述这些固定模型在本场景分布上的差异。[逐局数据](release/report/fleet/episodes.csv) · [复算代码](mcs/fleet.py) · [训练日志](release/fleet)

[![四机四车在路网约束下的 MAPPO 和 PG8 轨迹](release/report/fleet/replay.gif)](release/report/fleet/replay.mp4)

[历史编队实验 MP4](release/report/fleet/replay.mp4) · [交互回放](release/report/fleet/replay.html) · [终局图](release/report/fleet/replay.svg) · [录屏清单](release/report/fleet/recording.json)

这段录屏使用原实验保存在 HTML 中的 121 帧轨迹。构建录屏镜像后，执行 `scripts/record.sh report release/report/fleet runs/fleet-movie` 即可重录。

**迁移和算法选择。** [双机双车路网](release/report/road-pg8/summary.json)上，PG8 把 MAPPO 的响应率从 74.4% 提到 85.1%，AoI 从 4.23 升至 4.73 步。[旧金山四机四车](release/report/sf-pg8/summary.json)上，MAPPO 的 AoI 为 16.99、响应率 78.7%，优于 PG8 的 18.10 和 75.5%。[同步 A2C](release/report/a2c/summary.json)按种子 31 在 KAIST 基础场景训练 3000 轮，AoI 3.71 步，响应率 71.6%，可用 `scripts/train_suite.sh a2c` 复训。

### 完整链路与封路测试

在 `fleet` 的路网与信道约束上，再启用离散 PD 飞行控制和充电。分别以 MAPPO 和 PG8 从零训练，种子 31，3000 轮、每轮 96 局，训练只用路网 0。评测沿用相同策略权重，路网 1–3 从原始图删除不同节点。常规用户、请求、通信和奖励保持不变。迁移对照使用 `fleet` 的 PG8 权重。

```bash
# 已发布权重。在第三组封路中比较三种策略，生成离线地图
./mcs-docker -m mcs eval --drones 4 --cars 4 --road --road-map 3 --pd --charging \
  --radio scheduled --staging connected --count 256 --replay --out runs/closures \
  --policies MAPPO=release/field/mappo/31/best.npz PG8=release/field/pg8/31/best.npz greedy
./mcs-docker -m mcs.deployment runs/closures

# 按组复算，最后一组使用新的测试种子
for group in field area staged holdout; do
  BACKEND=gpu GPU=0 scripts/eval_suite.sh "$group"
done
# 仅重训带充电和 PD 的两组
BACKEND=gpu GPU=0 scripts/train_suite.sh field
```

集中出发时，部分道路与初始车队完全隔断。无人机必须在车辆中继半径 500 m 内，感知距离为 200 m。因此到所有可达车辆节点都超过 700 m 的请求必然无法完成。[几何上限](mcs/deployment.py)忽略耗电、通行时间、充电状态与信道竞争，只能作为乐观估计。

布车在任务开始前完成。只用静态道路、站点和均匀 40×40 网格，按服务范围和距离逐车优化，未读取轨迹、随机起点或未来请求。`central` 沿用中心附近随机起点。`area` 按可达面积布车，可能选到孤立充电站，车只能等待并进入充电状态，无法中继。`connected` 只允许在含至少 3 个节点的连通区域内布车，初始位置须在充电区外。提前调车的成本没有计入。每次只改变车辆初始节点，使用同一随机键配对无人机起点与请求。

|路网|连通区域|集中出发的响应上限|PG8 集中出发|PG8 按面积布车|PG8 加连通与充电约束|约束布车后的 AoI|
|---|---:|---:|---:|---:|---:|---:|
|[0](release/report/field-0/summary.json)|1|99.5%|96.1%|97.2%|[96.7%](release/report/staged-0/summary.json)|7.73|
|[1](release/report/field-1/summary.json)|49|71.3%|62.5%|95.5%|[95.5%](release/report/staged-1/summary.json)|7.90|
|[2](release/report/field-2/summary.json)|51|63.2%|58.3%|[16.6%](release/report/area-2/summary.json)|[87.0%](release/report/staged-2/summary.json)|7.96|
|[3](release/report/field-3/summary.json)|51|55.7%|49.2%|55.0%|[89.7%](release/report/staged-3/summary.json)|8.23|

布车约束针对第一次测试暴露的失效情况设计，因此又用种子 772049 独立抽取每组 256 个场景复核。路网 1、2、3 上，PG8 集中出发分别响应 [60.5%](release/report/new-1-central/summary.json)、[57.8%](release/report/new-2-central/summary.json)、[47.7%](release/report/new-3-central/summary.json)，约束布车后分别为 [95.1%](release/report/new-1-connected/summary.json)、[86.6%](release/report/new-2-connected/summary.json)、[88.7%](release/report/new-3-connected/summary.json)。分散布车让更多车辆实际参与服务，三组运行用电均上升。这里只验证相同地图上的新请求和起点。

[第三组封路的交互回放](release/report/staged-3/replay.html)可切换 MAPPO、PG8、直接迁移与贪心，对照地图上的站点、连线和未完成请求。

## 6. 相关复现

[18 项实录与逐帧数据](docs/gallery.md)按提交固定了视频、HTML、模型和逐帧记录。每个任务在自己的分支运行。点击表中的项目名，可以查看该分支的入口、数据、训练命令和实验限制。原始上游提交、数据来源和许可见 [BIT-MCS 公开仓库清单](docs/bit-mcs.md)。

这 18 个分支共用 [JAX 模拟与学习代码](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/commit/e7aeb7e09ac84097e5d72e36b1e56867d3c1dc7a)，另有各自的任务实现、权重、测试和回放。上游缺失的仿真器、数据和配置会影响比较。下面只比较各分支在同一口径下的新旧结果。原始 WarpDrive 文件供审计，旧镜像和旧权重未在新运行时验证。

### 选择任务

| 采集与协同 | 场景与实现 | 复现实测与限制 |
|---|---|---|
| [hi-MADRL](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-hi-madrl/README.md) | 2 机 2 车、校园有向路网、NOMA、混合 PPO、h-CoPO、i-EOI | NCSU 移动点能效 6.08 → 8.22，固定点 8.34 → 8.28。固定点测试对中继带宽分配敏感。 |
| [GCRL-min-AoI](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-gcrl-min-aoi/README.md) | 三校园关系图卷积、运动预测、有限深度规划 | NCSU 加训到 3,072 轮后平均 AoI 5.4121 步，原 768 轮为 5.4063。同预算无网络束搜索为 5.3785。 |
| [DRL-UCS-AoI-Threshold](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-ucs-aoi-threshold/README.md) | 3 机、逐包队列、阈值惩罚、Transformer | 截止期感知 GTrXL 每城测 128 局。北京主分数 29.51 → 28.68，旧金山 31.26 → 30.23，旧金山超时率略升。 |
| [DRL-freshMCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-freshmcs/README.md) | 双机多天线、IQN、循环网络、优先经验回放 | 128 组未见起点，平均 AoI 从 14.305 降至 14.128 步，贪心为 21.579。每机比旧模型多耗 7.19 kJ。 |
| [DRL-eFresh](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-efresh/README.md) | 采集、回传到基站、绕障与循环 PPO | 128 组需求扰动中，交付率 99.26% → 100.00%（四舍五入），碰撞 1.40 → 0。能效 6.828，贪心为 6.822。 |
| [human_drone_SC](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-human-drone-sc/README.md) | 人机协同、充电、Cubic Map、FD-MAPPO | 限制策略熵后，KAIST 采集率 49.56% → 52.49%，平均拒绝指令 42.38 → 33.92 次。NCSU 采集率 31.02% → 32.19%。 |
| [MADRL-PosVCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-madrl-posvcs/README.md) | 5 车、双层商场、两期指纹、约束 MAPPO、VIME | 128 局中平均乘梯 50.38 → 5.71 次，采集率 99.02% → 99.30%。使用路网先验。 |
| [DRL-SIM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-sim/README.md) | 10 车、社会关系、任务激励与贡献决策 | 1,024 局中平台效用 17.995 → 19.342，每车效用 0.84613 → 0.83272。回放展示各车分账与贡献。 |

| 能源与多任务 | 场景与实现 | 复现实测与限制 |
|---|---|---|
| [DRL-EC3](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-ec3/README.md) | 双机、连续动作、优先回放 MADDPG | 128 张新图的平均航程 160.58 → 148.30，能效 2.59832 → 2.62073。同路径规则为 2.61835。 |
| [Edics](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-edics/README.md) | 上游与 EC3 代码相同，另做局部卷积和多步回报消融 | 双尺度 CNN 和航点引导使平均能效 2.58909 → 2.61108。另测障碍旁停滞的一局及修复效果。 |
| [e-Divert](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-e-divert/README.md) | 有限补能、三帧卷积记忆、MADDPG | 按需补能使平均补入量 123.01 → 104.75，采集率 99.993% → 99.082%。另测六张未完成地图的恢复策略。 |
| [jPPO-ConvNTM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-jppo-convntm/README.md) | 联合 PPO 和卷积外部记忆 | 128 张新图能效 1.29353 → 1.31793，采集率 100%。与纯直达规则的差异不显著。 |
| [DRL-CEWS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-cews/README.md) | 稀疏奖励、位置嵌入好奇心 | 缺原完整配置。双机两站 100 点适配中，重访折扣能效 0.376482 → 0.376520，差异很小。 |
| [DRL-MTVCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-mtvcs/README.md) | 20 个任务、V-trace、PopArt、迁移与补能 | 4 个留出任务能效 0.12311 → 0.28923。仅用新版规划为 0.28759，主要收益来自规划。 |
| [DRL-DisasterVC](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-disastervc/README.md) | 多头关系注意力、重复回放、目标网络、像素控制 | 缺原始 DisasterSim，使用 KAIST 点和合成楼体。8 套新布局上平均能效 7.650 → 12.836，已知布局的采集率略降。 |

| 辅助预测 | 任务与数据 | 复现实测与限制 |
|---|---|---|
| [AttConvLSTM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-attconvlstm/README.md) | 4 帧输入、5 步流入流出预测，替换为旧金山和 KAIST 轨迹 | 按时间留出，旧金山五步未校准 RMSE 0.45437 → 0.43107。不能直接对照上游数据集。 |
| [Time-Aware-Location-Prediction](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-time-aware-location-prediction/README.md) | 按查询时间预测区域与下一地点，使用上游支持的 [Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) | 15,576 个查询的首选地点命中率为 22.72%，历史频次为 17.48%。关闭记忆后 MRR 略高。 |
| [SIMS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-sims/README.md) | Ciao 商品评分类别预测，序列记忆与社交自编码 | 53,010 条评论的 MRR 为 0.59878，去除邻居输入后为 0.60203。未观察到社交增益。 |

### 从独立快照复核

```bash
# 在 jax 分支执行。先构建通用 CPU 镜像
./mcs-docker build
scripts/check_branches.sh jax-hi-madrl
# 全部分支按顺序检查
scripts/check_branches.sh all
```

[批量检查脚本](scripts/check_branches.sh)使用[固定提交清单](scripts/branches.tsv)逐项解包到 `runs/branch-checks/session.*/` 下的新目录。可用 `CHECK_ROOT` 指定数据盘目录，用 `CHECK_JOBS=2` 同时核查两项。外部输入由相应的 Docker 下载脚本获取。脚本不会切换当前工作树或重新训练。

1. 逐文件比对共用模拟器、学习器、底图和道路数据，执行各分支专用测试和发布校验。
2. 从该任务的权重重新推理，逐字节比对 `showcase/trace.json` 和 `showcase/replay.html`。另行复算 UCS 旧金山回放。逐帧解码 GIF 并验证循环、时长和画面变化。检查视频、动图和封面与[发布记录](docs/recordings.json)一致。
3. 跨分支检查模型、逐帧数据、HTML、MP4、缩略图是否重复。任一重复都会失败。通过后打开命令末尾打印的 `index.html`，即可离线浏览全部回放。

### 打包可直接打开的离线地图合集

完整检查结束后，可将四段主线回放和八项带地理或室内地图的实验放到同一个目录。以下命令选取默认位置最近一次运行的目录，请确认它已完成全部检查。若自定义了 `CHECK_ROOT`，将 `session` 改为检查脚本打印的目录。

```bash
session=$(ls -td runs/branch-checks/session.*/ | head -1)
./mcs-docker -m scripts.pack_maps "$session" --zip
```

打开 `runs/map-replays/index.html`，或将 `runs/map-replays.zip` 完整解压后打开其中的 `index.html`。每个场景都有交互地图、录屏、原始帧和录制校验值。无需网页服务器。北京的局部图保留在 [UCS 分支](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-ucs-aoi-threshold)，地图合集选用该分支的旧金山回放。

各分支还提供独立的 `./replay-task` 和 `scripts/record.sh`。重录时容器里的 Chromium 操作页面时间轴，FFmpeg 编码输出。长轨迹保留全量数据，视频最多抽取 181 帧。README 的循环 GIF 最多保留 80 帧，六个采集任务跳过完成后的静止尾段。完整 MP4 保留原始录制时长。可执行 `scripts/record.sh preview showcase runs/preview` 直接从发布的 MP4 重新生成动图。换浏览器版本或编解码器可能改变视频字节。

另有两个项目未纳入训练清单。[Cadre](https://github.com/BIT-MCS/Cadre) 面向 CARLA 视觉驾驶，依赖独立模拟器与感知模型，未用路网质点控制代替驾驶测试。[U21A20519](https://github.com/BIT-MCS/U21A20519) 是成果展示网站。预测分支单独评测，未把它们的预测引入主线策略或合并统计成绩。
