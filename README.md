# Mobile Crowdsensing · JAX

两架无人机和两辆车在 30 分钟内持续采集移动用户的数据，同时响应临时出现的求助。车可以沿真实路网行驶，无人机需要就近找到中继车辆。问题是怎样让分散在城市各处的用户保持数据新鲜，又能及时响应突发请求，控制全队能耗。

在 KAIST 的 92 条真实用户轨迹上，三个种子的 MAPPO 在独立抽取的 256 组起点与应急事件中，平均信息年龄（AoI）为 **3.74 步**，应急响应率 **94.1%**。同条件贪心策略分别为 11.32 步、24.0%。MAPPO 的用电量比贪心高约 3.6%。[逐局结果](release/report/kaist/episodes.csv) · [模型与训练记录](release/kaist) · [下载离线回放](release/report/replay/replay.html)

**4 机 4 车、真实路网和 8 子信道调度** 下，增加团队策略梯度的 MA-BPTT 在三个训练种子上平均响应 **95.92%**，含未响应请求的平均等待为 **9.30 步**。建议从[编队复现实验](#编队实验)开始。[模型](release/fleet/pg8) · [12 种策略的离线回放](release/report/fleet/replay.html) · [分支目录](#6-相关复现)

若还需要飞行控制、充电和封路，请看[完整链路与封路测试](#完整链路与封路测试)。严重封路时，先检查车辆是否能进入不同的路网连通区域。提前分区布车可明显减少中继盲区。

![同一测试局中 MAPPO 和贪心策略的航迹](release/report/replay/replay.svg)

## 1. 先在 CPU 复算一局

需要 Linux x86-64、Git 和 Docker。GPU 训练还要求已有的 NVIDIA 驱动及 Docker GPU 支持。基础场景和已训练策略随仓库提供。以下命令都从仓库根目录执行，无需宿主 Python、Conda、CUDA Toolkit、SSH 服务或实验平台账号。

```bash
git clone -b jax https://github.com/superboySB/Awesome-Mobile-Crowdsensing.git
cd Awesome-Mobile-Crowdsensing
./mcs-docker build
./mcs-docker -m mcs inspect --road
./mcs-docker -m mcs.verify
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax
./mcs-docker -m mcs eval --policies greedy MAPPO=release/kaist/mappo/31/best.npz \
  --count 16 --replay --out runs/quickstart
```

最后一条会评测 16 局，回放固定取编号 0。CPU 实测这 16 局 MAPPO 平均 AoI 3.79 步、响应率 95.1%。打开 `runs/quickstart/replay.html`，拖动时间轴、切换策略、检查剩余电量和服务链路。浏览器无需联网。`replay.svg` 可用作静态图，`replay.geojson` 含 WGS84 轨迹和事件，`summary.json` 与 `episodes.csv` 分别记录均值和每局指标。查看网页请先下载 HTML，GitHub 文件页只展示源文。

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
| 车辆可选路网 | GraphML，450 个细分节点 | 合成四邻接网格 |
| 禁飞区 | 无 | 9 个矩形 |

[数据入口](mcs/data.py) 按 ID 和时间戳校验采样完整性，读取以米计的 `x_distance,y_distance`，东、北为正。图中经纬度由地图边界线性还原。KAIST 路网按旧原型建成双向图，路段按长度细分到每步最多 120 米。车辆沿细分节点间的直线移动。没有旧金山实测道路文件，因此在那里启用 `--road` 使用合成路网。默认自由移动时，底图仅供定位。

1. 每步 15 秒，默认 120 步。初始位置在地图中心两侧各 12% 范围内抽样，`--jitter 0` 固定中心。无人机在前、车辆在后。动作 0–8 对应停、东、西、北、南、东北、东南、西北、西南。无人机速度上限 18 m/s，车 8 m/s。路网动作选择实际相邻节点，方位冲突时取最近空闲方向。`World.options` 返回候选位置、合法掩码与能耗。非法动作变为等待。
2. 常规用户 AoI 初始为 1。时隙末用新位置判定采集，成功时用最新已产生数据的真实年龄更新，否则增长 1。默认每步产生新数据。多名合格接收者只记最近一名。混合编队中无人机需有 500 米内的在线车辆中继，单一机型或 `--relay 0` 时直传。负责转发的车辆另得局部奖励，采集总量只记一次。
3. 默认在已过 30、60、90 步时各发布一个批次，每批 `max(1, 智能体数−1)` 个均匀随机位置。发布后才进入观测，下一时隙即可响应，最低等待 1 步。调度器按预计行程、已等待时间和中继距离做一对一派单，其他成员仍能顺路完成请求。只计首响应。等待时间包含截至终局仍未响应的请求。`--interval 0` 关闭应急。
4. 每个体初始 359640 J。无人机采用旋翼功耗模型，车按移动与怠速分别计费。个体电量不足时停止服务，其余成员继续。`--charging` 启用五座站，100 米内等待可按 1500 W 补能，充电时不采集。这里的能耗统计是用电总量，不扣除补入的电量。
5. `--radio range` 使用距离门限。`sinr` 在 28 GHz 路损上加入八子信道同频干扰与 3 Mbps 门限。`scheduled` 再按优先级为每个子信道只挑一个发射源。[公式与 UavNetSim 参考范围](docs/legacy.md) 解释了无线假设。中继目前只判断可达性，未实现完整分组网络。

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
- [静态 187 点](release/report/static/summary.json)、[全部训练计划](scripts/train_suite.sh) 和 [验证脚本](mcs/verify.py) 随仓库提供。含下方编队实验，合计 29 次训练、1,163,520,000 个团队时隙和 33 份配对报告。KAIST、路网、旧金山与微调在 RTX PRO 5000 72GB 上完成，通信专项在 RTX 4070 Ti SUPER 上完成。服务器复用了已有且 JAX、NumPy、Optax 版本一致的容器。各组的编译、训练、验证时间分别记录，包含共享设备负载，不能直接用来比较不同 GPU。浮点归约与并行度可使重训权重、临界动作和耗时变化。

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

![四机四车在路网约束下的 MAPPO 和 PG8 轨迹](release/report/fleet/replay.svg)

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
|[0](release/report/field-0/summary.json)|1|99.4%|96.1%|97.2%|[96.7%](release/report/staged-0/summary.json)|7.73|
|[1](release/report/field-1/summary.json)|49|69.4%|62.5%|95.5%|[95.5%](release/report/staged-1/summary.json)|7.90|
|[2](release/report/field-2/summary.json)|51|61.0%|58.3%|[16.6%](release/report/area-2/summary.json)|[87.0%](release/report/staged-2/summary.json)|7.96|
|[3](release/report/field-3/summary.json)|51|53.5%|49.2%|55.0%|[89.7%](release/report/staged-3/summary.json)|8.23|

布车约束针对第一次测试暴露的失效情况设计，因此又用种子 772049 独立抽取每组 256 个场景复核。路网 1、2、3 上，PG8 集中出发分别响应 [60.5%](release/report/new-1-central/summary.json)、[57.8%](release/report/new-2-central/summary.json)、[47.7%](release/report/new-3-central/summary.json)，约束布车后分别为 [95.1%](release/report/new-1-connected/summary.json)、[86.6%](release/report/new-2-connected/summary.json)、[88.7%](release/report/new-3-connected/summary.json)。分散布车让更多车辆实际参与服务，三组运行用电均上升。这里只验证相同地图上的新请求和起点。

[第三组封路的交互回放](release/report/staged-3/replay.html)可切换 MAPPO、PG8、直接迁移与贪心，对照地图上的站点、连线和未完成请求。

## 6. 相关复现

[BIT-MCS 公开仓库清单](docs/bit-mcs.md) 固定了核查时的上游提交、入口、数据和许可信息。各项复现独立维护，查看相应分支的 `docs/reproduce.md` 获取该任务的训练、评测和对照结果。原始 WarpDrive 文件仍留在本分支供审计，旧镜像与旧 checkpoint 未在新运行时验证，不应混用旧安装命令或把新分数当作旧论文的直接复测。

### 选择任务

点击实验名可查看该分支的容器、数据、训练命令、评测和已知差异。各分支从同一版 JAX 基座 `e2bd64a` 独立开发，保留当时的基座说明和权重。后续的四机四车策略梯度实验在当前 `jax` 分支。不同任务中的能效、奖励和时间单位各有定义，表中数值仅用于该行内部比较。

| 采集与协同 | 场景与实现 | 复现实测与限制 |
|---|---|---|
| [hi-MADRL](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-hi-madrl/docs/reproduce.md) | 2 机 2 车、校园有向路网、NOMA、混合 PPO、h-CoPO、i-EOI | NCSU 和 Purdue 固定点扰动平均采集率 84.89%、89.57%。Purdue 单用 h-CoPO 能效更高。 |
| [GCRL-min-AoI](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-gcrl-min-aoi/docs/reproduce.md) | 三校园关系图卷积、运动预测、有限深度规划 | Purdue、KAIST、NCSU 留出起点 AoI 2.889、2.439、5.806。三校均优于贪心，仍落后于同预算启发式搜索。 |
| [DRL-UCS-AoI-Threshold](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-ucs-aoi-threshold/docs/reproduce.md) | 3 机、逐包队列、阈值惩罚、Transformer | 北京、旧金山采集率 96.04%、93.54%。清空记忆的对照表现接近。 |
| [DRL-freshMCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-freshmcs/docs/reproduce.md) | 双机多天线、IQN、循环网络、优先经验回放 | 三个种子原图 AoI 14.23–14.36 步，贪心 26.87 步。 |
| [DRL-eFresh](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-efresh/docs/reproduce.md) | 采集、回传到基站、绕障与循环 PPO | 改进版在扰动集交付 99.26%，有绕障的贪心在原图能效略高。 |
| [human_drone_SC](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-human-drone-sc/docs/reproduce.md) | 人机协同、充电、Cubic Map、FD-MAPPO | KAIST、NCSU 的局部执行调整后拦截约 42、13 次，采集 49.56%、31.02%。策略仍频繁提出不可行动作。 |
| [MADRL-PosVCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-madrl-posvcs/docs/reproduce.md) | 5 车、双层商场、两期指纹、约束 MAPPO、VIME | 128 局采集率 99.02%，两期均覆盖的点占 95.21%。使用路网先验。 |
| [DRL-SIM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-sim/docs/reproduce.md) | 10 车、社会关系、任务激励与贡献决策 | 1,024 局测试，IPPO 完成率 99.84%，原奖励提高车辆效用却降低发布方效用。 |

| 能源与多任务 | 场景与实现 | 复现实测与限制 |
|---|---|---|
| [DRL-EC3](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-ec3/docs/reproduce.md) | 双机、连续动作、优先回放 MADDPG | 64 张新图加入规则模仿后能效 2.6090，纯 MADDPG 约 2.591。 |
| [Edics](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-edics/docs/reproduce.md) | 上游与 EC3 代码相同，另做局部卷积和多步回报消融 | 单步 CNN 能效 2.60631，五步优先回放 2.58836。 |
| [e-Divert](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-e-divert/docs/reproduce.md) | 有限补能、三帧卷积记忆、MADDPG | 64 张新图平均采集 99.984%，与主动补能规则差异未确定。 |
| [jPPO-ConvNTM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-jppo-convntm/docs/reproduce.md) | 联合 PPO 和卷积外部记忆 | 64 张新图采集与存活均 100%，记忆重置对照未显示稳定差异。 |
| [DRL-CEWS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-cews/docs/reproduce.md) | 稀疏奖励、位置嵌入好奇心 | 缺原完整配置。按双机两站 100 点适配并保留单机数据对照。EMD 和无内在奖励的能效接近。 |
| [DRL-MTVCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-mtvcs/docs/reproduce.md) | 20 个任务、V-trace、PopArt、迁移与补能 | 初次跨图迁移不及单任务。加入返航和停留控制后，在新采样的 4 张留出任务上能效 0.12855，同规则无网络 0.11630。 |
| [DRL-DisasterVC](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-disastervc/docs/reproduce.md) | 多头关系注意力、重复回放、目标网络、像素控制 | **缺公开 DisasterSim**。用 KAIST 点和合成楼体验证算法。已知布局能效 10.711，新楼体 3.334，跨楼体不及 IMPALA。 |

| 辅助预测 | 任务与数据 | 复现实测与限制 |
|---|---|---|
| [AttConvLSTM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-attconvlstm/docs/reproduce.md) | 4 帧输入、5 步流入流出预测，替换为旧金山和 KAIST 轨迹 | 校准后旧金山 RMSE 0.431、KAIST 0.092。线性校准对照略好。 |
| [Time-Aware-Location-Prediction](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-time-aware-location-prediction/docs/reproduce.md) | 按查询时间预测区域与下一地点，使用上游支持的 [Gowalla](https://snap.stanford.edu/data/loc-gowalla.html) | 测试 15,576 个查询，首选命中 22.39%，前五命中 37.14%。允许使用过去的签到。 |
| [SIMS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-sims/docs/reproduce.md) | Ciao 商品评分类别预测，序列记忆与社交自编码 | 53,010 条测试评论，三种子平均 MRR 共评关系 0.59778、个人历史 0.59828。没有稳定的社交增益，不能直接推断地理位置。 |

### 从独立快照复核

```bash
# 在 jax 分支执行。先构建通用 CPU 镜像
./mcs-docker build
scripts/check_branches.sh jax-hi-madrl
# 全部分支按顺序检查
scripts/check_branches.sh all
```

[脚本](scripts/check_branches.sh)按[固定提交清单](scripts/branches.tsv)用 Git 和 tar 将每个实验解包到 `runs/branch-checks/` 下独立的新目录，保持当前分支及文件不变。每个目录可用于进一步执行其中的 `docs/reproduce.md`。脚本执行该任务的专用测试和随附基座的发布校验。涉及外部输入的测试会联网下载固定文件。完整评测和从零训练应按各分支的说明运行。重复核查会保留多份快照，可使用 `CHECK_ROOT` 指定其他数据盘路径。

另有两个项目未纳入训练清单。[Cadre](https://github.com/BIT-MCS/Cadre) 面向 CARLA 视觉驾驶，依赖独立模拟器与感知模型，未用路网质点控制代替驾驶测试。[U21A20519](https://github.com/BIT-MCS/U21A20519) 是成果展示网站。预测分支单独评测，未把它们的预测引入主线策略或合并统计成绩。
