# h/i-MADRL · 双机双车在真实校园路网协同采集

[任务首页](../README.md) · [实测离线回放](../showcase/replay.html) · [逐步记录](../showcase/trace.json)

## 从能效增量学习空地协作

```bash
./mcs-docker build
./hi-fetch
BACKEND=gpu ./mcs-docker build
export BACKEND=gpu GPU=0
for city in NCSU purdue; do
  ./mcs-docker -m hi train --city "$city" --updates 2400 \
    --team-gain 0.025 --out "runs/$city/gain"
  for group in static moving; do
    opts=()
    if [[ $group == moving ]]; then opts+=(--moving); fi
    ./mcs-docker -m hi test --city "$city" "${opts[@]}" --out "runs/$city/$group" \
      --policies "full=experiments/hi/$city/full/best.npz" "gain=runs/$city/gain/best.npz"
    ./mcs-docker -m hi.view "runs/$city/$group"
  done
done
unset BACKEND GPU
./replay-task
./mcs-docker -m mcs.verify --infer
```

复测发布权重时跳过训练，将 `gain=runs/$city/gain/best.npz` 换成 `gain=experiments/hi/$city/gain/best.npz`。训练和批量测试使用 RTX PRO 5000。两张地图各训练 2,400 轮，每轮 64 局 × 100 步，合计新增 3,072 万团队时隙。训练仍只见固定需求点。共享同一组 128 个扰动初始数据量做配对评测，`full` 是已发布的 1,000 轮 h-CoPO + i-EOI，`gain` 是本次长训。两个方法都在同一次测试中推理。下表是平均能效，越大越好。

|场景|贪心|原完整模型|增量模型|增量减原模型 ± 配对标准误|增量模型采集率|
|---|---:|---:|---:|---:|---:|
|[NCSU 固定](../experiments/hi/NCSU/gain/static/results.json)|4.82|8.34|8.28|−0.058 ± 0.023|84.56%|
|[NCSU 移动](../experiments/hi/NCSU/gain/moving/results.json)|5.74|6.08|8.22|+2.139 ± 0.113|95.59%|
|[Purdue 固定](../experiments/hi/purdue/gain/static/results.json)|5.90|10.41|11.67|+1.258 ± 0.021|93.96%|
|[Purdue 移动](../experiments/hi/purdue/gain/moving/results.json)|8.02|12.26|10.33|−1.930 ± 0.019|95.71%|

增量模型提高了 NCSU 的移动用户能效和 Purdue 的固定点能效，在另两种场景落后于原模型。未按测试集切换两个模型。每城一个训练种子，配对标准误只反映初始数据量的随机变化。用 Bash 运行 `./mcs-docker -m hi.paired experiments/hi/{NCSU,purdue}/gain/{static,moving}` 即可核对差值和标准误。

原任务奖励以各机各车链路信用为主。训练新增 `0.025 × (U[t+1] − U[t])`，其中 U 是以当前成功率、公平性、累计失败次数计算的团队能效，分母在累计实际耗电上加未完成时隙的悬停电量。该项只用于训练。U 在空载初始状态是 0，末时隙等于任务的真实团队能效，因此未打折的增量求和有明确物理意义。实际 PPO 保持折扣 0.97。验证选模和测试仍使用原始指标。

[训练与采样](../hi/ppo.py)的另一改动针对 GPU 上 Beta 采样的循环等待。最先用原生随机采样时，NCSU 到 25 轮耗时 131.5 秒，留下[中断记录](../experiments/hi/NCSU/gain/rejection-sampler.csv)。新版在两参数均大于 1 时并行产生 12 个 Marsaglia–Tsang Gamma 候选，取首个接受值，两组独立 Gamma 的比值给出 Beta。若 12 次均拒绝会触发非有限值检查。测试核对了样本均值及方差。随机数消耗顺序变化，不能把前后差值只归因于奖励。两个训练预算也不同。

`./replay-task` 使用 CPU 读取 NCSU 的 `gain` 权重，按原始 100 点需求、种子 9832 逐步推理。蓝紫色为无人机，橙红色为车辆，深色虚线为中继分配，彩色短虚线为成功采集。每帧 `links` 三元组是设备、采集点和成功量。校验器核对各点和各设备的数据守恒、轨迹起止节点、坐标换算、能效模型哈希与网页内容。未提交原始移动用户 CSV。运行上面的 `--moving` 与 `hi.view` 可离线查看真实移动实验。旧版评测归档没有逐点上传事件时只画中继分配，重新执行 `hi test` 可获得完整事件。

回放保留原始米制轴序 `[向南, 向东]` 的 `pos` 和车道折线 `paths`，也给出 WGS84 `[经度, 纬度]` 的 `lonlat` 和 `routes_lonlat`。图层里的道路来自策略使用的有向 GraphML，路径重建按长度做 Dijkstra 搜索并核对上游距离表。每一步的通信和采集只按仿真终点计算。缩放、拖动以及切换参考底图均不影响这些数据。

同一个 NCSU 固定点场景、种子 9832、相同权重下，[CPU 单局回放](../showcase/trace.json)的能效为 8.190，采集率为 84.32%。[GPU 批量评测](../experiments/hi/NCSU/gain/static/results.json)中 `gain.original` 的能效为 8.380，采集率为 85.18%。录屏和评测各自执行推理。跨设备和批次的浮点差异可能改变离散路口选择并影响后续轨迹。

## 中继带宽敏感性

[上游配置](https://github.com/BIT-MCS/hi-MADRL/blob/dc07fcf6691cec271c7db9b0311433de70756a22/source_code/src/config/base_config.py#L39-L52)默认关闭 `is_uav_competitive`。[服务循环](https://github.com/BIT-MCS/hi-MADRL/blob/dc07fcf6691cec271c7db9b0311433de70756a22/source_code/src/envs/roadmap_env/BaseRoadmapEnv.py#L440-L524)按无人机枚举中继车，循环内处理无人机转发和车辆直收。因此两机选同一辆车时，该车的地面直收也会执行两轮。设每辆车有 3 个 20 MHz 子信道，本节用同一份已训练策略测试这一限制对结果的影响。上面的主评测、训练与发布录屏保留原协议。

|[协议](../hi/world.py)|车辆分配|每对机车的子信道|单车最大分配带宽|
|---|---|---|---:|
|`legacy` 默认|各机独立选最近车辆|3 × 20 MHz|120 MHz|
|`shared` 上游竞争开关|仍各选最近车辆|共用同一车时 3 × 10 MHz，其他情况 3 × 20 MHz|60 MHz|
|`exclusive` 新增互斥|在两种一一匹配中选空车斜距之和最小的方案，同分时按车号顺序分配|3 × 20 MHz|60 MHz|

`shared` 按[原容量公式](https://github.com/BIT-MCS/hi-MADRL/blob/dc07fcf6691cec271c7db9b0311433de70756a22/source_code/src/envs/noma_env/noma_utils.py#L46-L95)同步调整地空、空车、地面三条链路。子信道从 20 MHz 缩到 10 MHz 时，噪声功率跟随带宽从 10⁻¹² W 变成 5 × 10⁻¹³ W，再计算 SINR 与速率。沿用每时隙按一次容量数值扣量的规则，移动和能耗按 10 秒计算。互斥只约束中继车，不限制同一采集点被两辆车访问。各成功请求按原顺序扣减剩余队列。跨车同频干扰、切换开销和射频耗电没有额外建模。

### 对照回放第一步

在[发布回放](../showcase/trace.json)的 100 个时隙中，两机 80 次选同一辆车，77 个时隙有单车超过三笔成功直收。下表取[原始需求单局](../experiments/hi/relay/NCSU/static/results.json)的 `original.*.step1`，车辆索引 0、1 对应回放设备 2、3。第一步两车在同一位置，地面端均按点 14、17、92 的顺序直收。

|协议|两机选定的车辆索引|两辆车分配的 MHz|点 14 的地面直收量|整局能效|
|---|---|---|---|---:|
|原协议|0、0|120、0|设备 2 两次各 190.55 Mbit|8.190|
|均分|0、0|60、0|设备 2 两次各 105.27 Mbit|3.999|
|互斥|0、1|60、60|设备 2 和 3 各 190.55 Mbit|7.151|

### 两校配对复测

使用 Docker CPU 和各校已发布的 `gain/best.npz`，没有重训或重选权重。每个场景先以种子 9832 跑一次原始需求，再以种子 9833 拆出 128 个键，令每点初始数据量独立变化 ±20%。对每个键按相同起点、用户位置序列和初始需求分别运行三种协议。每步根据变化后的队列和状态重新决策，因此后续路径可能分叉。表中仅汇总 128 组扰动样本，单元格为平均采集率与平均能效。Δ 是逐局能效减去原协议后的均值，± 为差值的样本标准差除以 √128，仅反映需求扰动。胜局计严格大于原协议的次数。

|场景与明细|原协议|均分|均分 Δ ± 标准误，胜局|互斥|互斥 Δ ± 标准误，胜局|
|---|---:|---:|---:|---:|---:|
|[NCSU 固定](../experiments/hi/relay/NCSU/static/results.json) · [CSV](../experiments/hi/relay/NCSU/static/episodes.csv)|84.61% / 8.284|57.12% / 4.444|−3.841 ± 0.022，0|79.29% / 7.288|−0.996 ± 0.018，0|
|[NCSU 移动](../experiments/hi/relay/NCSU/moving/results.json) · [CSV](../experiments/hi/relay/NCSU/moving/episodes.csv)|95.84% / 8.282|91.47% / 8.509|+0.227 ± 0.122，72|92.70% / 7.610|−0.672 ± 0.099，34|
|[Purdue 固定](../experiments/hi/relay/purdue/static/results.json) · [CSV](../experiments/hi/relay/purdue/static/episodes.csv)|93.93% / 11.698|65.41% / 6.318|−5.380 ± 0.029，0|93.05% / 11.452|−0.245 ± 0.019，13|
|[Purdue 移动](../experiments/hi/relay/purdue/moving/results.json) · [CSV](../experiments/hi/relay/purdue/moving/episodes.csv)|95.63% / 10.307|94.73% / 10.223|−0.084 ± 0.025，38|95.73% / 10.347|+0.041 ± 0.020，75|

固定点场景对带宽限制很敏感。均分在两校各 128 局中均未胜出，互斥能减少采集损失。移动场景的结果不一致。NCSU 移动用户在均分时平均采集率下降 4.38 个百分点，但损失项从 0.210 降到 0.124，平均能效略升。损失项按失败尝试数除以 2,400 计算，清空队列后仍可能出现失败尝试，不能解读成实际丢失的数据比例。

### 用 CPU 重建本节结果

在仓库根目录用 Bash 运行。各输出目录须为新目录。[配对脚本](../hi/sensitivity.py)校验模型哈希，按事件核查每点与每台设备的上传量，按实际飞行位移和有向路长独立复算耗电，并检查单车带宽和互斥条件。每个目录的 `results.json` 记录权重与逐局 CSV 的 SHA-256。CSV 的最后三列分别统计两机同车、单车超过三笔成功直收、单车分配超过 60 MHz 的时隙数。均分时允许六笔 10 MHz 直收。

```bash
export BACKEND=cpu
./mcs-docker build
./hi-fetch
for city in NCSU purdue; do
  for group in static moving; do
    opts=()
    if [[ $group == moving ]]; then opts+=(--moving); fi
    ./mcs-docker -m hi.sensitivity --city "$city" "${opts[@]}" \
      --out "runs/relay-check/$city/$group"
  done
done
./mcs-docker -m pytest -q -p no:cacheprovider tests_hi
./mcs-docker -m mcs.verify --infer
```

`hi train` 与 `hi test` 均可显式指定 `--relay-mode legacy|shared|exclusive`，默认不变。以下命令另存互斥实验的轨迹。在生成的 `runs/test-exclusive/replay.html` 里切换到 `gain` 即可查看。

```bash
BACKEND=cpu ./mcs-docker -m hi test --city NCSU --relay-mode exclusive \
  --policies gain=experiments/hi/NCSU/gain/best.npz --out runs/test-exclusive
BACKEND=cpu ./mcs-docker -m hi.view runs/test-exclusive
```

## 原始重建与对照

[上游快照](https://github.com/BIT-MCS/hi-MADRL/tree/dc07fcf6691cec271c7db9b0311433de70756a22)同时提供聚类点和移动用户。核对 `runs/pretrained_output_*/params.json` 与 `BaseRoadmapEnv._movement` 后，主实验采用各校固定的 100 个聚类点。移动用户作为额外的零样本迁移实验。采用 JAX 重新实现混合动作 PPO、i-EOI、h-CoPO、NOMA 中继和有向路网，训练 8 组各 640 万团队时隙。

## 从发布权重开始

```bash
git switch jax-hi-madrl
./mcs-docker build
./hi-fetch
./mcs-docker -m pytest -p no:cacheprovider -q tests_hi
for city in NCSU purdue; do
  models=()
  for group in full plain eoi copo; do
    models+=("$group=experiments/hi/$city/$group/best.npz")
  done
  ./mcs-docker -m hi test --city "$city" --out "runs/$city-check" --policies "${models[@]}"
  ./mcs-docker -m hi.view "runs/$city-check"
  ./mcs-docker -m hi test --city "$city" --moving --out "runs/$city-users" --policies "${models[@]}"
  ./mcs-docker -m hi.view "runs/$city-users"
done
```

`./hi-fetch` 在联网容器中从固定版本获取两城的 GraphML、网格 200 的最短距离表、聚类点和用户 CSV。下载及每次读取均校验 [SHA-256](../hi/assets.txt)。原始数据只写入 `runs/maps`，不需要 OSMnx 或 MovingPandas。道路 © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。上游项目未提供明确根许可证，使用者需确认数据使用条款。打开新生成的 `replay.html` 可以离线拖动、比较轨迹、中继关系与实际上传。车辆位置只在时隙末采样，回放按原始 GraphML 的有向最短路径和弯道几何连接。测试逐条核对了所有有限动作的重建路长。模拟和评估不需要网络。

## 从零训练

```bash
export BACKEND=gpu GPU=0
./mcs-docker build
for city in NCSU purdue; do
  ./mcs-docker -m hi train --city "$city" --out "runs/$city/full"
  ./mcs-docker -m hi train --city "$city" --out "runs/$city/plain" --no-eoi --no-copo
  ./mcs-docker -m hi train --city "$city" --out "runs/$city/eoi" --no-copo
  ./mcs-docker -m hi train --city "$city" --out "runs/$city/copo" --no-eoi
done
```

新一轮评测把上面的 `experiments/hi` 换成 `runs` 并使用未创建的输出目录。训练固定种子 31，1000 轮，64 个环境并行，每局 100 步。每轮洗牌后更新 3 遍共 12 个小批。每 25 轮在种子 7331 的 32 局验证集上按平均能效选权重，包括初始化。RTX PRO 5000 72GB 上训练并发布 GPU 评估。CPU 复算 NCSU 完整模型的扰动平均能效为 8.345。离散路口、近距离排序、Beta 采样和浮点差异可能改变后续轨迹。使用 `--worlds 4 --updates 2` 可冒烟测试。

## 如何核对

1. [数据](../hi/maps.py)按原坐标变换，将纬度方向映射到第一个轴。NCSU、Purdue 分别从 `drive` 和 `drive_service` 取得 148、60 个可选节点。每车从中心附近出发，在当前节点按路长排序的前 20 个目的地中采样，屏蔽不可达动作，含停留。公开源码默认 20，历史训练目录名出现 Act10，两种都可通过 `--actions` 指定。上游没有按车速上限截断路段，保留按真实路长除 10 秒计费的规则。车辆也使用原旋翼功耗公式，能量进入奖励和统计，未当作硬终止条件。所以极长跳转的高能耗是原基准约定，不宜推算实车续航。
2. [环境](../hi/world.py)中每架无人机高 50 m，每步最多飞 200 m。每点初始 2 Gbit。每机选择最近车辆作为中继，两端分别取最近的三个未清空点。每子信道 20 MHz，沿用公开实现的地空干扰、空车转发瓶颈、地面直传和 SINR ≥ 1 的条件。沿用每步直接扣减容量数值的口径。多机或多链路抢同一份数据时，按机号、信道、先空后地的顺序扣量。向量化前缀求和与独立 NumPy 标量核算做了对照。每机每车收益是成功量减失败尝试量占初始总量的比例，减去 0.5 倍能耗占比。
3. [策略](../hi/ppo.py)局部观测半径为短边的四分之一。将原实体列表压缩为方位需求、可见邻居、当前位置、能耗和历史吞吐，加入路线、可见目标方向与能耗先验。共享编码器配身份输入、无人机 Beta 方位残差与速度头、车辆离散候选评分器，分别估计自身、空中队友、地面队友和全局价值。EOI 分类器只看去掉显式身份的观测，给本人的分类概率乘 0.003 作内在奖励。所有训练信号放大 100 倍，GAE 折扣 0.97、λ 0.93，PPO 裁剪 0.2。
4. h-CoPO 每个体学习两个角度，按 `cos(φ) A自身 + sin(φ) [√2 cos(θ) A空 + sin(θ) A地]` 混合优势。用 Beta 分布参数与车辆评分层上的梯度内积对齐团队梯度，反传更新偏好角。这里用输出层投影近似原内外循环，邻居按角色分组，局部观测仍遮蔽远端位置。权重与 PyTorch 不互通。训练时保留聚类点位置，数据量按点独立均匀扰动 ±20%。测试固定初始点、原量运行一局，再用种子 9833 对每个方法运行相同的 128 组数据量。迁移测试改用真实移动轨迹前 101 帧，NCSU 33 人、Purdue 59 人，仍按每次环境更新读一帧，不改变路长和能耗口径。
5. 能效采用上游 `tools/post/walk_summary.py` 的第二项，即采集率 × Jain 公平 × (1 − 损失率) / 全队平均电量消耗占比。损失率沿用公开处理，失败链路计数除以 4 × 100 × 3 × 2。每局先算指标再求均值。各 NPZ 的 `test` 含每局结果，字段顺序见 [NAMES](../hi/__main__.py)。

## 实测结果

|平均能效|随机|引导贪心|未训练|PPO|只加 EOI|只加 h-CoPO|完整|
|---|---:|---:|---:|---:|---:|---:|---:|
|[NCSU 固定](../experiments/hi/NCSU/static/results.json)|0.34|4.81|5.14|5.61|7.11|6.45|8.34|
|[Purdue 固定](../experiments/hi/purdue/static/results.json)|0.88|5.90|7.39|7.39|7.39|10.87|10.40|
|[NCSU 移动](../experiments/hi/NCSU/moving/results.json)|0.52|5.74|6.71|5.39|5.59|6.01|6.08|
|[Purdue 移动](../experiments/hi/purdue/moving/results.json)|1.23|8.02|7.27|7.27|7.27|11.13|12.26|

完整模型在两个固定场景的扰动采集率分别为 84.89%、89.57%，原始数据量能效分别为 8.54、10.67。Purdue 的普通 PPO 和仅 EOI 组选中了第 0 轮，重复数字来自同一初始化。NCSU 移动场景中完整模型采集率 92.02%，但能耗较高，能效落后于未训练引导器。小规模迁移下清空大量队列后仍按旧规则选择三个槽位，会影响损失统计。每种方法只有一个训练种子，不能据此断言两种机制在任意环境都有叠加增益。
