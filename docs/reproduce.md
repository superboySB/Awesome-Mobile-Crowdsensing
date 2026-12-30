# DRL-freshMCS · 多天线移动采集与循环 IQN

[任务首页](../README.md) · [实测离线回放](../showcase/replay.html) · [逐步记录](../showcase/trace.json)

## 两步回报的终止处理与起点外推

旧版按 12 步切片，只更新前 10 步。最后两个转移不会成为训练目标。新版按 10 个学习时隙选择片段起点，另读最多 2 步用于自举，到达终局即屏蔽多余的第二步奖励和目标网络值。分位数目标和值估计各用 8 个等宽区间独立抽样，保证低分位和高分位都参与更新。训练加入 `−0.015 × (时隙末平均年龄 − 15)`，对持续积压施加额外代价。该常数在固定长度内只平移回报。测试仍用原始平均年龄，含重置帧。

```bash
./mcs-docker build
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m fresh fit --rounds 4000 --seed 73 \
  --age-cost 0.015 --out runs/terminal
BACKEND=gpu GPU=0 ./mcs-docker -m fresh test \
  --checkpoint runs/terminal/best.npz --out runs/eval-terminal
./mcs-docker -m fresh test --checkpoint runs/terminal/best.npz \
  --out runs/eval-terminal-cpu --replay
./mcs-docker -m fresh test --checkpoint experiments/fresh/iqn/73/best.npz --out runs/previous-cpu
./mcs-docker -m fresh.ring runs/terminal/best.npz runs/outer
./replay-task
./mcs-docker -m mcs.verify --infer
```

训练使用 RTX PRO 5000，4,000 轮 × 32 个并行世界 × 250 步，共 3,200 万团队步。保持固定训练种子 73、32 局验证种子 90213、按每 25 轮最小验证 AoI 选权重。复测发布的模型时改用 `experiments/fresh/terminal/best.npz`。图中传输连线记录每机实际收到的包。同一传感器被两架机同时解码只记一次更新。橙色标记距上次更新超过 30 步的点，只作诊断。验证器逐步用链路重建 256 个信息年龄和耗电统计。

**同场景的起点重采样不能代表未知起点。** 原协议每架机从中心 ±2 格起飞，两机联合有 625 种位置。按真实训练的分键规则[枚举起点](../fresh/ring.py)，本次训练已见过全部 625 种，包括中心。验证的 32 组中 31 组不同，测试的 128 组中 114 组不同，和验证相交 5 组。保留原有口径作数值对照，另将每架飞机限定在距离中心 3 或 4 格的切比雪夫环上，用悬停合法掩码剔除障碍，种子 84124 无放回抽 128 个联合起点。新旧模型和基线共享各组位置。这里只检验起点变化，地图和传感器没有变化。

### 配对实测

对照使用相同地图、256 个点、各机 10 根天线和 5 Mbit 数据包。以下各项都在 CPU 上复算。外圈的每机能耗与平均信息年龄分别按同一批 128 局取均值。

|策略|中心 AoI|中心附近 128 局 AoI|外圈 128 局 AoI|外圈每机 kJ|
|---|---:|---:|---:|---:|
|合法随机|43.421|51.531|53.298|970.02|
|贪心|26.872|22.590|21.579|997.94|
|[旧 IQN 73](../experiments/fresh/previous-cpu/summary.json)|14.058|14.290|14.305|1,000.99|
|[新 IQN 73](../experiments/fresh/terminal-cpu/summary.json)|13.957|14.069|14.128|1,008.18|

[验证曲线](../experiments/fresh/terminal/validation.csv)在第 2,600 轮达到 14.086，第 4,000 轮回升至 14.166。回放和全部评测均采用第 2,600 轮的[权重](../experiments/fresh/terminal/best.npz)。新策略在中心附近 128 局里有 112 局平均年龄低于旧模型。在[未见起点](../experiments/fresh/outer/starts.csv)上，新减旧的[配对差和标准误](../experiments/fresh/outer/summary.json)为 −0.177 ± 0.026 步，代价是每机平均多用 7.19 kJ。外圈每步收到更新的点位比例从 5.42% 降到 5.23%。频繁更新同一批点能提高收包率，不能保证照顾到长期积压的点。误差只反映同一模型在不同起点上的变化。改变了训练预算和多处算法，单个种子的结果不能单独归因于其中一项。

[GPU 评测](../experiments/fresh/eval-terminal/summary.json)的原图均值也为 13.957，中心附近 128 局为 14.117，和 CPU 略有差别。对动作价值接近的命令，微小的浮点差异可改变后续飞行轨迹。

下文是旧版的 1,500 轮实验记录。最新版本在相同结构上改动了分位抽样和末端处理。它能直接读取旧权重，使用 `--legacy-update` 可恢复旧版的片段采样和无分层的随机分位数。

## 原始重建与对照

复现 [BIT-MCS/DRL-freshMCS 的 RealAoI-v0](https://github.com/BIT-MCS/DRL-freshMCS/tree/6101d6e76c0b33c7c53e22585e9a53f55939c969/mimo_aoi_envs/real_aoi)。两架无人机从同一中心起飞，在障碍物之间移动。飞行越远，悬停接收的时间越少。机载多天线可以同时接收多个传感器的状态包，复用用户越多，每个用户可用的阵列增益越小。目标是控制整局信息年龄和能耗。


## 复算

已提交上游 MIT 授权的 [256 点数据](../fresh/poi.csv) 与 [许可](../fresh/BIT-MCS-LICENSE)。CSV 来源为 `poi_distribution.py` 中的 `PoI_256`，保留原始顺序。运行不需要下载数据。

```bash
./mcs-docker build
./mcs-docker -m pytest -q -p no:cacheprovider tests_fresh
./mcs-docker -m fresh test --checkpoint experiments/fresh/iqn/31/best.npz --out runs/fresh/test --replay
```

运行后在浏览器中打开 `runs/fresh/test/replay.html`。地图为本地 1600 × 1600 米平面，没有 GPS 坐标。如需并排比较策略，附加 `--compare` 可写出 `comparison.html`。该附加页面中，剩余电量图按 1300 kJ 参照值折算，只供展示，不用于终止。30 步超阈率为额外诊断，该任务无应急请求。原始测试字段顺序为含初始帧的平均 AoI、每机累计 kJ、成功更新的人时隙比例、两机总碰撞数。每个测试同时记录原始中心起飞与 128 个随机起点，见 [结果目录](../experiments/fresh/report/31)。

## 从零训练

```bash
export BACKEND=gpu GPU=0
./mcs-docker build
for s in 31 73 211; do
  ./mcs-docker -m fresh fit --legacy-update --seed "$s" --out "runs/iqn/$s"
  ./mcs-docker -m fresh test --checkpoint "runs/iqn/$s/best.npz" --out "runs/report/$s"
done
for m in 6 14; do
  ./mcs-docker -m fresh test --checkpoint runs/iqn/31/best.npz --antennas "$m" --out "runs/report/antenna$m"
done
```

每个种子 1500 轮，每轮 32 个并行世界各 250 步，共 1200 万个团队时隙。每 25 轮用固定种子 90213 的 32 局选最低平均 AoI，测试种子 84123。起点在中心附近的 5×5 格中独立采样，测试与训练使用同一张地图，本次训练覆盖所有这些起点。模型以 NPZ 形式存储，配置含哈希和耗时。可用 `--packet` 修改包大小，`--count` 截取点集，`--uavs` 改机数。

| 策略与训练种子 | 原始中心 AoI ↓ | 随机起点 AoI ↓ |
|---|---:|---:|
| 合法随机 | 43.42 | 51.53 |
| 单机即时收益贪心 | 26.87 | 22.59 |
| IQN 31 | 14.36 | 14.31 |
| IQN 73 | 14.23 | 14.26 |
| IQN 211 | 14.35 | 14.44 |

种子 31 原图每机消耗 1006.28 kJ，贪心 997.29 kJ，无人机起点重合时贪心常重复接收同一组用户。随机起点上，保持模型不变，将天线数从 10 改为 [6](../experiments/fresh/report/antenna6/summary.json) 或 [14](../experiments/fresh/report/antenna14/summary.json)，IQN 的平均 AoI 分别为 22.64、11.76 步。数字来自 RTX 4070 Ti SUPER 上的 JAX 实验，CPU 浮点临界处可能选中其他动作。

## 实现和差异

- [仿真](../fresh/task.py) 保留 16×16 区域、17 组障碍、每格 100 米、每步 20 秒、速度 25 m/s 和 130 米机高。原包装器每轴 11 个等距命令，新版在每架机上联合评分 121 个二维命令。把可达位置编码为 40×40 格，在线段的 101 个位置检查障碍，使用整数采样消除浮点累积越界。执行非法命令时留在原地、耗去整步飞行能量且不能接收。策略先屏蔽这类命令。
- 同步接收 K 个用户时 MRC 单用户增益为 M，多用户 ZF 为 M−K。包为 5 Mbit，带宽 0.1 MHz，增益参考值 −60 dB，噪声 −104 dBm，传感器功率 0.01 W。按距离排序，检验第 K 近的传感器能否在悬停期间传完。更大的 K 会降低增益，因此只需找可行的最大 K。单元测试与上游逐 K 搜索比较。跨机重复包只重置一次，状态年龄归 1，其余加 1。保留原奖励的相邻时隙平均 AoI 差与默认零能耗系数，按整局平均值选模。
- [循环 IQN](../fresh/iqn.py) 将全局年龄场、邻近队友、可收包量、能耗和机体方向编码为动作网格。在网格上做 3×3 卷积，以共享 LSTM 汇总队伍历史。余弦分位数嵌入和 dueling 价值头结合，用 Double Q、两步目标和分位数 Huber 损失更新。每个采样者有独立的 ε，回放按绝对分位误差设置优先级并修正采样权重。每轮 32 个小批次，各 32 条序列，10 个训练时隙加两步自举。验证对 64 个固定中点分位数求期望。
- 相对[公开配置](https://github.com/BIT-MCS/DRL-freshMCS/blob/6101d6e76c0b33c7c53e22585e9a53f55939c969/configs/realAoI_iqn_lstm.json)，将 80×80 栅格卷积、512 维循环层和按轴分支替换为上面的动作网格和 16 维循环状态。训练用 8 个随机分位数、4096 条回放序列、软更新目标网络。优先回放属于本分支增加的实验，原 JSON 使用普通 replay。预算低于其一亿步设置，未声称复现论文表格。
