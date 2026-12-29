# DRL-freshMCS · 多天线移动采集与循环 IQN

复现 [BIT-MCS/DRL-freshMCS 的 RealAoI-v0](https://github.com/BIT-MCS/DRL-freshMCS/tree/6101d6e76c0b33c7c53e22585e9a53f55939c969/mimo_aoi_envs/real_aoi)。两架无人机从同一中心起飞，在障碍物之间移动。飞行越远，悬停接收的时间越少。机载多天线可以同时接收多个传感器的状态包，复用用户越多，每个用户可用的阵列增益越小。目标是控制整局信息年龄和能耗。

![RealAoI 的 IQN 和贪心配对轨迹](../experiments/fresh/report/31/replay.svg)

## 复算

已提交上游 MIT 授权的 [256 点数据](../fresh/poi.csv) 与 [许可](../fresh/BIT-MCS-LICENSE)。CSV 来源为 `poi_distribution.py` 中的 `PoI_256`，保留原始顺序。运行不需要下载数据。

```bash
./mcs-docker build
./mcs-docker -m pytest -q -p no:cacheprovider tests_fresh
./mcs-docker -m fresh test --checkpoint experiments/fresh/iqn/31/best.npz --out runs/fresh/test --replay
```

在浏览器中打开 [已保存回放](../experiments/fresh/report/31/replay.html) 或 `runs/fresh/test/replay.html`。地图为本地 1600 × 1600 米平面，没有 GPS 坐标。复用基座回放时，剩余电量图按 1300 kJ 参照值折算，只供展示，不用于终止。30 步超阈率为额外诊断，该任务无应急请求。原始测试字段顺序为含初始帧的平均 AoI、每机累计 kJ、成功更新的人时隙比例、两机总碰撞数。每个测试同时记录原始中心起飞与 128 个随机起点，见 [结果目录](../experiments/fresh/report/31)。

## 从零训练

```bash
export BACKEND=gpu GPU=0
./mcs-docker build
for s in 31 73 211; do
  ./mcs-docker -m fresh fit --seed "$s" --out "runs/iqn/$s"
  ./mcs-docker -m fresh test --checkpoint "runs/iqn/$s/best.npz" --out "runs/report/$s"
done
for m in 6 14; do
  ./mcs-docker -m fresh test --checkpoint runs/iqn/31/best.npz --antennas "$m" --out "runs/report/antenna$m"
done
```

每个种子 1500 轮，每轮 32 个并行世界各 250 步，共 1200 万个团队时隙。每 25 轮用固定种子 90213 的 32 局选最低平均 AoI，测试种子 84123。起点在中心附近的 5×5 格中独立采样，测试与训练使用同一张地图，抽中相同起点是可能的。模型以 NPZ 形式存储，配置含哈希和耗时。可用 `--packet` 修改包大小，`--count` 截取点集，`--uavs` 改机数。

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
