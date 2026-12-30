# e-Divert · 双机调度与五站有限补能

> 这里保留首轮实验、原始任务与上游差异。当前长训权重、配对复测与逐步回放见[本分支首页](../README.md)。

复现对象为 [e-Divert](https://ieeexplore.ieee.org/abstract/document/8821415) 的 [BIT-MCS 公开训练入口](https://github.com/BIT-MCS/e-Divert/blob/5259a57948178f0dfe6021c166f479fcb36abe18/experiments/train.py) 和 [data_collection4](https://github.com/BIT-MCS/e-Divert/blob/5259a57948178f0dfe6021c166f479fcb36abe18/experiments/crazy_env/data_collection4.py)。本分支继承 [DRL-EC³](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax-drl-ec3/docs/reproduce.md) 的 MADDPG 和配对评估工具，独立实现了充电站、低电量行为、三帧 CNN-LSTM 策略与完整轨迹回放。下文指标来自本分支重训。

![充电调度、验证过程与能效](../experiments/divert/eval/overview.svg)

## 复测仓库内权重

在仓库根目录运行。宿主只需已有 Docker 与 Git。运行时容器断网，输出写入 runs 目录。默认 CPU 评估，浮点舍入在临界距离上可能改变 GPU 的后续轨迹。

```sh
git switch jax-e-divert
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_divert.py tests_jax/test_ec3.py
./mcs-docker -m mcs.divert evaluate --run experiments/divert --out runs/divert-check
```

浏览器打开 `runs/divert-check/replay.html`，可并排选择方法，核查电量、各站库存、剩余数据和飞行路线。也可直接下载仓内[离线回放](../experiments/divert/eval/replay.html)、[逐局数据](../experiments/divert/eval/episodes.csv)与[汇总及配对差异](../experiments/divert/eval/summary.json)。载入前会校验每个模型的 SHA-256 和两组训练超参数。

## 从零训练

需要已有 NVIDIA 容器支持。若仅有 CPU 可去掉 BACKEND 与 GPU 参数。两次训练分别生成 [full](../experiments/divert/full/) 和 [repeat](../experiments/divert/repeat/) 格式的配置、验证日志和用于推理的最佳参数。使用新目录可防止覆盖。快速冒烟测试可分别追加 `--rounds 2`。

```sh
BACKEND=gpu ./mcs-docker build
BACKEND=gpu GPU=0 ./mcs-docker -m mcs.divert train --run runs/divert --variant full
BACKEND=gpu GPU=0 ./mcs-docker -m mcs.divert train --run runs/divert --variant repeat
./mcs-docker -m mcs.divert evaluate --run runs/divert --out runs/divert-eval
```

- 两组均用种子 23，每轮 16 个并行世界，每局 500 步，400 轮共 320 万个联合时隙。每轮第一局固定原图，其余从 10000–10255 的地图池随机抽取。新地图均在无障碍格内重抽全部 256 个点及其数据量，保持充电站和地形不变。
- 每 10 轮在 20000–20063 号新图上按 `能效 + 0.15 × 采集率 + 0.01 × 存活率` 选模。先前 240 轮、模仿权重 0.4 的试验在 50000–50063 上平均能效约 0.2548，低于规则的 0.2576。增加训练轮次与规则监督权重至 2 后，表格改用另外 64 张图，种子为 51000–51063。旧试验可追加 `--rounds 240 --imitation 0.4` 重训。
- 策略每机独立。每个时隙输入 20 项当前几何、能量、库存、数据特征以及 5×5 局部三通道图。3×3 卷积输出 8 通道，再与向量拼接，通过 16 单元 LSTM 和两层 64 单元网络输出连续油门与横向修正。full 依次读入两个历史帧和当前帧，开局用初帧补齐。repeat 在同一位置重复当前帧三次，接受同样的训练。
- 每机一个 96×96 集中式 critic，输入两机当前向量和动作。折扣 0.95，5 步回报在局末截断。每轮更新 48 个批次，每批 128 条。按两机最大绝对 TD 误差做优先回放，容量为 16000 个联合转移。更新时按采样概率校正 critic 损失。目标网络软更新系数 0.01。使用 JAX 的 vmap 和 scan 并行推演与更新，复用主线的优化器、梯度剪裁与权重存储。
- 各非随机方法均用公开地图做引导，两机按东西半区分工，优先服务范围内未采完的点，再按栅格路径和距离选点。充电圈内的点可从圈外服务，选取可达的备选停靠点。主动补能时，电量低于 14 绕行最近的有库存站，进站后补到至少 40 或耗尽该站库存。运动安全检查失败先尝试直行，再悬停。规则控制器采用距离调速和圈内悬停，同时为策略提供均方模仿损失。充电决策由规则控制，网络负责运动参数。共享全局地图提供剩余数据和库存，不能据此推断纯局部通信部署下的性能。

## 环境与差异

[原图数据](../mcs/divert/poi.csv)来自上游常量，保留 [MIT 许可](../mcs/divert/LICENSE)。16×16 地图有 17 个障碍矩形。两机从 (8, 8) 起飞，容量各 50，五站初始库存各 50。移动上限为 1，检查落点及路径 1/4、1/3、1/2、2/3、3/4 处，碰撞原地停留。每步按尝试距离的 0.1 倍付费。充电与感知半径均为 1.1。进入任一充电圈自动补能至多 10，即使库存耗尽也暂停采集。同一站或同一点的竞争按机号处理。正常采集每次取初始数据量的五分之一，按实际采集量支付能量。

奖励同时考虑访问次数的 Jain 公平性、采集与充电的单位移动及作业收益、移动空耗、低于 10 的电量和碰撞，单机裁剪至 [−2, 2]。报告的能效为 `采集率 × Jain(逐点已采数据量) × 50 / 两机累计消耗`。因此满采时公平性仍受初始数据量分布影响。补能量与实际消耗分开报告，防止把充电误算成节能。

| 上游机制或问题 | 本分支处理 |
| --- | --- |
| TensorFlow 1.x 多 worker，80×80 图像和时序网络 | 在一个设备上批量仿真。使用局部图、特征向量和三帧 LSTM。权重不能与旧网络互换。 |
| 原始浮点减法可能多采。电量不足时先扣除全部点数据，再按电量限制收益。 | 用五份数据计数，不足时按实际支付比例扣除。足额支付时显式扣整份，避免 GPU 近似除法留下极小余量引发重复服务。 |
| 充电站库存以低精度记录，原图第 73 个点横坐标经 float16 舍入到 16。 | 保留该点及原始感知距离，航点收进合法区域，库存改用 float32。 |
| 源环境持续返回 done=False，训练入口以步数换局。 | 固定在第 500 步停止，回报和三帧历史均不跨局。 |

回归测试使用[上游五步记录](../tests_jax/divert_source.json)，位置、碰撞和访问数相符，单步奖励绝对误差小于 0.0001，电量误差小于 0.001，库存因精度差异容许 0.013。若需重新导出，请把环境变量 `DIVERT_SOURCE` 设为上文固定提交的上游本地目录绝对路径。脚本直接运行其 Env 和 MapM，使用 Gymnasium 的 Box、数值相同的绘图常量并跳过未调用的 cv2 界面。常规训练和评估不需要原仓库。

```sh
docker build -f docker/Dockerfile.rllib -t mcs-jax:rllib .
mkdir -p runs
docker run --rm --read-only --tmpfs /tmp:size=512m --network none \
  --user "$(id -u):$(id -g)" -v "$PWD:/work:ro" -v "$PWD/runs:/work/runs" \
  -v "$DIVERT_SOURCE:/reference:ro" -w /work --entrypoint python mcs-jax:rllib -m mcs.divert.reference
diff -u tests_jax/divert_source.json runs/charging.json
```

## 结果和适用范围

两组在共享的 RTX 4070 Ti SUPER 容器上完成，JAX 0.12.0.1。full 约 87 秒，选中第 310 轮。repeat 约 100 秒，选中第 180 轮。时间含编译和验证。固定原图每个确定性控制器只执行一局，随机策略取 64 局均值。其余列是 64 张配对新图的均值。顺路补能仅在偶遇充电站时补充，主动补能规则会在低电量时绕行。

| 控制器 | 原图能效 | 新图采集率 | 新图能效 | 新图消耗 | 新图补能 | 终局存活率 | 累计奖励 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机 | 0.09252 | 57.929% | 0.08935 | 146.96 | 119.94 | 96.88% | −153.32 |
| 顺路补能 | 0.25244 | 96.069% | 0.25098 | 137.60 | 86.20 | 80.47% | 1309.25 |
| 主动补能规则 | 0.25189 | 99.711% | 0.25938 | 143.52 | 119.85 | 100% | 1371.22 |
| 未训练网络 | 0.24882 | 99.934% | 0.25422 | 147.04 | 123.40 | 100% | 965.78 |
| 当前帧重复 | 0.25031 | 99.965% | 0.25968 | 144.07 | 118.32 | 100% | 1312.51 |
| 三帧 CNN-LSTM | 0.25282 | 99.984% | 0.25986 | 144.01 | 121.54 | 100% | 1343.56 |

三帧模型对比未训练网络能效平均提高 0.00563，胜 63/64，按地图配对重采样一万次所得 95% 区间为 [0.00495, 0.00633]。相对顺路补能的差为 0.00887，区间 [0.00520, 0.01286]，同时存活率更高。主动补能规则获得更高累计奖励。三帧模型相对它的能效差为 0.00048，区间 [−0.00013, 0.00117]，相对当前帧重复的差为 0.00017，区间 [−0.00028, 0.00065]。后两项不足以证明优势。这些区间只覆盖地图变化。要判断时序模块的收益，还需多次训练、更多地形和不同的充电站布局。
