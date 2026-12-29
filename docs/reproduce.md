# DRL-SIM · 社交激励与车辆群智感知

本分支复现 [BIT-MCS/DRL-SIM 公开简化代码](https://github.com/BIT-MCS/DRL-SIM/tree/da97faa607aebbd87ce544d3087139ed7e26c350) 的离散贡献博弈。对应论文为Yinuo Zhao 和 Chi Harold Liu的 [Social-Aware Incentive Mechanism for Vehicular Crowdsensing by Deep Reinforcement Learning](https://ieeexplore.ieee.org/document/9173810)。实验数字均来自这里的 JAX 实现。任务是车辆如何分配有限电量、在有社交收益时选择感知量。上游游戏没有地理位置、车道和无人机，回放按每辆车的实际贡献、报酬和电量展开。

![验证回报、平均余电与三项基线](../experiments/drl-sim/paired/results.svg)

**10 车、64 轮、1,024 局同任务序列测试。** 原目标的独立 PPO 将每车每轮效用从单轮最佳应对的 0.2242 提高到 0.8518，任务完成率从 61.40% 提高到 99.84%。发布方收益下降。额外训练的质量激励版兼顾两端，车辆效用 0.8585，发布方收益 17.567。它增加了训练轮数并改变了验证选模目标，不能把差异全部归因于奖励改动。

## 先复算提交的权重

在仓库根目录执行。只需 Docker。GPU 训练另需可用的 NVIDIA 容器运行时。镜像构建走锁定依赖，运行时断网，项目目录只读，输出统一写到 `runs/`。基础游戏不依赖外部数据或旧框架。

```bash
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_drl_sim.py
./mcs-docker -m drl_sim graph
./mcs-docker -m drl_sim graph --graph er --graph-seed 7 --mu 0.9
p=experiments/drl-sim
./mcs-docker -m drl_sim eval --run "$p/seed1" --out runs/sim/paired \
  --compare seed2="$p/seed2" seed3="$p/seed3" no_social="$p/none" \
            cooperative="$p/cooperative" quality="$p/quality"
./mcs-docker -m drl_sim eval --run "$p/er" --out runs/sim/er-paired
```

打开 `runs/sim/paired/replay.html`，切换策略或拖动轮次即可检查编号 0 的同一局。也可下载 [已生成的离线 HTML](../experiments/drl-sim/paired/replay.html)。[逐局 CSV](../experiments/drl-sim/paired/episodes.csv)、[平均电量曲线](../experiments/drl-sim/paired/energy.csv)、[每车与整体汇总](../experiments/drl-sim/paired/summary.json) 和 [E-R 场景](../experiments/drl-sim/er-paired/summary.json) 可独立核查。

## 从头长训

```bash
export BACKEND=gpu GPU=0
./mcs-docker build
p=runs/sim
for s in 1 2 3; do
  ./mcs-docker -m drl_sim train --seed "$s" --out "$p/seed$s"
done
./mcs-docker -m drl_sim train --graph none --out "$p/none"
./mcs-docker -m drl_sim train --graph er --mu 0.9 --graph-seed 7 --out "$p/er"
./mcs-docker -m drl_sim train --cooperation 0.5 --out "$p/cooperative"
./mcs-docker -m drl_sim train --quality-bonus 0.5 --updates 3000 --every 100 --out "$p/quality"
export BACKEND=cpu
./mcs-docker -m drl_sim eval --run "$p/seed1" --out "$p/from-scratch" \
  --compare seed2="$p/seed2" seed3="$p/seed3" no_social="$p/none" \
            cooperative="$p/cooperative" quality="$p/quality"
./mcs-docker -m drl_sim eval --run "$p/er" --out "$p/er-from-scratch"
```

CPU 训练时将首行改为 `export BACKEND=cpu`。训练目录需全新。中途实验可先用 `--until` 停在指定更新，再以相同参数添加 `--resume`。例如以下短跑会保留 Adam 状态和更新计数，按步号派生随机数。

```bash
./mcs-docker -m drl_sim train --out runs/sim/restart --updates 4 --every 2 --until 2
./mcs-docker -m drl_sim train --out runs/sim/restart --updates 4 --every 2 --resume
```

默认 1,000 次更新，每次 16 局 × 64 轮，共 1,024,000 轮及 10,240,000 次车辆决策。质量激励版跑 3,000 次更新，共 3,072,000 轮。训练设备为 RTX 4070 Ti SUPER，JAX 0.12.0.1。每个模型目录保留 `config.json`、`validation.csv`、`best.npz` 和 `timing.json`。其中包含关系矩阵、验证记录、选中更新、设备、训练时间和权重 SHA-256。训练生成的 `last.npz` 用于恢复，未随评估包提交。默认禁用 JAX 显存预分配，入口将分配器比例设为 10%。重新训练受浮点归约与编译选择影响，不能保证权重逐字节相同。

## 机制与实现差异

- [场景和收益](../drl_sim/game.py) 对应上游 [env_setting.py](https://github.com/BIT-MCS/DRL-SIM/blob/da97faa607aebbd87ce544d3087139ed7e26c350/env_setting.py) 及 [environment.py 第 82–168 行](https://github.com/BIT-MCS/DRL-SIM/blob/da97faa607aebbd87ce544d3087139ed7e26c350/environment.py#L82-L168)。四种任务独立同分布，概率依次为 0.1、0.2、0.3、0.4，预算 R 为 15、15.5、16、16.5，质量系数 β 为 10、20、30、40。上游数组中多出的预算和质量项没有参与采样。
- 每车初始电量 50，单位成本 c 依次为 5、7、9、11、13、5、6、7、8、9。观测包含上一轮全体实际贡献、自身成本除以 10、余电除以 50、本轮预算除以 10。六档动作 a 取 0 到 5。实际贡献 `xᵢ = min(0.2 aᵢ, 剩余电量 / cᵢ)`，总量 `X = Σ xᵢ`。当 `X > 0.001` 时计为完成并扣电 `cᵢxᵢ`。外部收益为 `R xᵢ / X − cᵢxᵢ`，内部社交收益为 `xᵢ Σⱼ Hᵢⱼ xⱼ`。车辆效用为两者之和。空轮车辆收益为零，发布方每轮均按 `βX − R` 结算。完成率高只说明有贡献，需同时检查感知量和发布方效用。
- 默认 `published` 精确恢复公开的 10×10 关系表，包括对角项。原 [generate_data.py](https://github.com/BIT-MCS/DRL-SIM/blob/da97faa607aebbd87ce544d3087139ed7e26c350/generate_data.py) 的 `mu=0.9` 不会直接生成这张固定表。`--graph er` 采样无自环有向图，以出度和入度的外积除以总边数、四舍五入到两位小数形成 H。空图返回零矩阵。固定表允许取前 1–10 辆车，E-R 及 `none` 模式可使用原成本表的 1–30 辆车。
- [并行训练](../drl_sim/ppo.py) 保留每车独立的双层 128 单元 ReLU、六分类策略和六项 Q 值。采样时用 `Σ π(a|s) Q(s,a)` 作为 V 基线，以所选动作的 Q 回归目标。按车辆分别归一化优势。Adam 学习率 0.0003，PPO 裁剪 0.1，熵系数 0.01，价值项系数 0.1，折扣 0.99，GAE 系数 0.95，每批 4 遍、每遍 4 个小批。策略仍按概率采样，另报众数动作。
- 原 [model.py](https://github.com/BIT-MCS/DRL-SIM/blob/da97faa607aebbd87ce544d3087139ed7e26c350/model.py#L44-L80) 在采样时保存 V，回归时却输出动作 Q，`ppo_agent.py:76` 用旧 V 裁剪新 Q。本实现保存旧 Q 用作裁剪中心。旧实现对形状为 `[B,1]` 的动作求分类分布对数概率时存在跨样本广播风险。这里显式按车按动作索引。上游每批采 500 步并在每 64 步重置，末段不足整局。这里批量采集完整独立游戏，末步自举值为零，避免跨局计算优势。
- JAX 的 `vmap` 并行游戏，`lax.scan` 跨轮和小批执行。按车堆叠权重并在设备上批量前向，消除原逐用户 Python 调度、每轮转 NumPy 以及每个小批清 CUDA 缓存的开销。复用基座 `mcs.learn.gae`、`sample_logp`、`mcs.episode.paired_keys` 和 `mcs.train` 的无 pickle 权重读写。没有对旧 PyTorch 程序做吞吐倍数推断。
- 额外两种训练信号均保留原始评估收益。`--cooperation 0.5` 将自身效用与全队平均效用各取一半。`--quality-bonus 0.5` 加入 `0.5 × (β − 30) × xᵢ`，其中 30 是期望质量系数。这项额外信号不增发或冲减真实任务预算。默认车辆目标按验证集车辆效用选模，质量版按 `车辆效用 + 0.5 × 发布方效用 / 车数` 选模。探索过 0.2 和 0.5 两档，依据验证集上的发布方表现保留 0.5。

## 如何读配对结果

验证种子 80317，共 128 局，每 50 次更新验证一次，质量版间隔 100 次。测试种子 350471，共 1,024 局。不同策略共享任务序列，随机策略与抽样策略还共用 Gumbel 扰动。下表为 CPU Docker 重载所提交权重所得均值，按每轮、每车统计车辆收益，发布方按轮统计。

| 测试策略 | 车辆效用 | 完成率 | 发布方效用 |
| --- | ---: | ---: | ---: |
| 均匀随机 | −0.1952 | 34.15% | 15.968 |
| 初始网络 | −0.1952 | 34.15% | 15.968 |
| 每车每轮请求最低非零档 | 0.4843 | 78.12% | 15.976 |
| 根据上轮同伴贡献逐车枚举最佳应对 | 0.2242 | 61.40% | 16.566 |
| IPPO，种子 1，采样 | 0.8518 | 99.84% | 15.309 |
| IPPO，种子 2，采样 | 0.8498 | 99.82% | 15.349 |
| IPPO，种子 3，采样 | 0.8689 | 99.57% | 14.622 |
| IPPO，种子 1，取众数 | 0.9064 | 100.00% | 14.185 |
| 训练时关闭社交项，测试时恢复 | 0.8570 | 99.65% | 14.968 |
| 合作奖励 | 0.9904 | 99.80% | 11.113 |
| 质量激励 | 0.8585 | 99.99% | 17.567 |

主模型较最佳应对的逐局配对差为 +0.62755，配对标准误 0.00207。此误差只衡量固定策略在这些随机游戏上的波动，不含重新训练的不确定性。关闭社交项的训练在固定表上也达到相近车辆效用，不能据此声称加入社交项必然带来提升。独立的 E-R 关系图实验中，IPPO 的车辆效用为 0.9465，完成率 99.94%，相同图上最佳应对为 0.3452、54.57%。关系矩阵改变了收益函数，两张图的绝对效用不宜直接横比。
