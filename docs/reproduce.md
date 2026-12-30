# 人机协同采集和 Cubic Map

[任务首页](../README.md) · [实测离线回放](../showcase/replay.html) · [逐步记录](../showcase/trace.json)

## 航前调整也参与采样和学习

旧版只在评测时尝试局部转向。新版在采样时先在 20 × 20 局部占用图中搜寻安全方向，再用真实多边形检查剩余航段。PPO 的似然比仍基于原始高斯提案。局部转向或最终被否决时增加一项蒸馏损失，让策略均值接近实际获准的指令，按飞行尺度还原并停止目标梯度。这样避免直接把投影动作作为高斯样本。每个被最后一级检查否决的指令另扣 0.75。局部动作只读可见环境，最终多边形检查需地图，不能视为完全依赖机载观测。

```bash
./mcs-docker build
./human-drone fetch
BACKEND=gpu ./mcs-docker build
for city in KAIST NCSU; do
  BACKEND=gpu GPU=0 ./human-drone train --city "$city" --updates 8000 \
    --flight-scale 0.37 --preflight-cost 0.75 --steer-loss 0.08 --out "runs/$city-steer"
  ./human-drone eval --local-check --city "$city" \
    --model "runs/$city-steer/best.npz" --out "runs/eval-$city-cpu"
  ./mcs-docker -m cubic.compare --compare-scales "release/cubic/$city" \
    "runs/eval-$city-cpu" "runs/$city-pair.json"
done

BACKEND=gpu GPU=0 ./human-drone train --city KAIST --updates 6000 \
  --flight-scale 0.42 --preflight-cost 0.75 --steer-loss 0.04 \
  --entropy-target 1.55 --out runs/KAIST-capped
./human-drone eval --local-check --city KAIST \
  --model runs/KAIST-capped/best.npz --out runs/eval-cap-cpu
./mcs-docker -m cubic.compare --compare-scales release/cubic/KAIST \
  runs/eval-cap-cpu runs/cap-pair.json
./replay-task
./mcs-docker -m mcs.verify --infer
```

前两组每城 8,000 轮 × 16 局 × 100 步。KAIST 后半程的策略熵从约 1.84 持续升至 3.73，最终否决次数增加，采集率下滑。追加第三组 KAIST 实验，将熵奖励改为惩罚 `0.03 × (H − 1.55)²`，飞行尺度调整为 0.42，蒸馏系数改为 0.04，跑 6,000 轮。三次合计 3,520 万团队步。训练均在 RTX PRO 5000 上完成。评测按种子 619901 共享 128 组动作噪声，主表是 CPU 的 `local` 组，即全部策略都启用局部转向及最终航前检查。用归档目录中的 `best.npz` 替换训练路径即可直接评估。目录中另存 `gpu/` 评测，训练正则项不进入测试指标。

|地点及训练|采集率 ↑|Jain ↑|局部调整 ↓|最终否决 ↓|相对首版采集率差值 ± 配对标准误|
|---|---:|---:|---:|---:|---:|
|[KAIST 首版](../release/cubic/KAIST/results.json)|49.56%|0.555|350.84|42.38|—|
|[KAIST 局部蒸馏](../release/steer/KAIST/paired.json)|48.14%|0.536|336.05|13.57|−1.42 ± 0.41 个百分点|
|[KAIST 目标熵](../release/capped/KAIST/paired.json)|52.49%|0.576|333.67|33.92|+2.92 ± 0.46 个百分点|
|[NCSU 首版](../release/cubic/NCSU/results.json)|31.02%|0.341|310.62|12.51|—|
|[NCSU 局部蒸馏](../release/steer/NCSU/paired.json)|32.19%|0.342|290.19|5.44|+1.17 ± 0.48 个百分点|

KAIST 目标熵模型提高了采集率，最终否决次数仍高于只加局部蒸馏的方案。关闭两级检查后，原始动作平均触发 410 次受阻，说明部署效果依赖航前检查。评测时每步清空记忆后，目标熵模型采集率从 52.49% 降至 47.88%，NCSU 局部蒸馏组则从 32.19% 升至 32.73%。当前结果不能证明记忆对所有地图都有效。GPU 复测的三项新采集率依次为 48.38%、52.15%、32.40%。

每局有 600 个潜在指令。局部调整包含转向、减速和局部停飞，最终否决指真实地图检查后强制停飞。两类事件可以重叠。所有表中方法最终执行的受阻数均为零，原始指令仍常常需要调整。将飞行尺度和优化目标一起调整，不能归因于单项参数。不同于改变训练策略和尺度，旧版 `cubic.compare` 默认拒绝跨尺度比较，这里通过 `--compare-scales` 显式记录两组尺度并输出 `deployment` 的对照。

[首页回放](../showcase/replay.html)使用固定验证评分较高的 KAIST 目标熵模型，取原始需求第 0 局。该局采集率 49.96%，累计补能 60.60。六色轨迹是无人机，绿色空心点表示行人在该步真实完成采集，绿色加号是充电站。帧内的 `uploads` 和 `human_sites` 可分别核算无人机和行人的贡献，`charge` 是逐机累计补能。验证器同时核对同站同时隙内空地互斥、总量、调整、最终否决和补能。随仓库发布的记录不含行人身份和逐人轨迹。

## 原始重建与对照

在 [BIT-MCS / human_drone_SC](https://github.com/BIT-MCS/human_drone_SC/tree/7bc426c4646e0e680d9b8619f0bdce347d0e2df5) 的两张校园地图上，六架无人机各自决定下一段飞行方向和距离。行人的运动和采集机会随时间变化。无人机只能看到近处的剩余数据、行人、建筑、充电站和自身电量。把有限电能花在行人难以到达的位置，通常能提高整座校园的采集率。

| 地图 | 场地大小（米） | 行人 | 采集点 | 障碍物多边形 | 充电站 |
|---|---:|---:|---:|---:|---:|
| KAIST | 1,398.8 × 1,321.5 | 92 | 131 | 85 | 6 |
| NCSU | 2,028.7 × 1,790.2 | 35 | 104 | 99 | 6 |

## 在 Docker 中复现

在仓库根目录执行。宿主只需已有 Bash、Git 和 Docker。GPU 训练另需可用的 NVIDIA 容器运行时。

```bash
git switch jax-human-drone-sc
./mcs-docker build
./human-drone fetch
./mcs-docker -m pytest -p no:cacheprovider -q cubic/tests

for city in KAIST NCSU; do
  ./human-drone eval --local-check --city "$city" \
    --model "release/cubic/$city/best.npz" --out "runs/check-$city"
  ./human-drone eval --local-check --city "$city" \
    --model "release/cubic/$city/checked/best.npz" --out "runs/checked-$city"
  ./mcs-docker -m cubic.compare "runs/check-$city" "runs/checked-$city" "runs/paired-$city.json"
done
```

上游没有标明统一许可证。仅从固定提交下载运行所需的 16 份 NPY 到被忽略的 `runs/data`，按[清单](../cubic/sha256.txt)逐个校验 SHA-256。每次构建环境重新验证。[加载器](../cubic/data.py)拒绝 NumPy 的 pickle 加载。几何文件是对象数组，先读头部，再用 `pickletools.genops` 扫描坐标字面量和站点名称，不调用反序列化器、全局函数或还原方法。未使用上游模型、训练日志或原始用户字典。

打开 `runs/check-KAIST/replay.html` 或 `runs/check-NCSU/replay.html` 可断网回放。双图默认比较局部梯度与训练策略，支持切换方法、同步拖动、播放、轨迹和行人图层。点半径随剩余量变化，白线表示该步有实际传输。图下显示人机分项采集、受阻次数和补能。HTML 内嵌了公开场景的人员位置，只在本地生成，分享时请检查数据使用条件。

```bash
# CPU 验证一次训练流程
./human-drone train --city NCSU --batch 2 --validation 2 --updates 2 --every 1 --out runs/smoke

# GPU 从随机初始化训练，CPU 独立复测
BACKEND=gpu ./mcs-docker build
for city in KAIST NCSU; do
  BACKEND=gpu GPU=0 ./human-drone train --city "$city" --out "runs/$city"
  ./human-drone eval --local-check --city "$city" --model "runs/$city/best.npz" --out "runs/eval-$city"
  BACKEND=gpu GPU=0 ./human-drone train --city "$city" --preflight-cost 0.75 --out "runs/guard-$city"
  ./human-drone eval --local-check --city "$city" --model "runs/guard-$city/best.npz" --out "runs/guard-eval-$city"
  ./mcs-docker -m cubic.compare "runs/eval-$city" "runs/guard-eval-$city" "runs/analysis-$city.json"
done
```

每条命令使用尚不存在的输出目录。训练输出配置、逐次验证的 `curve.csv`、验证最优与最终推理权重 `best.npz` 和 `final.npz`，以及设备、编译用时、训练用时和摘要 `timing.json`。权重包含地图与飞行尺度，不包含优化器。评测输出逐局指标、汇总值、回放和曲线。绘图使用模型同目录的 `curve.csv`。不同型号设备的浮点误差可能在离散采集和碰撞边界放大。

## 实验结果

下表为原始需求下每种方法 128 局 CPU 复测的均值。主表保留原始飞行检查和惩罚。人类单独采集可完成 KAIST 的 33.88% 和 NCSU 的 2.45%。

| 方法 | KAIST 采集率 | 公平性 | 受阻次数 | NCSU 采集率 | 公平性 | 受阻次数 |
|---|---:|---:|---:|---:|---:|---:|
| 悬停 | 33.88% | 0.409 | 0.0 | 2.45% | 0.038 | 0.0 |
| 随机 | 40.46% | 0.468 | 188.1 | 13.25% | 0.146 | 60.8 |
| 局部梯度 | 40.22% | 0.466 | 146.3 | 13.07% | 0.146 | 16.9 |
| 清空记忆 | 52.02% | 0.579 | 387.0 | 26.08% | 0.294 | 347.8 |
| FD-MAPPO | 51.48% | 0.576 | 382.3 | 29.37% | 0.330 | 348.8 |

训练策略相对随机的采集率增量为 11.02 ± 0.35 和 16.12 ± 0.37 个百分点（配对标准误）。扰动需求下采集率为 51.68% 和 29.22%。NCSU 保留记忆比清空记忆高 3.29 个百分点，KAIST 反而低 0.54 个百分点，未观察到普遍的记忆收益。

**受阻指令仍多**。每局最多有 600 次飞行决策。高收集率伴随频繁撞向障碍物或边界的提议。单独启用地图航前检查后，两城每局分别拦截 381.4、348.0 条指令，实际受阻计数均为零，采集率分别为 52.07%、31.09%。这些结果仅适用于仿真，策略本身的避障表现不支持直接部署。

先以初始学习率 0.0006、飞行倍率 1 做了每城 2,000 轮探索，验证集最高组合分数约 0.296 和 0.083。正式训练重新初始化，降低学习率和指令倍率，并修正行人观测边缘裁剪。KAIST 在第 1,750 轮达到 0.303，NCSU 在第 1,100 轮达到 0.099。两城完整跑完 5,000 轮，后期均有退化。共享 RTX 4070 Ti SUPER 上正式训练含验证各用 401 秒、388 秒，编译另用 35 秒、38 秒。

![KAIST 训练曲线](../release/cubic/KAIST/training.svg)

![NCSU 训练曲线](../release/cubic/NCSU/training.svg)

白点对应验证集上“平均采集率 × 平均公平性”最高的一轮。图中右侧统计每局内六架无人机尝试飞出地图或穿过建筑的总次数。环境拒绝这些动作，因而路径不会穿越障碍。以下文件含每组的汇总、权重摘要及逐局样本。

- KAIST [汇总](../release/cubic/KAIST/results.json) · [逐局](../release/cubic/KAIST/episodes.csv)
- NCSU [汇总](../release/cubic/NCSU/results.json) · [逐局](../release/cubic/NCSU/episodes.csv)

## 航前检查和避障对照

针对受阻比例高的问题，另外训练了两城各 800 万步的检查组。运行时先执行完整静态地图检查，受阻提议由悬停替代，可继续在原位采集或充电。检查组在采集奖励之外为每次拦截扣 0.75。验证分数从采集率乘公平性改为该乘积再减去 0.18 × 每局拦截次数 / 600。两组的观测、网络、预算、初始种子和 128 局配对协议相同。这个比较同时改变了训练反馈和选模标准。KAIST 第 400 轮与 NCSU 第 700 轮验证分数最高。两城完整训练含验证分别用时 671 秒和 667 秒。

针对飞行控制还增加一个独立的执行期对照。若原提议在机载 20 × 20 障碍栅格内穿过墙体，控制器以原航向为中心检查八个相隔 45° 的方向。沿每条射线每半格采样，留一格余量，选择可行距离和航向一致性综合得分最高的方向。该局部调整可缩短、转弯或停下，随后**仍执行完整的地图检查**。没有在训练中加入这个局部控制器。

| 训练反馈 | 执行方式 | KAIST 采集率 | KAIST 最终拦截 | NCSU 采集率 | NCSU 最终拦截 |
|---|---|---:|---:|---:|---:|
| 原始惩罚 | 地图检查 | 52.07% | 381.4 | 31.09% | 348.0 |
| 训练期检查 | 地图检查 | 50.07% | 381.3 | 26.22% | 185.7 |
| 原始惩罚 | 局部调整后检查 | 49.56% | 42.4 | 31.02% | 12.5 |
| 训练期检查 | 局部调整后检查 | 48.48% | 41.7 | 24.34% | 12.7 |

- 单独改变训练反馈和选模标准，NCSU 每局少拦截 162.3 ± 4.6 次，但采集率损失 4.87 ± 0.55 个百分点。KAIST 拦截次数只减少 0.05 ± 4.11 次。另在 KAIST 试验 `--preflight-cost 3 --updates 1500`，较短预算下最优验证分数为 0.166（0.75 组为 0.179），[曲线](../release/cubic/KAIST/high-cost.csv)没有显示出更强惩罚的优势，两组训练轮数也有差异。
- 建议先复测原始惩罚组配合局部调整及地图检查。与同一权重仅做地图检查相比，KAIST 和 NCSU 最终拦截减少 339.0 ± 3.5 和 335.5 ± 3.4 次，采集率下降 2.51 ± 0.45 和 0.08 ± 0.39 个百分点。静态防护层的贡献很大，需要与学习算法效果分开解读。
- 对于这套组合，KAIST 每局平均调整 350.8 条、其中转向 273.7 条、停下 44.9 条。NCSU 为 310.6、263.6、24.4。逐局表中 `changed`、`turned`、`stopped` 分别记录这三项。`rejected` 统计之后仍需替换为悬停的提议，可能与调整重叠。`hit` 只统计进入环境后被拒的动作。表中四行的 `hit` 均为零。
- [KAIST 配对差异](../release/cubic/KAIST/paired.json)和[NCSU 配对差异](../release/cubic/NCSU/paired.json)同时保留无地图检查的测试。选择回放中的 `trained + local + preflight` 查看局部调整。完整训练曲线可分别查看 [KAIST](../release/cubic/KAIST/checked/training.svg) 和 [NCSU](../release/cubic/NCSU/checked/training.svg)。检查组曲线右侧为航前拦截次数。

## 环境、指标和反馈

- [环境](../cubic/env.py)按原始场地偏移量还原米制坐标。六机初始位置均在场地中央。每步 30 秒，100 步或全部耗尽结束。初始电量 20，轨迹由 2 维高斯指令乘 100/√2 后限长 100 米。检查整条线段和多边形边界的相交，拒绝受阻动作并跳过该机采集。合法移动每米耗 0.01，电量不够原地停留。充电站距离小于 20 米时自动充满，当步仍可采集。
- 按机号依次分配半径 60 米内的数据点，每点每步上限 5，采集每单位耗 0.1。仅正传输锁定该点。随后由已发布的 `peo_visit_poi_time` 相邻差确定每点人员访问数，未锁点每次采集 0.25，受余量限制。使用 `peo_pos_value` 展示运动及生成行人观测，场外样本按上游方法夹到观测栅格边缘，回放中省略。首帧复用第一个 30 秒位置，以免加载原始用户对象。两类运动记录和人员服务机会不随训练策略变化。
- 原始惩罚组的外在奖励沿用[原始实现](https://github.com/BIT-MCS/human_drone_SC/blob/7bc426c4646e0e680d9b8619f0bdce347d0e2df5/code/method/fd_mappo_cubicmap/sharestorage.py)。每机取 3 × 人机累计访问次数的 Jain 指数 × 当步机载采集量 /（移动和采集耗能 + 0.00001），上限 10。动作受阻扣 0.1，充入量达到 6 时另奖充入量的一半。训练时统一除以 10。
- `dcr` 是总采集比例，含 `human` 和 `drone` 两部分。`solo` 用完整人员访问表重算无人机不参与时的采集比例。`fairness` 是每点完成比例的 Jain 指数，与训练用的访问次数指数分别计算。`coop = dcr − (solo − human)`。`ecr` 是移动加采集耗能除以初始总电量加补能。上游 `efficiency` 以三项乘积 `dcr × coop × fairness` 除以**仅移动**的能耗率。悬停时分母为零，本实现记零，近乎不移动会放大该指标，故不用于选模。

## 网络与优化

[源网络](https://github.com/BIT-MCS/human_drone_SC/blob/7bc426c4646e0e680d9b8619f0bdce347d0e2df5/code/method/fd_mappo_cubicmap/cubic_map.py)采用完全去中心化的 FD-MAPPO。这里为每个机号独立初始化 actor、critic 和记忆参数，单次 JAX 运算沿环境和机号并行。没有集中式价值输入，执行阶段不交换记忆。共享的公平奖励仍反映全体参与者的表现。

[观测和记忆](../cubic/model.py)从 400 × 400 栅格按当前位置裁出 20 × 20 五通道图，每个像素汇总感知半径内剩余量并除以 12。为避免每步重画全图，预先缓存每个像素覆盖的点号。局部编码用 2 × 2 池化与独立投影生成 3 × 3 × 8 特征。Cubic Map 的平面保持 16 × 16，深度从 16 压至 4，输出宽度从 256 压至 64。原始多层卷积读出改为分块池化加投影。

- 全图读出与局部特征共同生成 3 × 3 查询核，同该机整张记忆做互相关。沿用原始无 softmax 的分数乘记忆，第二个读出网络提供上下文。策略和价值头读取本步写入前的结果。
- 稀疏写入把位置映射到平面内部 14 × 14 个中心之一，用带零填充的 3 × 3 卷积 GRU 更新周围九格，其余位置保持不变。每次训练重放完整 5 步片段，初始记忆来自采样。梯度可从后续决策穿过前面几步的写入。
- [优化器](../cubic/train.py)对每机单独做优势标准化、梯度范数截断 0.5 和 Adam 更新。折扣 0.99，GAE 参数 0.95，策略和价值均裁剪 0.1，价值系数 0.1，熵系数 0.01。每轮 16 个环境 × 100 步，两遍随机打乱片段，每遍 4 个小批量。与上游 8 环境、4 遍更新不同，5,000 轮合计仍为每城 800 万团队步。学习率从 0.00035 余弦衰减至 20%。指令进入环境前统一缩放 0.55，`--flight-scale 1` 可恢复上游倍率。策略概率在变换前的高斯样本上计算。
- 训练种子 99，每个初始数据量独立叠加均匀 ±1 并夹到 [8,12]，`--variation 0` 可关闭。每 50 轮固定使用验证种子 731 的 32 局。测试种子 619901，每种方法在原始需求、留出扰动、原始需求加航前检查、原始需求加局部调整和航前检查四个组各运行 128 局。同组共用需求和高斯随机数。地图、人员轨迹固定，每个正式配置单次训练，配对标准误只反映评测随机性。
- [对照方法](../cubic/report.py)中，悬停仍可在起点采集。随机方法用未训练策略的初始标准差。局部梯度方法沿可见余量增加方向飞行，避开障碍像素并在低电量时靠近可见站点。清空记忆方法每步重置同一权重的状态，无法代表独立重训的无记忆网络。航前检查另用完整静态建筑图，将会受阻的指令替换为悬停，单独计 `rejected`。各方法都评测该模式。它依赖额外地图信息，不能把拦截次数算成策略学会避障的收益。

[测试](../cubic/tests/test_cubic.py)覆盖两城场景核对、100 步随机轨迹能量与数据守恒、机号竞争、补能及奖励、线段相交、航前检查、局部转向、跨组样本配对、稀疏写入支持集和跨步梯度。这个分支重建公开任务并重新训练 JAX 模型，未转换上游 PyTorch 检查点，也未进行论文统计的多种子复核。
