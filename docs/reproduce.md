# 复现 GCRL-min(AoI) 的三校园无人机采集实验

[任务首页](../README.md) · [实测离线回放](../showcase/replay.html) · [逐步记录](../showcase/trace.json)

## 门控运动预测和三倍训练预算

每张地图训练 768 轮、每轮 4 局 × 72 个训练时隙，每城共 221,184 个真实转移、24,576 次梯度更新。三张图共 663,552 个团队时隙。训练在 RTX PRO 5000 上完成，规划器选择和报告在 CPU 上完成。Docker 版本与下方原版相同。在仓库根目录使用以下命令。

```bash
./mcs-docker build
./fetch-traces
BACKEND=gpu ./mcs-docker build
for city in ncsu kaist purdue; do
  BACKEND=gpu GPU=0 ./mcs-docker -m gcrl train "$city" "runs/$city" \
    --cycles 768 --robust-motion 0.035
  ./mcs-docker -m gcrl tune "runs/$city"
  ./mcs-docker -m gcrl report "runs/$city" "runs/$city-report"
done
./replay-task
./mcs-docker -m mcs.verify --infer
```

直接复测某城用 `./mcs-docker -m gcrl report experiments/gcrl/gated/ncsu runs/check`。同一个地点的权重、训练和验证配置、30 种规划预算、逐起点评测、完整场景的时序记录保存在 `experiments/gcrl/gated/地点/`。热启动只接受同一结构和相同配置。

三城训练段中，至少半数相邻样本的用户位置不变。旧版移动网络对位移平方误差取平均，少数大跳变会主导梯度。新版以单步轴向距离归一化，改用 2 倍 Huber 损失，转折点 0.035。两维位移预测经 tanh 后再乘以第三个读出的 sigmoid 门，以及 `0.025 + 0.5 × min(1, 上一步速度幅值 / 轴向步长)`。静止用户也可重新移动。前向搜索只用已观测的速度和候选轨迹中前一步的预测，不读取未来位置。保留原来的值网络和 TD 目标。

|校园|选中轮次|贪心|原版 GCRL|门控版 GCRL|同预算无网络搜索|门控版减贪心 ± 配对标准误|
|---|---:|---:|---:|---:|---:|---:|
|[NCSU](../experiments/gcrl/gated/ncsu/summary.json)|256|9.683|5.806|5.406|5.379|−4.276 ± 0.105|
|[KAIST](../experiments/gcrl/gated/kaist/summary.json)|192|3.123|2.439|2.424|2.422|−0.699 ± 0.026|
|[Purdue](../experiments/gcrl/gated/purdue/summary.json)|272|3.868|2.889|2.843|2.827|−1.025 ± 0.161|

测试片段为各自单条轨迹的末 24 步，64 组配对起点。三城平均年龄均有下降，但无网络搜索在同等预算下仍稍好。首个测试起点的位移预测 RMSE 由旧版 65.18、23.46、2.36 分别降至 20.50、22.49、1.67。保持当前位置的预测为 18.87、22.39、1.60。门控抑制了异常位移，真实运动的外推仍不如静止假设。搜索超参也重新选择，不能把时均年龄的差异都归给门控或长训。

[主回放](../showcase/replay.html)只展示 NCSU 的测试时隙 97–120，取种子 230815 的第 0 组起点。使用同一已训练模型逐帧推理，不使用训练段作视觉展示。第 0 帧重置，接着 24 帧记录飞机位置、实际覆盖、预测位置、匿名用户年龄和联合动作编号。用户按当步位置重排，同一帧中的观测与预测一一对应。实心点颜色表示是否收到更新，空心圆是上一步作出的运动预测，大圆是接收范围。曲线按步末统计，不计重置帧。本局 GCRL 时均年龄 5.317，验证器同时核对 [episodes.csv](../experiments/gcrl/gated/ncsu/episodes.csv) 的 `test,gcrl,0` 行。原始 120 步回放可通过各城的 `report` 命令另行生成。

下文保留旧版 256 轮的重建过程和全部对照。两个版本重复使用相同的时间切分。修订来自早期诊断，测试段并非从未分析过的新数据。

## 原始重建与对照

目标是用有限电量及时采集移动用户的积压数据。这个分支按 [BIT-MCS 发布代码 c44258f](https://github.com/BIT-MCS/GCRL-min-AoI/tree/c44258f78d94bd73e0539745d4ff4f3d8ee55b75) 重建了仿真、双图学习、规划、训练与配对评测。所有模型从头训练。下文报告本实现测量值，与 [Dai 等的 INFOCOM 2022 论文](https://ieeexplore.ieee.org/document/9796732/) 采用不同的数据切分和搜索预算。

## 从空目录开始

宿主机使用现有 Git、Docker。训练 GPU 容器需要现有 NVIDIA Container Toolkit。先签出分支，再在仓库根目录执行。数据准备是唯一需要容器联网的实验步骤，镜像构建也会拉取依赖。训练、评测和测试容器断网，项目以只读方式挂载，输出仅写入 `runs/`。

```bash
git switch jax-gcrl-min-aoi
./mcs-docker build
./fetch-traces
./mcs-docker -m pytest -p no:cacheprovider -q tests_jax/test_gcrl.py
for s in purdue kaist ncsu; do
  ./mcs-docker -m gcrl report experiments/gcrl/$s runs/$s-check
done
```

这会直接评测随分支发布的最佳参数和验证集选出的规划配置。每次评测都使用新目录，避免混入其他配置的文件。只需浏览已完成的结果时，可直接在本地打开下表中的 HTML，无需启动网页服务。

完整重训的命令如下。CPU 也可以训练，去掉 `BACKEND=gpu` 即可。GPU 编号默认是 0。实际归档的三个模型各自在一张 RTX 4070 Ti SUPER 上训练，选规划参数和配对报告使用 CPU，均使用 JAX 0.12.0.1。共享卡上的编译和耗时随负载变化。不同设备的浮点精度与并列排序可能导致长程决策分叉。

```bash
BACKEND=gpu ./mcs-docker build
for s in purdue kaist ncsu; do
  BACKEND=gpu ./mcs-docker -m gcrl train "$s" "runs/$s"
  ./mcs-docker -m gcrl tune "runs/$s"
  ./mcs-docker -m gcrl report "runs/$s" "runs/$s-report"
done
```

中断和续跑示例保留完整优化器、两个图模型、目标网络、循环经验池和步数。该实验的超参必须一致。训练到其他步数后应重新运行 `tune`，模型文件散列变化时旧规划结果将被拒绝。

```bash
BACKEND=gpu ./mcs-docker -m gcrl train purdue runs/continued --until 64
BACKEND=gpu ./mcs-docker -m gcrl train purdue runs/continued --resume
```

可用 `--drones 1|2|3` 和 `--mcl 115|117|119|121|123` 做新实验。显式枚举有 9 的无人机数次方个联合动作，三机评测较慢且占用更多显存。提交的长训均为两机、117 dB。

## 数据和动力学

`./fetch-traces` 从固定提交下载三份原始 CSV，到 `runs/traces` 校验 SHA-256。缓存存在时也会校验，散列写在 [gcrl/data.py](../gcrl/data.py)。可自行把相同内容的文件命名为 `purdue.csv`、`KAIST.csv`、`NCSU.csv` 放入该目录，适合断网复测。每个文件按时间与用户编号检查完整性、边界与重复。Purdue 原始跟踪说明提及 50 名参与者，上游处理后的基准文件有 59 个编号，这里沿用基准文件。使用 Purdue 数据请引用 Heng Zhang、Michael A. Roth、Rajesh K. Panta、He Wang、Saurabh Bagchi 的 *CrowdBind: Fairness Enhanced Late Binding Task Scheduling in Mobile Crowdsensing*，EWSN 2020，见 [数据说明](https://github.com/BIT-MCS/GCRL-min-AoI/blob/c44258f78d94bd73e0539745d4ff4f3d8ee55b75/envs/crowd_sim/dataset/purdue/README.md)。

|校园|用户数|网格|单步轴向 / 对角分量|117 dB 采集半径|
|---|---:|---:|---:|---:|
|Purdue|59|200 × 120|30 / 21|23.2|
|KAIST|92|2340 × 1960|300 / 210|220|
|NCSU|33|3600 × 2450|300 / 210|220|

复用上游 `configs/config.py` 和 `envs/crowd_sim/crowd_sim.py` 的坐标与半径表。位置单位是 CSV 的 x、y 网格，MCL 由表映射到半径。仿真没有逐包信道，也没有额外道路、禁飞区或边界碰撞。飞机可以飞出显示范围，随机策略尤其容易失去覆盖。每步 15 秒，九种动作含悬停与八向移动。按 `envs/model/utils.py` 的旋翼功耗模型，悬停耗 2527.26 J，所有非零动作统一按 18 m/s 计 2384.51 J。因此只优化这一模型的能耗时，移动有时比悬停更有利。初始每机 359640 J 足够覆盖 120 步，无需中途充电。

- 每个人从 AoI 1 开始。根据步末人机距离是否小于等于半径，重置为 1 或增加 1。重叠覆盖只采集一次。每次采集的数据为更新前的 AoI 乘 0.3 Mb。
- 奖励是全员平均 AoI 的下降量减 3 倍各机本步耗电比例之和。折扣为 0.95。表格的主指标是所有步末、所有用户的平均 AoI，单位为步。上游 `method/explorer.py` 仅记录终局的均值，此处另报 `final_aoi`。
- `coverage` 为用户与时隙对中的采集比例，`collection` 为采集量除以用户数、总步数和每步 0.3 Mb 的乘积，`energy` 为累计电量消耗占比的机群均值。`return_` 为折扣回报。给定终局 AoI，采集比例即 1 − (终局平均 AoI − 1) / 总步数，两个数反映相同的尾部积压。

## 算法与修正

[双图模型](../gcrl/model.py) 对应上游 `method/graph_model.py` 的 RGL。飞机与行人分别编码，学习双线性相似度，每行 softmax 得到全连接关系图，复用该图进行两层带跳连的图卷积。两个网络互不共享权重。值网络平均各机标量输出，运动网络对每名用户回归下一步的二维位移。增加最近距离、上步速度和 AoI 特征，邻接分数按隐藏维的平方根缩放，读出层由 256 缩为 64。上游预测完整四维用户状态，这里把位置预测与基于动作、覆盖关系的精确 AoI 更新拆开。

上游 `policies/model_predictive_rl.py` 在估奖时查询下一时刻的真实轨迹，递归时继续使用同一个时间戳。`envs/model/utils.py` 的行人朝向也从未来位置计算。本实现只有仿真器推进后才使用下一行真实坐标。规划器只接收当前状态与剩余步数，首步速度为零，后续使用已经观察到的位移。训练样本包含终止转移，终止点禁止自举，修复上游 `method/explorer.py` 跳过最后一个转移以及 `method/trainer.py` 把训练折扣写死为 0.9 的问题。

[有限深规划](../gcrl/plan.py) 延续上游动作剪枝和多步回报混合。每层对保留的路径枚举全部联合动作，预测行人位置，用累计折扣奖励减去当前折扣乘以 `rank_bonus × mean(候选新年龄 × 最近距离 / 轴向步长)` 做全局束搜索剪枝。这个可调启发式只用于排序。存活路径按各深度的多步回报求和，每项含叶节点值自举，末步去掉自举。返回最佳路径的第一步，每步重规划。上游按每个父节点分别剪枝并递归展开，默认深度 1、宽度 5。这里用固定宽度控制内存，训练深度 2、宽度 5。该实现没有访问计数、UCT 或额外随机树模拟。

[训练](../gcrl/learn.py) 用 `vmap` 并行 4 个环境，`lax.scan` 分别推进时间与梯度迭代。每个校园单独训练 256 轮，共 1024 局、73728 次真实转移和 8192 次 Adam 更新。随机种子 1，前 4 轮纯随机，之后 ε 从约 0.5 降至 0.1。经验池保留 48 轮，批量 64，每 8 轮同步一次目标网络。损失为 TD 平方误差加按步长归一化的位移均方误差乘 100。每 16 轮以 16 个固定验证起点的时均 AoI 选最小值，保留最优 `best.npz`。此外在相同验证集上评估 5 组深度和宽度与 6 个距离系数的组合，30 行记录见 `planner.json`。省略 `tune` 会沿用默认训练规划预算。

## 留出与复测方式

每个校园只提供一段 120 步的群体轨迹。按转移终点划分第 1–72 步训练、第 73–96 步验证、第 97–120 步测试。相邻片段共享边界帧，跨片段重置电池、年龄、速度与位置。训练、验证和测试的初始飞机各坐标在中心上下一个轴向步长内独立均匀采样。测试种子 230815，64 个相同起点配对所有策略，验证种子 80317。每次测试仍是相同的人员和 24 个时隙，标准误仅刻画起点变化，无法估计新用户、新日期或重训后的不确定性。另用原始中心起点完整回放 120 步，含训练轨迹，仅检验原场景的行为。

- `random` 随机选择联合动作，`hover` 始终悬停，`greedy` 用人群当前位置最大化单步预测奖励。
- `beam` 保留相同搜索预算和剪枝规则，冻结人群位置并移除值网络。`initial` 使用训练前的两张图。`static` 只关闭运动预测，`no_value` 只移除值网络，`shallow` 把规划深度改为 1。
- `gcrl` 使用训练选出的完整模型与规划器。`summary.json` 记录逐项均值、相对贪心的配对 AoI 差、标准误与胜率，另记录测试集第一个起点上真实状态单步预测位置的二维 RMSE，单位是网格。各次运行及完整回放逐步数据分别见 `episodes.csv`、`timeline.csv`。

## 实际结果

每列 AoI 越小越好。配对差为 GCRL 减单步贪心，± 后为起点标准误。最佳轮次是在训练规划预算下按验证集选择的。下表使用验证集继续选出的搜索预算。

|校园|最佳轮次|深度 / 宽度 / 距离系数|贪心|无网络束搜索|初始网络|GCRL|配对差|
|---|---:|---|---:|---:|---:|---:|---:|
|Purdue|176|4 / 24 / 0.2|3.868|2.882|3.105|2.889|−0.979 ± 0.161|
|KAIST|16|4 / 10 / 0.4|3.123|2.381|2.449|2.439|−0.683 ± 0.027|
|NCSU|208|5 / 16 / 0.1|9.683|5.637|5.682|5.806|−3.876 ± 0.109|

|校园|GCRL 采集量比例|覆盖比例|耗电比例|整轨迹贪心 / GCRL AoI|产物|
|---|---:|---:|---:|---|---|
|Purdue|91.49%|41.18%|15.98%|3.693 / 3.287|[统计](../experiments/gcrl/purdue/summary.json) · [图](../experiments/gcrl/purdue/results.svg) · [回放](../experiments/gcrl/purdue/replay.html)|
|KAIST|93.05%|46.67%|15.96%|3.875 / 2.436|[统计](../experiments/gcrl/kaist/summary.json) · [图](../experiments/gcrl/kaist/results.svg) · [回放](../experiments/gcrl/kaist/replay.html)|
|NCSU|69.07%|23.68%|16.06%|18.571 / 7.203|[统计](../experiments/gcrl/ncsu/summary.json) · [图](../experiments/gcrl/ncsu/results.svg) · [回放](../experiments/gcrl/ncsu/replay.html)|

**主要收益来自规划。** 三个校园的完整方法在所有配对起点都优于单步贪心，三个留出片段上均落后于不使用网络的束搜索。去掉运动预测、保留值网络的 `static` 分别达到 2.861、2.383、5.565。NCSU 上初始网络也优于训练后模型。第一个测试起点上，训练后的预测 RMSE 在三个校园分别为 2.36、23.46、65.18，静止预测分别为 1.60、22.39、18.87。训练轨迹短，位移分布随时间变化，运动模型有明显的泛化问题。这些结果支持有限深规划的实用性，尚不足以证明双图模型稳定优于同预算启发式。表格保留所有原始评测，未按测试结果重新选择策略。

上游 MIT 授权与署名见 [gcrl/LICENSE.upstream](../gcrl/LICENSE.upstream)。原始数据由上游提供，本分支保存校验值、训练产物和匿名网格回放。

## 额外对照：NCSU 的训练预算增加到 3,072 轮

在主实验的三城比较之外，单独用训练种子 31 从头跑了 3,072 轮。训练场景和学习器参数不变，新增 884,736 个团队转移和 98,304 次梯度更新。四次门控训练总计 1,548,288 个转移。此处同时改变训练时长和随机种子，差异不能归因于时长本身。两种方法复用主实验末段 24 个时隙的同样 64 组起点。逐项查看[验证曲线](../experiments/gcrl/gated/ncsu-long/validation.csv)、[重选规划参数的测试](../experiments/gcrl/gated/ncsu-long/summary.json)和[固定规划器的配对差值](../experiments/gcrl/gated/ncsu-long/fixed.json)。

```bash
# 先执行本文开头的镜像构建和 ./fetch-traces
BACKEND=gpu GPU=0 ./mcs-docker -m gcrl train ncsu runs/ncsu-long \
  --seed 31 --cycles 3072 --robust-motion 0.035
./mcs-docker -m gcrl tune runs/ncsu-long
./mcs-docker -m gcrl report runs/ncsu-long runs/ncsu-long-report
./mcs-docker -m gcrl.budget experiments/gcrl/gated/ncsu runs/ncsu-long runs/fixed.json
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_gcrl_budget.py
```

**延长训练没有缩小与无网络搜索的差距。** 两次独立选择了相同的规划设置，搜索深度 5、宽度 16、排序系数 0.4。长训的训练器在第 656 轮取得最佳验证 AoI 5.537，第 3,072 轮为 5.634。使用第 656 轮的权重重新搜索 30 组规划参数，最低验证值为 5.465。使用旧版参数复跑固定预算对照，与再次选择后的结果逐局相同。

|设置|训练种子|各起点平均 AoI ↓|相对无网络搜索|
|---|---:|---:|---:|
|同预算无网络搜索|—|5.3785|—|
|768 轮|1|5.4063|+0.0278|
|3,072 轮|31|5.4121|+0.0335 ± 0.0247|

长训与 768 轮相比的配对均值差为 +0.0058 步，配对标准误 0.0283，在 30 个起点更好、34 个起点更差。与无网络搜索相比的 64 个起点中 27 胜、37 负。误差仅度量起点间差异，只有一条用户轨迹，不能据此断言训练时长造成退化。首页继续使用三城相同预算的比较。

补充消融中，保持用户位置不动、仅使用价值网络的 `static` 为 5.3755，比无网络搜索低约 0.003。这个小差值只来自同一测试段的事后对照，未据此重新选择策略。
