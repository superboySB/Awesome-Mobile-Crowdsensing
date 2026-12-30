# eFresh · 双机采集与基站回传

[任务首页](../README.md) · [实测离线回放](../showcase/replay.html) · [逐步记录](../showcase/trace.json)

## 60 秒内完成采集和回传

以下三次试验分别增加了回传预留、航段缩短、用尽可行采集时长。固定训练种子 31，使用 RTX PRO 5000 72 GB，每轮 32 个平行区域各运行 500 步。4,000、2,600、1,600 轮合计 1.312 亿个团队时隙。每 25 轮和初始化时，按种子 96123 的 32 个数据量扰动取「能效 + 5 × 交付率」的平均值，分数最高的模型作为该配置的检查点。每台飞机统计自己的 60 秒预算。按飞机编号先后扣减同一数据点上的可服务数据，两台可同时使用上行链路，基站不另加共用带宽约束。

1. `--guard --reserve` 把时长残差解释成可行上限的比例。对每个可达点，设剩余数据量为 b，均分的采样速率为 v。飞行后剩余 A 秒，回传速率为 R。采集 t 秒时需要满足 `t + Σ min(b, vt) / R ≤ A`。先假定所有点持续满速，再逐次将提前采完的小包换成固定工作量。每次用分段线性凹函数的切线上界求解，三次后停止。每轮都可行，密集场景可能保守。第二架机根据第一架扣减后的数据重新求解。额外检查截断后的实飞线段，无法通过时悬停。
2. 叠加 `--trim`，以建议终点为起点沿原航段反向解每个 60 米覆盖圆的交点。去掉末段时限制在最近交点前 0.5 米，保留终点能服务的全部未清空数据点。训练信号改为 `0.02 × 环境奖励 + 0.15 × 单机回传 Mbit − 0.01 × 单机耗电 J`。实测仍有把同一批数据拆成许多次回传的倾向。指标按实际到达基站的数据计算。
3. 叠加 `--saturate`，每次用满上述采集上限。第三个动作改为控制缩短航段的程度，sigmoid 输出在最短可行航段与原提议之间插值。横纵位置修正上限各为 12.5 米。训练直接使用 `0.20 × 单机回传 Mbit − 0.009 × 单机耗电 J`，环境奖励仍独立汇报。贪心保持同一引导器和预留算法，直接选最短可行航段。初始模型与训练模型使用相同处理方式。

### 复现新实验

在 Linux 的仓库根目录用 Bash 执行。训练和测试使用新目录。检查已发布模型时，可将 `runs/volume/best.npz` 换成 `experiments/efresh/volume/best.npz`，跳过 GPU 训练。

```bash
./mcs-docker build
BACKEND=gpu ./mcs-docker build
for mode in reserve trim volume; do
  case "$mode" in
    reserve) updates=4000; options=() ;;
    trim) updates=2600; options=(--trim) ;;
    volume) updates=1600; options=(--trim --saturate) ;;
  esac
  BACKEND=gpu GPU=0 ./mcs-docker -m efresh train --guard --reserve "${options[@]}" \
    --updates "$updates" --out "runs/$mode"
  BACKEND=gpu GPU=0 ./mcs-docker -m efresh test --guard --reserve "${options[@]}" \
    --checkpoint "runs/$mode/best.npz" --out "runs/$mode-eval"
  ./mcs-docker -m efresh.paired "runs/$mode-eval" > "runs/$mode-eval/paired.json"
done
./mcs-docker -m efresh test --guard --reserve \
  --checkpoint runs/reserve/best.npz --out runs/reserve-cpu
./mcs-docker -m efresh test --guard --reserve --trim --saturate \
  --checkpoint runs/volume/best.npz --out runs/volume-cpu
./mcs-docker -m efresh.show runs/volume/best.npz runs/my-policy
./replay-task
./mcs-docker -m mcs.verify --infer
./mcs-docker -m pytest -q -p no:cacheprovider tests_efresh
```

### 验证、部署与限制

[回传预留](../experiments/efresh/reserve/validation.csv)在第 75 轮验证能效 6.7234，至第 4,000 轮降至 6.6187。[缩短航段](../experiments/efresh/trim/validation.csv)的验证最佳为第 0 轮，后续训练未超过初始化。第 2,600 轮的环境奖励升至 1,859.6，却只交付 93.22%，所有时隙仍在回传。该组的测试文件中，`learned` 字段对应被验证选中的初始化权重，与 `initial` 完全相同。若只看奖励，会把低交付率视为进步。

[用满可行时长](../experiments/efresh/volume/validation.csv)的验证最高分出现在第 875 轮，能效 6.8289、交付率 100.00%，至第 1,600 轮为 6.8234、100.00%。发布回放和评测使用[第 875 轮权重](../experiments/efresh/volume/best.npz)。下表均为 GPU 测试，扰动列取种子 5532 的同一批 128 组需求量 ±15% 扰动。能效为交付率与 Jain 公平指数的乘积除以总用电比例。交付率四舍五入到小数点后两位，0.001 Mbit 及以下尾量视为已清空。

|控制方式|原图能效|扰动交付率|扰动能效|扰动碰撞次数|扰动环境奖励|
|---|---:|---:|---:|---:|---:|
|[旧绕障 PPO](../experiments/efresh/guard-eval/results.json)|6.743|99.26%|6.716|1.40|1,765.5|
|[回传预留 PPO](../experiments/efresh/reserve-eval/results.json)|6.769|100.00%|6.712|0|1,424.0|
|[缩短航段，初始化](../experiments/efresh/trim-eval/results.json)|6.833|100.00%|6.826|0|1,407.1|
|[用满时长，初始化](../experiments/efresh/volume-eval/results.json)|6.881|100.00%|6.811|0|1,414.0|
|用满时长，贪心|6.853|100.00%|6.822|0|1,410.5|
|用满时长，PPO|6.789|100.00%|6.828|0|1,423.7|

[配对差与标准误](../experiments/efresh/volume-eval/paired.json)表明，用满时长的 PPO 相比同一控制器初始化的能效差为 +0.0165 ± 0.0047，比贪心高 +0.0056 ± 0.0047。与贪心比较时，67 组较高、61 组较低。原图上贪心和初始化均优于 PPO。大部分增益来自时间分配和航段调整，学习后的额外优势很小。各训练只用一个种子，标准误仅反映数据量扰动。CPU 同一模型原图能效 6.789，扰动均值 6.828，精确值和 GPU 略有不同。

[实测回放](../showcase/replay.html)从 CPU 推理得到。第 0 帧重置，之后 500 帧显示两架机各自的飞行、采集和回传秒数。实线指向实际收到数据的点，虚线表示到基站的回传。每个上传事件都有飞机编号、传感器编号和送达的 Mbit。验证器核查覆盖距离、单点累计流量、每架机的时间与耗电、交付率、公平性、能效及 [CPU 报表](../experiments/efresh/volume-cpu/results.json)，加 `--infer` 重跑整局。下文保留起初的两组训练和参数口径。

## 原始重建与对照

对照 [DRL-eFresh](https://github.com/BIT-MCS/DRL-eFresh/tree/ede3da86792082ebae4873c90b03fd2b2a7cb92f) 的 `environment/uav_collection/env.py`、`main_setting.py` 和循环 PPO。在 1 km 见方的区域内，无人机要在每个 60 秒时隙内飞行、采集和上传，只有回传到中心基站的数据计入交付。[原始 256 个点和权重](../efresh/poi.csv)随[上游 MIT 许可](../efresh/BIT-MCS-LICENSE)保存。

## 容器复现

在仓库根目录依次执行。默认 CPU 可直接复测。测试输出目录须为空且未创建。

```bash
git switch jax-drl-efresh
./mcs-docker build
./mcs-docker -m pytest -p no:cacheprovider -q tests_efresh
./mcs-docker -m efresh test --checkpoint experiments/efresh/guard/best.npz --guard --out runs/check
./mcs-docker -m efresh.plot runs/check
```

打开 `runs/check/replay.html` 拖动时间轴，同步比较 PPO、相同初始化、贪心和随机动作。也可直接下载[有绕障的回放](../experiments/efresh/guard-eval/replay.html)和[初版回放](../experiments/efresh/eval31/replay.html)。每种方法的 NPZ 含单局原图轨迹和 128 局扰动指标 `test`，列序见 [METRICS](../efresh/__main__.py)。

```bash
export BACKEND=gpu GPU=0
./mcs-docker build
./mcs-docker -m efresh train --out runs/31
./mcs-docker -m efresh train --guard --updates 2000 --out runs/guard
./mcs-docker -m efresh test --checkpoint runs/31/best.npz --out runs/eval31
./mcs-docker -m efresh test --checkpoint runs/guard/best.npz --guard --out runs/guard-eval
./mcs-docker -m efresh.plot runs/guard-eval
```

## 模型与核算

* 两机各 400 kJ、500 步、9 个矩形障碍。沿用原 2.4 GHz 对数损耗和信噪比换算，带宽归一化，60 m 内的未完成点均分 0.4 Mbps。按无人机编号依次扣除已回传量，回传时间不够时按比例缩减。碰撞停留但扣除尝试飞行的时间与能量。连续线段相交检查替代采样。这里的 `latency_s` 为每步最晚结束的作业时间再取 500 步均值，和周期更新的 AoI 分开统计。
* [环境和引导器](../efresh/mission.py)按区域优先选择可见的剩余点，并根据当前位置、传输速率及剩余时间估算目标时长。改进版将边缘目标移入边界，直达受阻时在 8×8 网格比较两段路线，并检查策略产生的偏移。该保护仍可能因候选不可达、浮点边界或距离截断碰撞。
* [循环策略](../efresh/ppo.py)在这个引导器上学习横纵位移、采集时间三个高斯残差。共享 24 维 LSTM，输入改为当前目标、能量、信道和上一步反馈等 14 维特征，省去原图像编码。使用 20 步序列、GAE、每轮 3 遍共 12 个小批、固定标准差。训练信号为 0.2 倍团队奖励，加每机 0.05 倍回传量并扣 0.001 倍能耗。表中奖励只统计环境项，衡量公平加权的单位能量传输收益并惩罚空采、回传不足和碰撞。
* 两次训练固定种子 31，32 个环境各 500 步，分别更新 1000 和 2000 轮，合计 4800 万个团队时隙。每 25 轮用种子 96123 的 32 局按「能效 + 5 × 交付率」选权重。测试种子 5531 用原图，5532 用同一批 128 组各点数据量独立 ±15% 均匀扰动，位置不变。训练和发布评估使用 RTX PRO 5000 72GB，CPU 载入改进版权重复测原图交付率 99.92%，浮点差异可能改变后续轨迹。

## 实测

|原图方法|交付率|Jain|能效|环境总奖励|碰撞次数|
|---|---:|---:|---:|---:|---:|
|随机|44.85%|0.6000|1.138|−96.8|118|
|初版 PPO|97.69%|0.9801|6.736|1745.9|2|
|有绕障，未训练|100%|1.0000|6.795|1458.6|0|
|有绕障，贪心时长|100%|1.0000|6.791|1504.8|0|
|有绕障，PPO|99.92%|0.9999|6.743|1760.1|0|

[改进版](../experiments/efresh/guard-eval/results.json)在扰动集平均交付 99.26%，碰撞 1.40 次。[初版](../experiments/efresh/eval31/results.json)为 87.21%、99.69 次。两版同时改变训练预算和规划约束，无法单独归因。贪心在扰动集交付接近 100%，能效 6.728，仍略高于 PPO 的 6.716。PPO 的优势主要体现在环境总奖励，500 步中更频繁的小批次回传可以提高该指标。若目标为尽快完成全部上传，优先选择有绕障的贪心策略。以上为 JAX 重建实测，未加载旧框架权重。
