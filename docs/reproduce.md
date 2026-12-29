# eFresh · 双机采集与基站回传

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
