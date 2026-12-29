# h/i-MADRL · 双机双车在真实校园路网协同采集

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
