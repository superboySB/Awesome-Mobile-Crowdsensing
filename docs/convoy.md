# 多机多车的训练与配对评测

[返回主线](../README.md) · [34 组逐局报告与配对差值](../release/report/convoy.md) · [发布的长训模型](../release/long) · [查看充电回放](../showcase/replay.mp4)

## 先复算，再训练

在仓库根目录构建 [CPU 镜像](../Dockerfile)。先用已提交的策略做推理，已有权重无需下载。

```bash
./mcs-docker build
./replay-task
./mcs-docker -m mcs.recording jax --regenerated runs/replay-check

# 复测四机四车。将 --case 改为 6d3c-relay 或 8d8c-relay 可切换队形
./mcs-docker -m mcs.convoy --case 4d4c-relay --out runs/check
```

[录屏](../showcase/replay.mp4)只比较一局。初始电量降到 160 kJ，路网 2 使用预部署，四机四车的策略权重在左右两栏相同。左侧额外启用低电量返航，右侧仍能自行选择充电。红圈表示电量耗尽，绿圈表示正在补能。打开 `runs/replay-check/replay.html` 可切换旧模型与贪心策略。[逐步动作、能量、链路及汇总](../showcase/trace.json)同时列出每种策略的派单方式和权重哈希。该局固定种子 513401，单独录制，未计入下方的 512 局比较。

两段队形对照同样使用种子 513401。配置为路网 0、359.64 kJ 电池、就近派单，车辆按连通区域预部署。6 机 3 车比较两种学习器，8 机 8 车比较同一学习器在两种训练队形下的表现。图中左右两栏共享同一局场景，不能跨图逐项配对。

| 6 机 3 车 · MA-BPTT 与 MAPPO | 8 机 8 车 · 专训与直接迁移 |
|---|---|
| [![6 机 3 车](../showcase/6d3c/replay.gif)](../showcase/6d3c/replay.mp4) | [![8 机 8 车](../showcase/8d8c/replay.gif)](../showcase/8d8c/replay.mp4) |
| [MP4](../showcase/6d3c/replay.mp4) · [交互回放](../showcase/6d3c/replay.html) · [动作和指标](../showcase/6d3c/trace.json) | [MP4](../showcase/8d8c/replay.mp4) · [交互回放](../showcase/8d8c/replay.html) · [动作和指标](../showcase/8d8c/trace.json) |

需要重建 MP4 时，额外构建[录屏镜像](../docker/record/Dockerfile)。脚本在断网的 Chromium 容器中操作时间轴，用 FFmpeg 编码，输出到 `runs/movie`。不同浏览器版本可能改变像素和编码结果。重现性检查直接比对 CPU 推理生成的轨迹和 HTML。

```bash
scripts/record.sh build
scripts/record.sh runs/replay-check runs/movie
for fleet in 6d3c 8d8c; do
    BACKEND=cpu ./mcs-docker -m mcs.showcase --fleet "$fleet" --out "runs/$fleet"
    cmp "showcase/$fleet/trace.json" "runs/$fleet/trace.json"
    cmp "showcase/$fleet/replay.html" "runs/$fleet/replay.html"
    scripts/record.sh "runs/$fleet" "runs/movie/$fleet"
done
```

长训使用一张显式指定的卡。下例的 0 指本机使用者选定的可用卡。镜像需要已有的 NVIDIA 驱动和 Docker GPU 支持。多个独立实验可用不同的 `GPU` 值并行跑，输出目录不能重复。

```bash
export BACKEND=gpu GPU=0
./mcs-docker build

# 用发布权重复算全部 34 种条件，自动生成 runs/report/convoy.json
./mcs-docker -u -m mcs.convoy

# 先单独重训一项，重复运行会从最近的检查点恢复
scripts/train_convoy.sh 4d4c relay 73

# 继续完成全部长训，再用新权重复算
scripts/train_convoy.sh
./mcs-docker -u -m mcs.convoy --root runs --out runs/retrained
```

[训练脚本](../scripts/train_convoy.sh)写入 `runs/long/`。每组都有训练配置、验证曲线、TensorBoard 事件、计时、最优 actor 和本地恢复检查点。正式评测中的 Field 固定引用上一轮 [4 机 4 车 PG8](../release/field/pg8/31)。复算旧实验的方法见[原始完整链路](../README.md#完整链路与封路测试)。如需更换它，应另行声明对照权重。不要把自己训练的模型同仓库的发布哈希混用。

## 模型如何选择

| 报告标签 | 训练内容 | 训练种子 |
|---|---|---|
| Field | 原有 4 机 4 车，中心附近随机出发，3000 次更新 | 31 |
| Long | 4 机 4 车，从道路连通区域出发，就近派单 | 73 |
| Native | 针对 6 机 3 车或 8 机 8 车分别训练，就近派单 | 73 |
| NativeRelay | 针对 6 机 3 车训练，采用与 Relay 一致的协同派单 | 73 |
| MAPPO | 针对 6 机 3 车训练，集中式价值、共享 actor | 73 |
| Relay | 4 机 4 车，用可达中继车辆和空中响应者协同派单 | 31、73、211 |
| Peers | 重训 Relay 的种子 73，改为观测最近其他成员的距离 | 73 |
| Mixed | 4 种任务交替更新同一个 actor 和 Adam 状态 | 31、73、211 |

除 MAPPO 外都用 MA-BPTT，团队策略梯度权重为 8。Long、Native、NativeRelay、MAPPO、Relay 和 Peers 每组训练 10,000 次更新，每批 128 局。每 200 次更新在种子 80317 的 256 个场景计算固定业务评分。每局 120 步，每个模型共 1.536 亿个团队时隙。任务是离散的仿真决策，团队时隙的计数不再乘以智能体数量。

[混合训练](../mcs/mixed.py)每组 12,000 次更新，每批 96 局。依次轮换路网 0 的 4 机 4 车、路网 1 的 6 机 3 车、路网 2 的 3 机 5 车、路网 0 的 220 kJ 四机四车。其余电池为 359.64 kJ。每组 1.3824 亿个团队时隙。训练中未开启自动返航。不同队形分别编译，不补齐虚拟车辆。均用八个子信道，每批请求数为队伍人数减一，四组依次为 7、8、7、7。Mixed 用 `coverage` 布车，Relay 用 `connected`。常规测试统一使用 `connected`。两种训练的总时隙和布车方式也有差异，不能把效果单独归因于混合任务。共用一个按候选动作打分的网络和优化器历史。每 200 次更新在各自的 128 个验证场景上取四组业务评分等权平均，包括训练前的第 0 次验证。恢复时从上次更新序号确定下一种任务。

## 控制器和场景

- **派单**。默认 `--dispatch nearest` 按距离、速度、等待时间和当前中继位置作一次匹配。`--dispatch relay` 在 KAIST 路网上分别匹配无人机和车辆。每辆车只查询自己所在连通区域内的节点。对车辆在任一可达节点都无法支援的请求，派单器不分配这辆车。其他成员仍可顺路完成任务。派单提供观测特征，不直接传送数据。
- **布车**。默认中心附近随机出发。`--staging connected` 将车放在至少有三个节点的道路区域，避开充电区。`--staging coverage` 也避开充电区，但允许孤立节点作为固定中继。在均匀 40×40 网格上给可达范围及离边缘有余量的位置更高权重。布车只读取静态地图和站点。提前部署成本没有纳入用电统计。可达上限按与逐局评测相同的随机键、起点、应急位置复算，只考虑几何距离。
- **低电量控制**。`--reserve` 需要 KAIST 的 `--pd --charging`。电量不足以覆盖余下时隙、且接近预计到站预算时，执行器枚举两步 PD 动作，到站后充电到目标水平。每次只执行第一步，下一时隙重新规划。电池上限、动作合法性、时间成本和充电时不能服务的规则不变。车辆会预留维持怠速所需的电量。它不保证任意状态都能返航。
- **观测版本**。旧模型的第 7 个输入同时计入自身到候选终点的距离和最近异类队友距离，排除了同类队友。`--peers` 排除自身，保留其他成员。比较 Peers 与 Relay73 时只用相同的训练种子。权重读取器拒绝把两个版本混用。旧模型仍按原始输入评测。
- **用电**。`energy` 是移动和驻留消耗的总 kJ，`recharged` 是实际补入电池的 kJ。`charging` 累计所有设备的充电时隙，`depleted` 是终局电量为零的设备数量。`alive` 表示电量为正的设备占比在全局时间上的平均值，包含充电设备。`connected` 才会排除充电时隙并检查中继连通性。

## 统计边界

[评测程序](../mcs/convoy.py)对每个条件固定 512 个测试场景，种子 891203 按场景编号派生。同一对照的任务、起点、事件和信道配置一致。布车对照有意改变车辆起点。每组先在同一场景对各训练种子等权平均，再对 512 个场景求均值。差值区间用 10,000 次场景配对重抽样，固定重抽样种子 2081。区间描述这些已训练权重在该场景分布上的不确定性，未估计重新训练的方差。验证时额外核算权重对应的标签、能量守恒、可达上限与逐局得分。

常规评测与训练共用 KAIST 的 92 条移动轨迹。每局重新抽取无人机起点和请求，同一条件下的车辆预部署位置固定。`static-421` 至 `static-423` 改为三套未训练过的随机固定位置，不能据此推断跨城移动用户表现。`surge` 在从未用于混合训练的路网 3 上使用 5 机 2 车，批次间隔由 30 步缩短到 20 步。参数和部署规则在同一组输入下固定，不读取未来请求。

首次评测中，`surge` 的几何上限为 67.83%。追加五组实验覆盖其余七台设备的空地配比，例如 `--case surge-3d4c`。同一局使用相同请求序列。车数变化时重新按覆盖范围布车，不能假设各组共用原来的中继点。其余四机四车场景不受影响。全部 34 组报告可用 `./mcs-docker -m mcs.convoy --case summary` 从 `runs/report/` 下的逐局记录重新汇总。
