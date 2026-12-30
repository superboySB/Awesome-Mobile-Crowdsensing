# 在地图上看一次感知任务

[KAIST 双策略录屏](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax/showcase/replay.mp4) · [旧金山双策略录屏](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax/showcase/sf/replay.mp4) · [分支视频目录](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/blob/jax/docs/gallery.md) · [旧版审计](legacy.md)

先看左边一架飞机和一辆车。青色轨迹是无人机，橙色轨迹是车。蓝色虚线连到这一时隙成功服务的目标，紫色虚线指向实际中继。暂停后开关“路网”，可以把作为背景的街道与车辆动作可走的边分开看。开关“底图”不改变仿真。切换“人流轨迹”可看最近 12 步的位置变化。滚轮缩放、拖动平移、两栏同步。悬停查看经纬度、电量或 AoI，点击下方指标曲线可跳回对应时刻。

GitHub 直接预览 HTML 会显示源码。下载单个 `replay.html`，用本地浏览器打开即可。地图、决策和播放脚本都在文件内。只看过程可打开同目录的 `replay.mp4`。视频来自 Chromium 对真实推理记录逐步定位后的录屏，轨迹线连接决策采样点。

## 各任务的坐标和道路约束

| 实验 | 空间数据 | 如何读图 |
|---|---|---|
| [JAX · KAIST](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax/showcase) | 92 位移动用户、原版 GraphML、四组道路条件 | 地面车沿细分后的道路移动。蓝灰色是可走的边，红色虚线是本局封闭的边。飞机执行飞行、能量与通信约束 |
| [JAX · San Francisco](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax/showcase/sf) | 536 条移动轨迹、[市政单行道和路口](sf-roads.md)、九个禁飞矩形 | 车每步只能进入出邻居或等待。切换 MA-BPTT 和 MAPPO 可对照路网专训与直接迁移。应急点仍按原实验在整个矩形内随机生成，可能出现在水面 |
| [hi-MADRL](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-hi-madrl) | NCSU、Purdue 的校园图和任务点 | 跟踪双机双车的路径、采集量和中继分配。首页展示 NCSU，分支提供两校运行入口 |
| [Human–Drone](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-human-drone-sc) | 校园行人、建筑多边形、充电站 | 看六机调度和人流变化，按 25 米网格显示人数，保护行人隐私 |
| [GCRL](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-gcrl-min-aoi) | 校园行人网格与预测位置 | 对比实测格、预测格及无人机覆盖。空间分辨率受原始网格限制 |
| [DisasterVC](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-disastervc) | KAIST 归一化点位、12 × 12 地面网格和四层空域 | 旋转斜视图、切换道路和楼体。底图提供方位，楼体及无线遮挡由仿真生成 |
| [UCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-drl-ucs-aoi-threshold/showcase/sf) | 旧金山 251 个归一化点位，北京 244 个局部点位 | 旧金山可切换地理参照和原始等比场景。两轴分别缩放，不能据此量取街区距离。北京缺少可靠经纬度边界，沿用局部图 |
| [PosVCS](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-madrl-posvcs) | 室内 F3、F4 标注图和可通行网络 | 对照两层楼的走廊、电梯和五车巡检，用原图像素坐标定位 |
| [AttConvLSTM](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-attconvlstm) | 旧金山 32 × 32 跨格流量 | 对照流入、流出、预测和误差 |
| [t-LocPred](https://github.com/superboySB/Awesome-Mobile-Crowdsensing/tree/jax-time-aware-location-prediction) | Stockholm 签到区域 | 按当地日期看首站分布及预测误差，公开回放聚合为 8 × 8 大区 |

CEWS、EC3、eFresh、FreshMCS、MTVCS、E-Divert、EDICS 和 JPPO-ConvNTM 使用任务自己的局部坐标、障碍和采集点。MTVCS 的最短路图由可行动作组成。DRL-SIM 模拟社交激励，SIMS 预测商品兴趣。这十项没有可核实的经纬度锚点，保留原生场景。

## MovingPandas 和 Folium 的工作现在在哪里

| 原先的环节 | 现在的实现 |
|---|---|
| 以用户和时间组织轨迹、计算位移和速度 | [mcs/tracks.py](../mcs/tracks.py) 用 NumPy 按列名取米坐标，按时间和 ID 排序，检查每 15 秒每个 ID 恰有一条记录。保留源 ID 与 Unix 时间戳，支持分段路程和速度 |
| 准备环境、路口和空间查询 | [mcs/data.py](../mcs/data.py) 生成时间 × 用户 × 双坐标张量、路段和邻接表。[mcs/world.py](../mcs/world.py) 用 JAX 按角色求合法终点和服务范围 |
| 逐步记录车辆、飞行器和用户 | [mcs/episode.py](../mcs/episode.py) 通过 `lax.scan` 执行策略，`vmap` 并行评测。打开 trace 后记录每一步状态、动作、采集与中继。底图和浏览器都在训练循环之外 |
| 回到经纬度、输出 GIS 图层 | [mcs/replay.py](../mcs/replay.py) 先核验车辆节点序列，再按西南、东北边界线性换算 WGS84。GeoJSON 内有相对秒数、分段速度、路程、电量、用户轨迹、道路、站点和实际连线。不可见时间段切开，避免连出虚假轨迹 |
| 时间播放器、底图与录屏 | [mcs/atlas.py](../mcs/atlas.py) 按任务边界裁切已配准的离线瓦片。浏览器用 SVG 或 Canvas 叠加任务图层，按帧播放。各论文入口在各自的 `./replay-task`，保留任务自己的原始采样间隔、动作和指标 |

例如，在已构建 CPU 镜像的分支中检查一条轨迹和两城的首末时刻。

```bash
./mcs-docker -c '
from mcs.tracks import read_tracks
for city in ("KAIST", "Sanfrancisco"):
    t = read_tracks(f"datasets/{city}/ground_trajs.csv")
    print(city, t.xy.shape, t.timestamps[[0, -1]], t.ids[0])
    print("metres", t.distance_m()[:, 0].sum(), "mean m/s", t.speed_mps()[:, 0].mean())
'
./mcs-docker -m pytest -q -p no:cacheprovider tests_jax/test_atlas.py tests_jax/test_sf_roads.py
```

基础仿真用原始米坐标推进，回放标注为该矩形上的线性经纬度。坐标对应误差和单行道例子见[街道数据说明](sf-roads.md)。历次采集、路网和地图快照可能相隔多年，临时道路、建筑和底图不一定重合。查看车能走哪里应以任务图层为准。

## 重建五张离线地图

回放和训练不需要联网。可选的[制图脚本](../scripts/build_atlas.sh)在 Docker 内解码矢量瓦片，将顶点从 Web Mercator 转回经纬度，按任务视窗栅格化并绘制水系、道路、建筑、地名和街名。五个窗口合计 53 张输入瓦片，下载并发为 3，缓存和产物均在项目 `runs/atlas/` 下。

```bash
scripts/build_atlas.sh
diff -qr mcs/maps runs/atlas/maps
```

[清单](../mcs/maps/index.json)记录源快照、每张瓦片 SHA-256、经纬度范围、图像尺寸和输出 SHA-256。默认读取固定快照，首次下载需要联网。上游轮换旧快照后仍可直接使用仓库中的 WebP。显式执行 `scripts/build_atlas.sh --latest` 可生成新版候选，需一起更新清单、地图和对应录屏。

底图来自 [OpenFreeMap](https://openfreemap.org/) · [© OpenMapTiles](https://openmaptiles.org/) · [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。OpenStreetMap 数据遵循 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)，独立的旧金山市政街道数据使用 [PDDL 1.0](https://opendatacommons.org/licenses/pddl/1-0/)。地图服务的署名和使用说明见 [OpenFreeMap Quick Start](https://openfreemap.org/quick_start/)。
