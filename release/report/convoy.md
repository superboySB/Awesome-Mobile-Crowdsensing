# 多机多车逐项对照

每种设置使用 512 局，测试种子 891203。点击场景名查看逐局数据。响应率越高越好，等待时间包含未响应的请求。AoI 和等待均以 15 秒的时隙为单位。最后一列是每局结束时耗尽电量的设备数均值。

具体方法、初始电量与选模流程见[多机多车实验](../../docs/convoy.md)。Relay 和 Mixed 对三个训练种子取均值，Relay73 单列同种子比较。其他模型均使用一个训练种子。切换场景时请求数、任务负载或布车可能改变。

[完整统计 JSON](convoy.json) · [汇总 CSV](convoy.csv) · [配对差值](#配对差值)

### [4d4c-nearest](convoy-4d4c-nearest/episodes.csv)

[几何可达上限](convoy-4d4c-nearest/reach.json)为 99.36%。[环境、模型和设备](convoy-4d4c-nearest/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|96.60%|7.99|7.81|1736.1|0.1|0.00|
|Long|96.62%|6.60|7.29|1482.3|0.0|0.00|

### [4d4c-relay](convoy-4d4c-relay/episodes.csv)

[几何可达上限](convoy-4d4c-relay/reach.json)为 99.36%。[环境、模型和设备](convoy-4d4c-relay/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.74%|6.11|7.93|1806.3|0.0|0.00|
|Long|99.05%|4.71|7.44|1565.7|0.0|0.00|
|Relay|99.00%|4.34|7.23|1454.8|0.0|0.00|
|Mixed|98.99%|4.59|7.47|1495.2|0.0|0.00|
|Relay73|99.00%|4.31|7.23|1465.1|0.0|0.00|

### [4d4c-peers](convoy-4d4c-peers/episodes.csv)

[几何可达上限](convoy-4d4c-peers/reach.json)为 99.36%。[环境、模型和设备](convoy-4d4c-peers/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Peers|98.99%|4.06|7.05|1444.9|0.0|0.00|

### [6d3c-nearest](convoy-6d3c-nearest/episodes.csv)

[几何可达上限](convoy-6d3c-nearest/reach.json)为 99.38%。[环境、模型和设备](convoy-6d3c-nearest/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|95.61%|9.31|7.81|2217.3|0.0|0.00|
|Long|93.60%|9.87|7.30|2012.8|0.0|0.00|
|Native|96.43%|7.99|7.16|2172.4|0.0|0.00|
|MAPPO|90.69%|12.77|7.30|2215.5|28.4|0.00|

### [6d3c-relay](convoy-6d3c-relay/episodes.csv)

[几何可达上限](convoy-6d3c-relay/reach.json)为 99.38%。[环境、模型和设备](convoy-6d3c-relay/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.31%|6.93|7.81|2266.8|0.0|0.00|
|Long|98.84%|5.79|7.58|2092.0|0.0|0.00|
|Native|98.65%|5.72|7.45|2229.0|0.0|0.00|
|MAPPO|96.43%|8.98|7.40|2260.3|15.9|0.00|
|NativeRelay|98.97%|5.03|7.18|2060.7|0.0|0.00|
|Relay|97.12%|6.65|7.10|2037.3|0.0|0.00|
|Mixed|98.71%|5.63|7.47|2050.0|0.0|0.00|
|Relay73|96.96%|6.81|7.07|2047.5|0.1|0.00|

### [6d3c-peers](convoy-6d3c-peers/episodes.csv)

[几何可达上限](convoy-6d3c-peers/reach.json)为 99.38%。[环境、模型和设备](convoy-6d3c-peers/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Peers|95.59%|7.67|6.92|2034.8|0.0|0.00|

### [8d8c-nearest](convoy-8d8c-nearest/episodes.csv)

[几何可达上限](convoy-8d8c-nearest/reach.json)为 99.47%。[环境、模型和设备](convoy-8d8c-nearest/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.06%|5.37|7.26|3527.2|0.0|0.00|
|Long|98.10%|4.73|7.16|3080.7|0.0|0.00|
|Native|98.43%|3.57|6.79|2645.2|0.0|0.00|

### [8d8c-relay](convoy-8d8c-relay/episodes.csv)

[几何可达上限](convoy-8d8c-relay/reach.json)为 99.47%。[环境、模型和设备](convoy-8d8c-relay/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|99.12%|4.39|7.17|3632.2|0.0|0.00|
|Long|99.21%|3.98|7.12|3189.3|0.0|0.00|
|Native|99.05%|3.20|6.85|2691.5|0.0|0.00|
|Relay|99.20%|3.62|7.12|3081.1|0.0|0.00|
|Mixed|99.24%|3.61|7.17|2963.0|0.1|0.00|
|Relay73|99.24%|3.51|7.04|3132.5|0.1|0.00|

### [8d8c-peers](convoy-8d8c-peers/episodes.csv)

[几何可达上限](convoy-8d8c-peers/reach.json)为 99.47%。[环境、模型和设备](convoy-8d8c-peers/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Peers|99.18%|3.43|7.01|3165.1|0.0|0.00|

### [5d2c-nearest](convoy-5d2c-nearest/episodes.csv)

[几何可达上限](convoy-5d2c-nearest/reach.json)为 99.35%。[环境、模型和设备](convoy-5d2c-nearest/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|90.92%|13.95|9.40|1806.6|0.0|0.00|
|Long|85.33%|16.51|9.61|1703.9|0.0|0.00|

### [5d2c-relay](convoy-5d2c-relay/episodes.csv)

[几何可达上限](convoy-5d2c-relay/reach.json)为 99.35%。[环境、模型和设备](convoy-5d2c-relay/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|96.13%|10.85|10.27|1833.8|0.0|0.00|
|Long|97.02%|9.66|10.85|1740.9|0.0|0.00|
|Relay|91.50%|12.17|9.65|1695.3|0.1|0.00|
|Mixed|95.23%|10.53|10.68|1737.6|0.0|0.00|
|Relay73|92.24%|12.22|9.62|1703.4|0.3|0.00|

### [5d2c-peers](convoy-5d2c-peers/episodes.csv)

[几何可达上限](convoy-5d2c-peers/reach.json)为 99.35%。[环境、模型和设备](convoy-5d2c-peers/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Peers|88.27%|13.43|9.40|1683.5|0.0|0.00|

### [closure1-prior](convoy-closure1-prior/episodes.csv)

[几何可达上限](convoy-closure1-prior/reach.json)为 97.44%。[环境、模型和设备](convoy-closure1-prior/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|95.08%|7.80|7.91|1665.4|0.0|0.00|
|Long|95.24%|6.84|7.29|1407.7|0.0|0.00|

### [closure1-routed](convoy-closure1-routed/episodes.csv)

[几何可达上限](convoy-closure1-routed/reach.json)为 97.44%。[环境、模型和设备](convoy-closure1-routed/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|96.19%|6.61|7.75|1697.7|0.0|0.00|
|Long|96.60%|5.74|7.20|1441.7|0.0|0.00|
|Relay|96.26%|5.71|7.20|1506.4|0.0|0.00|
|Mixed|96.54%|5.56|7.16|1503.7|0.8|0.00|
|Relay73|96.22%|5.70|7.15|1517.7|0.0|0.00|

### [closure1-coverage](convoy-closure1-coverage/episodes.csv)

[几何可达上限](convoy-closure1-coverage/reach.json)为 98.12%。[环境、模型和设备](convoy-closure1-coverage/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|94.27%|8.68|8.14|1568.7|0.0|0.00|
|Long|96.92%|6.49|8.07|1413.6|0.0|0.00|
|Relay|96.70%|5.95|7.84|1401.0|0.0|0.00|
|Mixed|97.17%|5.68|7.75|1407.6|0.1|0.00|
|Relay73|96.81%|5.81|7.76|1376.5|0.0|0.00|

### [closure2-prior](convoy-closure2-prior/episodes.csv)

[几何可达上限](convoy-closure2-prior/reach.json)为 88.43%。[环境、模型和设备](convoy-closure2-prior/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|85.90%|12.49|8.00|1829.4|0.0|0.00|
|Long|86.63%|11.85|7.50|1514.5|0.0|0.00|

### [closure2-routed](convoy-closure2-routed/episodes.csv)

[几何可达上限](convoy-closure2-routed/reach.json)为 88.43%。[环境、模型和设备](convoy-closure2-routed/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|87.09%|11.50|7.75|1824.8|0.0|0.00|
|Long|87.56%|10.96|7.34|1527.2|0.0|0.00|
|Relay|87.04%|11.02|7.43|1531.9|0.0|0.00|
|Mixed|87.53%|10.67|7.30|1359.8|0.1|0.00|
|Relay73|87.22%|10.91|7.36|1560.8|0.0|0.00|

### [closure2-coverage](convoy-closure2-coverage/episodes.csv)

[几何可达上限](convoy-closure2-coverage/reach.json)为 93.48%。[环境、模型和设备](convoy-closure2-coverage/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|91.84%|9.12|7.94|1758.5|0.0|0.00|
|Long|92.20%|8.44|7.43|1485.1|0.0|0.00|
|Relay|91.50%|8.68|7.72|1524.8|0.0|0.00|
|Mixed|92.29%|8.04|7.36|1341.5|0.1|0.00|
|Relay73|91.63%|8.71|7.88|1554.4|0.0|0.00|

### [closure3-prior](convoy-closure3-prior/episodes.csv)

[几何可达上限](convoy-closure3-prior/reach.json)为 92.82%。[环境、模型和设备](convoy-closure3-prior/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|89.67%|10.58|8.23|1505.8|0.0|0.00|
|Long|89.72%|10.56|7.60|1396.0|0.0|0.00|

### [closure3-routed](convoy-closure3-routed/episodes.csv)

[几何可达上限](convoy-closure3-routed/reach.json)为 92.82%。[环境、模型和设备](convoy-closure3-routed/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|91.30%|9.16|7.84|1521.1|0.0|0.00|
|Long|91.27%|9.13|7.39|1414.9|0.0|0.00|
|Relay|90.87%|8.91|7.63|1442.4|0.0|0.00|
|Mixed|91.07%|8.88|7.46|1413.0|0.0|0.00|
|Relay73|90.95%|8.87|7.67|1450.3|0.0|0.00|

### [closure3-coverage](convoy-closure3-coverage/episodes.csv)

[几何可达上限](convoy-closure3-coverage/reach.json)为 93.67%。[环境、模型和设备](convoy-closure3-coverage/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|91.90%|9.32|8.11|1503.0|0.0|0.00|
|Long|91.93%|9.04|7.57|1401.0|0.0|0.00|
|Relay|91.74%|8.76|8.09|1428.5|0.0|0.00|
|Mixed|92.07%|8.56|7.87|1394.7|0.0|0.00|
|Relay73|91.87%|8.71|8.07|1436.6|0.0|0.00|

### [160kj-plain](convoy-160kj-plain/episodes.csv)

[几何可达上限](convoy-160kj-plain/reach.json)为 99.36%。[环境、模型和设备](convoy-160kj-plain/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|66.43%|15.94|17.35|1238.2|7.2|5.81|
|Long|74.93%|12.90|18.52|1072.3|5.0|4.19|
|Relay|70.68%|13.30|16.83|996.9|3.9|4.06|
|Mixed|73.45%|12.65|13.88|1084.4|4.6|4.24|
|Relay73|76.07%|12.57|16.25|1078.5|4.3|4.13|

### [160kj-reserve](convoy-160kj-reserve/episodes.csv)

[几何可达上限](convoy-160kj-reserve/reach.json)为 99.36%。[环境、模型和设备](convoy-160kj-reserve/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|97.50%|7.11|8.22|1703.9|544.4|0.00|
|Long|98.85%|5.78|7.79|1546.9|540.6|0.00|
|Relay|98.82%|5.43|7.56|1436.8|540.1|0.00|
|Mixed|97.98%|6.07|7.80|1502.6|540.2|0.00|
|Relay73|98.87%|5.34|7.50|1466.2|540.3|0.00|

### [220kj-plain](convoy-220kj-plain/episodes.csv)

[几何可达上限](convoy-220kj-plain/reach.json)为 99.36%。[环境、模型和设备](convoy-220kj-plain/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|81.35%|10.79|10.62|1548.8|1.7|4.06|
|Long|85.63%|9.03|10.56|1333.7|3.0|4.00|
|Relay|79.36%|9.85|10.23|1213.3|1.8|4.00|
|Mixed|88.09%|8.14|9.56|1308.6|4.0|4.00|
|Relay73|80.83%|9.87|10.17|1253.1|1.6|4.00|

### [220kj-reserve](convoy-220kj-reserve/episodes.csv)

[几何可达上限](convoy-220kj-reserve/reach.json)为 99.36%。[环境、模型和设备](convoy-220kj-reserve/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.60%|6.15|8.01|1771.1|350.1|0.00|
|Long|99.00%|4.99|7.58|1547.4|351.1|0.00|
|Relay|98.91%|4.57|7.35|1426.3|351.7|0.00|
|Mixed|98.75%|4.96|7.60|1480.3|349.4|0.00|
|Relay73|98.94%|4.52|7.33|1443.8|352.4|0.00|

### [static-421](convoy-static-421/episodes.csv)

[几何可达上限](convoy-static-421/reach.json)为 99.36%。[环境、模型和设备](convoy-static-421/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.93%|5.43|15.25|1890.5|0.0|0.00|
|Long|99.15%|4.56|15.02|1573.9|0.0|0.00|
|Relay|98.95%|4.41|17.45|1573.0|0.0|0.00|
|Mixed|99.12%|4.42|15.41|1642.8|0.0|0.00|
|Relay73|99.00%|4.49|18.30|1680.7|0.1|0.00|

### [static-422](convoy-static-422/episodes.csv)

[几何可达上限](convoy-static-422/reach.json)为 99.36%。[环境、模型和设备](convoy-static-422/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.97%|5.29|15.69|1884.2|0.0|0.00|
|Long|99.09%|4.45|15.89|1574.2|0.0|0.00|
|Relay|98.84%|4.58|19.37|1637.8|0.0|0.00|
|Mixed|98.98%|4.73|17.31|1687.5|0.0|0.00|
|Relay73|98.92%|4.62|20.45|1774.3|0.0|0.00|

### [static-423](convoy-static-423/episodes.csv)

[几何可达上限](convoy-static-423/reach.json)为 99.36%。[环境、模型和设备](convoy-static-423/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|98.95%|5.46|16.82|1909.6|0.0|0.00|
|Long|99.13%|4.57|17.09|1585.1|0.0|0.00|
|Relay|98.89%|4.59|18.04|1578.7|0.0|0.00|
|Mixed|99.13%|4.50|17.47|1649.0|0.0|0.00|
|Relay73|98.99%|4.70|19.25|1636.2|0.0|0.00|

### [surge](convoy-surge/episodes.csv)

[几何可达上限](convoy-surge/reach.json)为 67.83%。[环境、模型和设备](convoy-surge/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|60.31%|26.95|38.70|1674.7|3.8|0.00|
|Long|64.06%|24.73|36.13|1605.5|0.0|0.00|
|Relay|58.27%|28.88|41.98|1644.3|1.1|0.00|
|Mixed|49.60%|32.84|42.20|1604.8|0.0|0.00|
|Relay73|59.26%|28.59|42.35|1668.7|1.0|0.00|

### [surge-6d1c](convoy-surge-6d1c/episodes.csv)

[几何可达上限](convoy-surge-6d1c/reach.json)为 42.98%。[环境、模型和设备](convoy-surge-6d1c/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|38.99%|38.09|12.80|1866.9|4.8|0.00|
|Long|39.46%|37.84|12.55|1823.6|0.0|0.00|
|Relay|36.61%|39.35|15.24|1805.6|0.4|0.00|
|Mixed|38.96%|37.98|12.95|1823.8|2.8|0.00|
|Relay73|36.41%|39.66|16.43|1810.9|1.3|0.00|

### [surge-4d3c](convoy-surge-4d3c/episodes.csv)

[几何可达上限](convoy-surge-4d3c/reach.json)为 86.99%。[环境、模型和设备](convoy-surge-4d3c/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|83.13%|13.84|8.44|1472.7|0.0|0.00|
|Long|83.61%|13.29|7.99|1396.9|0.0|0.00|
|Relay|82.47%|13.63|8.88|1440.3|0.0|0.00|
|Mixed|82.57%|13.67|8.18|1452.1|0.0|0.00|
|Relay73|82.73%|13.66|8.78|1455.8|0.0|0.00|

### [surge-3d4c](convoy-surge-3d4c/episodes.csv)

[几何可达上限](convoy-surge-3d4c/reach.json)为 93.52%。[环境、模型和设备](convoy-surge-3d4c/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|90.89%|10.25|9.64|1244.7|0.0|0.00|
|Long|91.40%|9.66|8.77|1127.6|0.0|0.00|
|Relay|90.71%|9.69|10.35|1146.9|0.0|0.00|
|Mixed|90.91%|9.57|9.53|1114.6|0.1|0.00|
|Relay73|91.02%|9.57|10.14|1160.0|0.0|0.00|

### [surge-2d5c](convoy-surge-2d5c/episodes.csv)

[几何可达上限](convoy-surge-2d5c/reach.json)为 96.36%。[环境、模型和设备](convoy-surge-2d5c/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|92.34%|9.47|13.24|1131.7|0.0|0.00|
|Long|89.34%|11.09|13.31|1012.9|0.0|0.00|
|Relay|92.56%|9.19|13.86|1048.4|0.3|0.00|
|Mixed|90.14%|10.45|12.63|1050.7|0.4|0.00|
|Relay73|92.85%|9.11|13.28|1075.3|0.0|0.00|

### [surge-1d6c](convoy-surge-1d6c/episodes.csv)

[几何可达上限](convoy-surge-1d6c/reach.json)为 97.14%。[环境、模型和设备](convoy-surge-1d6c/summary.json)

|模型|响应率|等待|AoI|用电 kJ|补入 kJ|终局耗尽台数|
|---|---:|---:|---:|---:|---:|---:|
|Field|77.75%|17.62|22.31|976.2|0.9|0.00|
|Long|66.33%|23.13|23.66|789.0|0.0|0.00|
|Relay|79.06%|17.04|25.00|873.1|3.8|0.00|
|Mixed|69.53%|21.38|20.90|806.4|1.8|0.00|
|Relay73|80.26%|16.72|23.98|863.9|0.0|0.00|

## 配对差值

各项差值均为右侧减左侧。前两列的斜线分隔场景与模型。响应率以百分点计，括号内为 95% 配对重抽样区间。区间只覆盖测试场景的抽样差异。

|基准|对照|响应率变化|等待变化|AoI 变化|用电变化 kJ|
|---|---|---:|---:|---:|---:|
|4d4c-nearest / Field|4d4c-relay / Field|+2.15 (+1.82, +2.48)|-1.88|+0.12|+70.2|
|4d4c-relay / Field|4d4c-relay / Relay|+0.26 (+0.14, +0.38)|-1.77|-0.71|-351.6|
|4d4c-nearest / Field|4d4c-relay / Relay|+2.41 (+2.08, +2.73)|-3.65|-0.59|-281.4|
|4d4c-relay / Relay|4d4c-relay / Mixed|-0.01 (-0.09, +0.07)|+0.24|+0.25|+40.5|
|4d4c-relay / Relay73|4d4c-peers / Peers|-0.01 (-0.12, +0.10)|-0.25|-0.18|-20.2|
|6d3c-nearest / Field|6d3c-relay / Field|+2.69 (+2.34, +3.05)|-2.37|-0.01|+49.5|
|6d3c-relay / Field|6d3c-relay / Relay|-1.19 (-1.45, -0.94)|-0.29|-0.70|-229.5|
|6d3c-nearest / Field|6d3c-relay / Relay|+1.50 (+1.12, +1.89)|-2.66|-0.71|-180.0|
|6d3c-relay / Relay|6d3c-relay / Mixed|+1.60 (+1.40, +1.80)|-1.02|+0.37|+12.7|
|6d3c-relay / Relay73|6d3c-peers / Peers|-1.37 (-1.84, -0.90)|+0.87|-0.15|-12.7|
|6d3c-nearest / Native|6d3c-relay / NativeRelay|+2.54 (+2.24, +2.84)|-2.96|+0.02|-111.7|
|6d3c-relay / Native|6d3c-relay / NativeRelay|+0.32 (+0.17, +0.47)|-0.69|-0.27|-168.3|
|6d3c-relay / Relay73|6d3c-relay / NativeRelay|+2.01 (+1.68, +2.35)|-1.77|+0.11|+13.2|
|8d8c-nearest / Field|8d8c-relay / Field|+1.06 (+0.91, +1.22)|-0.98|-0.09|+105.0|
|8d8c-relay / Field|8d8c-relay / Relay|+0.08 (+0.02, +0.14)|-0.78|-0.06|-551.2|
|8d8c-nearest / Field|8d8c-relay / Relay|+1.14 (+1.00, +1.29)|-1.76|-0.15|-446.2|
|8d8c-relay / Relay|8d8c-relay / Mixed|+0.04 (+0.00, +0.07)|-0.01|+0.05|-118.1|
|8d8c-relay / Relay73|8d8c-peers / Peers|-0.06 (-0.11, +0.00)|-0.08|-0.03|+32.6|
|5d2c-nearest / Field|5d2c-relay / Field|+5.21 (+4.47, +5.95)|-3.10|+0.87|+27.2|
|5d2c-relay / Field|5d2c-relay / Relay|-4.63 (-5.29, -3.98)|+1.32|-0.62|-138.5|
|5d2c-nearest / Field|5d2c-relay / Relay|+0.58 (-0.25, +1.40)|-1.78|+0.25|-111.3|
|5d2c-relay / Relay|5d2c-relay / Mixed|+3.73 (+3.09, +4.38)|-1.64|+1.03|+42.3|
|5d2c-relay / Relay73|5d2c-peers / Peers|-3.97 (-5.16, -2.78)|+1.22|-0.22|-19.9|
|closure1-prior / Field|closure1-routed / Field|+1.11 (+0.80, +1.44)|-1.19|-0.16|+32.3|
|closure1-routed / Relay|closure1-coverage / Relay|+0.44 (+0.20, +0.67)|+0.24|+0.65|-105.4|
|closure1-prior / Field|closure1-coverage / Relay|+1.62 (+1.28, +1.98)|-1.85|-0.07|-264.4|
|closure1-coverage / Relay|closure1-coverage / Mixed|+0.47 (+0.33, +0.63)|-0.27|-0.09|+6.5|
|closure2-prior / Field|closure2-routed / Field|+1.19 (+0.80, +1.59)|-0.99|-0.25|-4.7|
|closure2-routed / Relay|closure2-coverage / Relay|+4.46 (+4.00, +4.93)|-2.34|+0.29|-7.0|
|closure2-prior / Field|closure2-coverage / Relay|+5.60 (+5.01, +6.19)|-3.81|-0.28|-304.6|
|closure2-coverage / Relay|closure2-coverage / Mixed|+0.79 (+0.63, +0.95)|-0.64|-0.36|-183.4|
|closure3-prior / Field|closure3-routed / Field|+1.64 (+1.29, +1.98)|-1.43|-0.39|+15.3|
|closure3-routed / Relay|closure3-coverage / Relay|+0.87 (+0.49, +1.27)|-0.15|+0.46|-13.9|
|closure3-prior / Field|closure3-coverage / Relay|+2.07 (+1.59, +2.56)|-1.83|-0.14|-77.3|
|closure3-coverage / Relay|closure3-coverage / Mixed|+0.33 (+0.18, +0.48)|-0.20|-0.21|-33.8|
|160kj-plain / Field|160kj-reserve / Field|+31.06 (+30.28, +31.85)|-8.82|-9.13|+465.7|
|160kj-plain / Relay|160kj-reserve / Relay|+28.14 (+27.58, +28.71)|-7.87|-9.28|+439.8|
|160kj-plain / Mixed|160kj-reserve / Mixed|+24.53 (+23.96, +25.12)|-6.58|-6.08|+418.2|
|220kj-plain / Field|220kj-reserve / Field|+17.24 (+16.55, +17.96)|-4.64|-2.61|+222.3|
|220kj-plain / Relay|220kj-reserve / Relay|+19.55 (+19.04, +20.04)|-5.28|-2.89|+213.0|
|220kj-plain / Mixed|220kj-reserve / Mixed|+10.66 (+10.14, +11.19)|-3.18|-1.96|+171.7|
|static-421 / Field|static-421 / Relay|+0.02 (-0.10, +0.16)|-1.01|+2.20|-317.5|
|static-421 / Relay|static-421 / Mixed|+0.18 (+0.11, +0.24)|+0.01|-2.04|+69.8|
|static-422 / Field|static-422 / Relay|-0.13 (-0.24, -0.02)|-0.71|+3.67|-246.5|
|static-422 / Relay|static-422 / Mixed|+0.14 (+0.05, +0.23)|+0.16|-2.05|+49.7|
|static-423 / Field|static-423 / Relay|-0.06 (-0.17, +0.05)|-0.87|+1.22|-330.9|
|static-423 / Relay|static-423 / Mixed|+0.24 (+0.16, +0.33)|-0.10|-0.57|+70.3|
|surge / Field|surge / Relay|-2.03 (-2.81, -1.22)|+1.94|+3.28|-30.4|
|surge / Relay|surge / Mixed|-8.68 (-9.30, -8.03)|+3.96|+0.22|-39.5|
|surge / Relay|surge-6d1c / Relay|-21.66 (-22.67, -20.63)|+10.46|-26.74|+161.3|
|surge / Relay|surge-4d3c / Relay|+24.19 (+23.34, +25.07)|-15.25|-33.10|-204.0|
|surge / Relay|surge-3d4c / Relay|+32.44 (+31.60, +33.30)|-19.19|-31.63|-497.4|
|surge / Relay|surge-2d5c / Relay|+34.29 (+33.40, +35.18)|-19.69|-28.12|-595.9|
|surge / Relay|surge-1d6c / Relay|+20.79 (+19.47, +22.15)|-11.84|-16.98|-771.2|
