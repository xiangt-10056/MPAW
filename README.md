# MPAW — Mirror-Plane-Aware Adaptive Weighting

基于 [FAST-LIO](https://github.com/hku-mars/FAST_LIO) 的 ROS 1 镜面长廊定位实验实现。保留原始状态模型，通过独立扫描支持维护有限候选平面，结合扫描异常分数、证据时效和弱平移方向保护对点面观测连续降权。加权后的 Schur 信息用于选择测量子集和判断是否回退到全量更新。

- [激光观测与滤波更新](src/laserMapping.cpp)
- [时序证据及权重](include/MpawEvidence.hpp)
- [自适应测量预算](include/AdaptiveSchurBudget.hpp)
- [Mid-360 实验配置](config/mpaw.yaml)
- [完整实测结果、消融和失败案例](PAPER_READINESS.md)
- [解析镜面试验与原版轨迹比较](experiments/README.md)

## 编译和测试

在 Ubuntu 20.04、ROS Noetic、PCL 1.10 环境验证。需要 catkin、pcl_ros、Eigen、OpenMP、glog、Python 3 开发头文件。转换脚本使用 ROS rosbag 和 NumPy，轨迹评测器还需要 SciPy。包名沿用 fast_lio，请使用独立的工作空间。

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/mpaw_ws/src
cd ~/mpaw_ws
git clone -b codex/mpaw-temporal https://github.com/xiangt-10056/MPAW.git src/fast_lio
catkin_make -j2 -DPYTHON_EXECUTABLE=/usr/bin/python3
(cd build/fast_lio && ctest --output-on-failure)
/usr/bin/python3 -m unittest discover -s src/fast_lio/tests -v
source devel/setup.bash
```

## 使用的配置

实测配置的预算为 400 行，弱平移方向信息保留率为 0.90，镜面权重下限为 0.30。Mid-360 和两条 Hilti 走廊使用严格的相对信息保护。NTU VIRAL 的四条开发记录共用 [Ouster 配置](config/ntu_viral.yaml)，开启稠密观测条件。候选行超过 2,600（预算的 6.5 倍）且全量、子集的最小信息同时达标时才允许使用子集。对照用的 [严格保护配置](config/ntu_viral_strict.yaml) 保留在同一目录。其他设备应依据其标定和话题设置参数。

## 同一输入的四组回放

以下示例从工作空间根目录运行。Mid-360 转换器读取 `/livox/lidar` 的 `livox_ros_driver2/CustomMsg` 和 `/mavros/imu/data_raw`，输出包含线号及纳秒偏移的 PointCloud2。请使用录制设备对应的外参、话题和时间单位。已有兼容数据时跳过转换。

```bash
cd ~/mpaw_ws
source devel/setup.bash
WS="$PWD"
PKG="$WS/src/fast_lio"
BIN="$WS/devel/lib/fast_lio/fastlio_mapping"
OUT="$WS/experiment/flight"
/usr/bin/python3 "$PKG/tools/convert_mid360.py" flight_0.bag replay.bag
/usr/bin/python3 "$PKG/tools/replay_ablation.py" \
  --binary "$BIN" --bag replay.bag --config "$PKG/config/mpaw.yaml" \
  --output "$OUT" --expected 853 --rate 2 --clock-tail 10 \
  --conditions observe budget mirror mpaw
```

`853` 只适用于本文自录输入。每个条件新建目录并启用独立 ROS master，只回放指定雷达和 IMU 话题，尾段只发时钟。脚本核对输出数量、单调时间戳和逐帧审计。重跑时请使用新的输出目录。`--diagnostics` 另开候选选择追踪，本文主实验未开启它。

| 条件 | 自适应预算 | 镜面降权 | 用途 |
|---|---|---|---|
| observe | 关 | 关 | 保留检测过程的同程序对照 |
| budget | 开 | 关 | 仅测试预算 |
| mirror | 关 | 开 | 仅测试降权 |
| mpaw | 开 | 开 | 完整方法 |

单次交互运行可用 `roslaunch fast_lio mpaw.launch audit_dir:="$WS/audit"`，请先创建该目录。在另一终端执行 `rosbag play --clock replay.bag --topics /flight/mid360_points /mavros/imu/data_raw`。单独传 `weight:=1.0` 会保留预算，另外传 `budget_enabled:=false` 才对应 observe。输出为 `/Odometry`。每帧实际降权行数见 `mirror_ray.csv` 的 `weighted_rows`。

## 轨迹评测

```bash
/usr/bin/python3 "$PKG/tools/evaluate_trajectory.py" \
  --reference flight_0.bag --reference-topic /Odometry \
  --estimate observe="$OUT/observe/output.bag" \
  --estimate budget="$OUT/budget/output.bag" \
  --estimate mirror="$OUT/mirror/output.bag" \
  --estimate mpaw="$OUT/mpaw/output.bag" \
  --max-interpolation-gap 0.2 --rpe-seconds 1 5 10 \
  --output "$OUT/evaluation.json"
```

输入可以是 ROS 里程计、PoseStamped 或 TUM 八列文本。估计位置经机体系杆臂校正后做无尺度 SE(3) 对齐。只有位置参考时加 `--position-only`。Exp07 使用 `--grid reference`，其余序列用默认估计时刻。各序列的杆臂、插值上限、帧数、配置与输入校验值见[实验记录](results/paired_validation.json)。自录包中的机载里程计只能用于一致性比较。

以下示例使用解压后的 NTU VIRAL SBS_02 原始 bag。参考话题只供回放后的评测使用。

```bash
SBS="$WS/experiment/sbs_02"
BAG="$WS/sbs_02/sbs_02.bag"
/usr/bin/python3 "$PKG/tools/replay_ablation.py" \
  --binary "$BIN" --config "$PKG/config/ntu_viral.yaml" --bag "$BAG" \
  --expected 3728 --rate 2.5 --clock-tail 12 --output "$SBS"
/usr/bin/python3 "$PKG/tools/evaluate_trajectory.py" \
  --reference "$BAG" --reference-topic /leica/pose/relative \
  --estimate observe="$SBS/observe/output.bag" --estimate budget="$SBS/budget/output.bag" \
  --estimate mirror="$SBS/mirror/output.bag" --estimate mpaw="$SBS/mpaw/output.bag" \
  --max-interpolation-gap 0.1 --position-only \
  --estimate-position-offset -0.293656 -0.012288 -0.273095 --output "$SBS/evaluation.json"
```

## 3DRef 反射候选评分

直接读取 3DRef 的原始 raycast PLY 文件。下例使用完整 Seq1 Hesai，Ouster 请同时替换目录和传感器选项。

```bash
/usr/bin/python3 "$PKG/tools/evaluate_reflection_scores.py" \
  --binary "$WS/devel/lib/fast_lio/mpaw_scan_scores" \
  --input DATA/raw/seq1/raycast/hesai --sensor hesai \
  --stride 3 --blind 0.5 --thresholds 0.55 0.75 0.90 \
  --output reflection_scores.json
```

按传感器分别报告反射标签 5 的 AP、ROC AUC 和各阈值分类指标，排除未标注点。点级结果不能替代在线平面确认、实际降权计数或轨迹评测。线上默认使用 `surface_evidence: scan`。

## 论文验证状态

当前可复现的源码、方法说明和实验边界见 [PAPER_READINESS.md](PAPER_READINESS.md)。其中包括初始 4 倍配置在 EEE_02 上的退化、最终 6.5 倍配置的同场地复测，以及 EEE_03 的另一趟飞行结果。该文件区分了自录包内参考结果和公开数据的跨场景控制结果，并说明哪些结论仍需带外部真值的镜面走廊数据支持。机器可读记录见 [EEE_02](results/eee_02_validation.json) 和 [EEE_03](results/eee_03_validation.json)。

## 来源

本项目沿用 FAST-LIO、IKFoM 和 ikd-Tree 的相关源码及原有版权声明。参见 [LICENSE](LICENSE)。仓库不包含私有录制数据和编译产物。
