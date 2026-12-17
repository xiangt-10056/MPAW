# MPAW — Mirror-Plane-Aware Adaptive Weighting

基于 [FAST-LIO](https://github.com/hku-mars/FAST_LIO) 的 ROS 1 镜面长廊定位实验实现。保留原始状态模型，通过独立扫描支持维护有限候选平面，结合扫描异常分数、证据时效和弱平移方向保护对点面观测连续降权。加权后的 Schur 信息用于选择测量子集和判断是否回退到全量更新。

- [激光观测与滤波更新](src/laserMapping.cpp)
- [时序证据及权重](include/MpawEvidence.hpp)
- [自适应测量预算](include/AdaptiveSchurBudget.hpp)
- [Mid-360 实验配置](config/mpaw.yaml)

## 编译和测试

在 Ubuntu 20.04、ROS Noetic、PCL 1.10 环境验证。需要 catkin、pcl_ros、Eigen、OpenMP、glog、Python 3 开发头文件。转换脚本使用 ROS rosbag 和 NumPy，轨迹评测器还需要 SciPy。包名沿用 fast_lio，请使用独立的工作空间。

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/mpaw_ws/src
cd ~/mpaw_ws
git clone -b codex/mpaw-temporal https://github.com/xiangt-10056/MPAW.git src/fast_lio
catkin_make -j2 -DPYTHON_EXECUTABLE=/usr/bin/python3
(cd build && ctest --output-on-failure)
source devel/setup.bash
```

## 离线回放

示例标定针对开发设备，请根据实际设备修改外参、点时间和话题。转换器读取 /livox/lidar 上的 livox_ros_driver2/CustomMsg 和 /mavros/imu/data_raw。转换后使用带 ring 和纳秒时间偏移 t 的 PointCloud2。已有兼容格式的用户可跳过转换。

```bash
cd ~/mpaw_ws
/usr/bin/python3 src/fast_lio/tools/convert_mid360.py flight_0.bag replay.bag
mkdir -p "$PWD/audit"
roslaunch fast_lio mpaw.launch audit_dir:="$PWD/audit"
```

另一终端中运行

```bash
cd ~/mpaw_ws
source devel/setup.bash
rosbag play --clock replay.bag --topics /flight/mid360_points /mavros/imu/data_raw
```

输出为 /Odometry。启动参数 weight 默认 0.30，设为 1.0 可运行只检测对照。每次使用独立的 audit_dir 以保留旧日志。mirror_ray.csv 中的 weighted_rows 记录实际降权行数。候选平面未经独立标注，检测结果不能直接视为真实镜面标签。

## 轨迹评测

评测脚本支持 ROS bag 中的 `nav_msgs/Odometry`、`geometry_msgs/PoseStamped`，以及 TUM 八列位姿文本。脚本先按估计轨迹或参考轨迹的时间戳构造共同采样网格，再施加无尺度 SE(3) 刚体对齐，报告位置 ATE、姿态误差和指定时长的局部坐标系平移 RPE。默认仅对插值间隔不超过 0.2 秒的样本计分。稀疏参考点可将网格设为 `reference`，但这类数据通常不足以计算短时 RPE。

```bash
python3 tools/evaluate_trajectory.py \
  --reference flight_0.bag --reference-topic /Odometry \
  --estimate observe=observe/output.bag \
  --estimate mpaw=mpaw/output.bag \
  --rpe-seconds 1 5 10 \
  --output evaluation.json
```

参考轨迹的来源、坐标系、对齐规则、插值间隔和有效样本数应随论文结果一并说明。若位置参考点与估计机体原点存在已知杆臂，可用 `--estimate-position-offset X Y Z` 变换估计位置。仅有位置真值时使用 `--position-only`，避免把参考消息中的非真值姿态用于姿态和相对位姿指标。请勿将同一系统录入包中的机载里程计描述为外部真值。

## 论文验证状态

当前可复现的源码、方法说明和实验边界见 [PAPER_READINESS.md](PAPER_READINESS.md)。该文件区分了自录包内参考结果和公开数据的跨场景控制结果，并说明哪些结论仍需带外部真值的镜面走廊数据支持。

## 来源

本项目沿用 FAST-LIO、IKFoM 和 ikd-Tree 的相关源码及原有版权声明。参见 [LICENSE](LICENSE)。仓库不包含私有录制数据和编译产物。
