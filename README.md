# MPAW — Mirror-Plane-Aware Adaptive Weighting

基于 [FAST-LIO](https://github.com/hku-mars/FAST_LIO) 的 ROS 1 镜面长廊定位实验实现。保留原始状态模型，通过独立扫描支持维护有限候选平面，结合扫描异常分数、证据时效和弱平移方向保护对点面观测连续降权。加权后的 Schur 信息用于选择测量子集和判断是否回退到全量更新。

- [激光观测与滤波更新](src/laserMapping.cpp)
- [时序证据及权重](include/MpawEvidence.hpp)
- [自适应测量预算](include/AdaptiveSchurBudget.hpp)
- [Mid-360 实验配置](config/mpaw.yaml)

## 编译和测试

在 Ubuntu 20.04、ROS Noetic、PCL 1.10 环境验证。需要 catkin、pcl_ros、Eigen、OpenMP、glog、Python 3 开发头文件。转换脚本使用 ROS rosbag 和 NumPy。包名沿用 fast_lio，请使用独立的工作空间。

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

## 来源

本项目沿用 FAST-LIO、IKFoM 和 ikd-Tree 的相关源码及原有版权声明。参见 [LICENSE](LICENSE)。仓库不包含私有录制数据和编译产物。
