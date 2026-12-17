# 已知轨迹下的反射压力试验

这组实验只改变模拟面板和测距噪声，不向估计器提供参考位姿。模拟房间的尺寸为 24 × 5.6 × 3 m。传感器沿同一条 30 s 轨迹往返，角速度和机体系比力由解析运动求得，加上常值偏置和逐样本白噪声。模拟激光雷达每秒 10 帧，每帧 480 × 16 条射线，逐点计算运动时刻。每个条件和种子生成约 70 MB 临时输入。

面板位于 y = 2.8 m，横向跨度 20 m，高 2.5 m。matte 表示普通墙面。panel 和 weak 使用同一固定平面、相同反射几何、IMU、发射时刻和随机抽样。命中面板的光束中，65% 在反射方向继续追踪一次，25% 保留面板直接回波，10% 无回波。镜面以外的测距噪声标准差固定为 1.5 cm。panel 的虚像回波测距标准差为 1.5 cm，weak 为 7.5 cm。该模型未按特定硬件标定，不能推断所有材质在实际传感器上的表现。

## 复现一个配对试验

在已编译工作空间的项目目录运行。以下命令生成种子 111 的弱回波输入和参考轨迹。每次复跑使用新的输出目录。

```bash
source /opt/ros/noetic/setup.bash
WS="$HOME/mpaw_ws"
cd "$WS/src/fast_lio"
OUT="$WS/room"
BIN="$WS/devel/lib/fast_lio/fastlio_mapping"
/usr/bin/python3 experiments/reflective_room.py "$OUT" --scene weak --seeds 111
D="$OUT/weak111"
/usr/bin/python3 tools/replay_ablation.py --binary "$BIN" \
  --bag "$D/input.bag" --config experiments/room.yaml --output "$D/runs" \
  --expected 297 --rate 5 --clock-tail 2 --conditions observe mpaw
/usr/bin/python3 tools/evaluate_trajectory.py --reference "$D/pose.tum" \
  --estimate observe="$D/runs/observe/output.bag" --estimate mpaw="$D/runs/mpaw/output.bag" \
  --rpe-seconds 1 5 10 --max-interpolation-gap 0.2 --output "$D/metrics.json"
```

其他条件使用 `--scene matte` 和 `--scene panel`，支持一次指定多个整数种子。用于核验的种子为 111 至 130，开发阶段为 101 至 110。每次输入只包含两个传感器话题。参考另存为 `pose.tum`，时间间隔 5 ms。每条独立回放先做刚体对齐并计算位置 RMSE，再跨种子取算术平均。初始配置的压力对照使用相同的 weak 输入，指定 `--config experiments/room_initial.yaml` 并更换输出目录。

## 结果边界

[逐种子记录](../results/room_validation.json)包括初始和调整后的结果。模拟传感器最终使用 `room.yaml`，扫描异常分数融合系数 0.70，保留率 1.00。实测设备采用各自的传感器配置。调整融合系数时使用过种子 101，种子 106–110 仍用 0.90 保留率。111–130 的三个场景共用同一套参数。高噪声工况在等噪声试验后增加，以检查回波噪声的影响。20 个噪声种子来自同一房间和同一条路径，无法估计跨场地的置信区间。

对照与完整配置按相同种子配对。95% 区间采用 NumPy `default_rng(20261217)`，各组分别有放回地重采样 10,000 组种子索引，每组大小等于种子数。每次计算 100 × (1 − 完整组平均 RMSE / 对照组平均 RMSE)，报告 2.5% 和 97.5% 分位点。等噪声和弱回波须一并报告。

## 原版 FAST-LIO 轨迹比较

对保存好的两条 `/Odometry` 轨迹运行下列命令。此脚本只读轨迹，输出单独的 JSON。原版使用主报告所列的提交和相同的传感器参数，独立构建和运行。

```bash
/usr/bin/python3 experiments/compare_stock.py --profile ntu \
  --reference "$WS/sbs_02/sbs_02.bag" \
  --upstream "$WS/experiment/sbs_02/upstream/output.bag" \
  --mpaw "$WS/experiment/sbs_02/mpaw/output.bag" \
  --output "$WS/experiment/sbs_02/stock_comparison.json"
```

NTU 要求两边都覆盖同一批 Leica 时间戳。其他数据使用 `--profile flight`、`--profile exp07` 或 `--profile exp18`。这三组先取完全一致的输出时间戳，再分别使用自录参考里程计或对应的 Hilti 文本参考。已在所有七条开发记录上核对该脚本与[原版对照记录](../results/upstream_validation.json)的一致性。
