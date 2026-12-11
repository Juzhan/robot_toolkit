# 视觉伺服调优手册（UR5 实测经验，Piper 等机械臂复现用）

记录 2026-12-11 在 UR5（CB3）+ 腕部 RealSense 上，把 velocity IBVS 从"很慢"调到"0.3–0.45 m/s
平稳跟手、急停不过冲"的过程。**方法和代码修复是通用的；具体参数只对 UR5 空载有效**，换机械臂要按
本文步骤重新测。

## 0. 启动命令（Windows PowerShell，在 `D:\ws\robot` 下）

```powershell
# 1) 启动 station（独占机械臂和相机；也可以在 VS Code 里运行任务 "UR station 8770"）
#    --image-channels：同时把相机帧镜像到共享内存，供本机算法和 --detect shm 使用（见第 4 节）
cd D:\ws\robot\robot_toolkit
$env:PYTHONPATH = 'D:\ws\robot'
$env:ROBOT_SAM3_URL = 'http://10.76.7.228:16767'
D:\app\conda\python.exe -m robot_toolkit.agent.remote serve ur5e_agent --execute --host 0.0.0.0 --port 8770 --image-channels
# 停止：在这个终端按 Ctrl+C，让它正常停机，不要直接关窗口或强杀进程

# 2) 另开一个终端，下面的命令都在这里运行
cd D:\ws\robot
$env:PYTHONPATH = 'D:\ws\robot'
$servo = 'robot_toolkit\examples\station_aruco_servo\station_aruco_servo.py'

# 只检测、不动（确认能看到 marker）
D:\app\conda\python.exe $servo --url http://127.0.0.1:8770 --read-only --duration 5

# 保守默认参数（新场景先用这个）
D:\app\conda\python.exe $servo --url http://127.0.0.1:8770 --execute --yes --control ibvs `
    --stream-mode velocity --distance .30 --duration 30 --log robot_toolkit\outputs\ibvs_default.jsonl

# UR5 快速跟手参数
D:\app\conda\python.exe $servo --url http://127.0.0.1:8770 --execute --yes --control ibvs `
    --stream-mode velocity --distance .30 --control-hz 60 --servo-rate-hz 125 --gain 3 `
    --max-linear-speed .50 --max-angular-speed 1.5 --max-joint-speed 1.0 --max-joint-accel 8 `
    --max-joint-jerk 120 --feedforward .7 --ff-window .08 --ff-max-speed .7 `
    --duration 30 --log robot_toolkit\outputs\ibvs_fast.jsonl

# 分析日志
D:\app\conda\python.exe robot_toolkit\examples\station_aruco_servo\analyze_servo_log.py robot_toolkit\outputs\ibvs_fast.jsonl
```

注意事项：
- 必须同时加 `--execute --yes` 才会动；只给 `--duration` 时，0 表示一直跑到按 Ctrl+C。
- 每次换一个 `--log` 文件名，同名文件会被覆盖。
- station 启动后会占住腕部相机，这时不能同时跑标定。
- 如果 station 报 `operator_recovery_required`（出过流故障后会锁住），先在 station 终端按 Ctrl+C，再重新启动。
- 不要用 `--stream-mode native` 加高增益，之前那样跑会发散，并触发地面保护。

## 1. 最终效果（UR5，基准）

| 指标 | 调优前 | 调优后 |
|---|---|---|
| station 伺服流 | 26.8 Hz（设定 100） | 125 Hz，稳定 |
| 每秒可用视觉控制帧 | 约 21 | 约 55 |
| 图像延迟 p50 | 27–38 ms | 约 15 ms |
| 指令→关节动作延迟 | — | 约 100 ms（参考约 40 + UR 跟随约 60） |
| marker 急停后过冲 | 约 3 cm 并回拉 | 折返点最多超过约 3 mm |
| 指令加速度峰值 | 59–67 rad/s²（一顿一顿、声音大） | 约 23 rad/s² |
| 手掉头后相机跟着掉头的滞后 | — | 约 0.13 s（由系统延迟决定，调参数压不下去） |

UR5 参数：

```
--control-hz 60 --servo-rate-hz 125 --gain 3 --max-linear-speed .50 --max-angular-speed 1.5
--max-joint-speed 1.0 --max-joint-accel 8 --max-joint-jerk 120 --feedforward .7 --ff-window .08 --ff-max-speed .7
```

## 2. 通用修复（代码里已有，换机械臂自动受益）

按影响从大到小排列，括号里是当时的症状：

1. **深度只在被读取时才对齐**（`camera/realsense.py`）：`rs.align` 每帧都占着 GIL，两台相机把
   100 Hz 伺服拖到约 27 Hz。
2. **station 端检测 ArUco**（`servo_observe(marker=...)`）：不再每帧用 base64+JSON 传约 1.2 MB 的图像；
   观测耗时 17–25 ms → 约 7 ms。`--detect client` 可退回旧路径；`--detect shm` 改从共享内存图像通道读图、在客户端检测（station 需加 `--image-channels`，只限同一台电脑）。
3. **取拍照时刻关节角时等最多 2 个伺服周期的新反馈**（`state_at(wait_s)`）：之前约 24% 的帧被当作
   `history_unavailable` 丢掉。
4. **伺服期间把 GIL 切换间隔缩到 0.5 ms**（`core/realtime.py`）：125 Hz 伺服流原来只能跑到约 108 Hz。
5. **刹停预测**（`VelocityReference.stopping()` → `q_stop`/`stop_s`）：客户端按"现在给零速度会停在哪"
   来算控制量，停下时不再冲过头再拉回。`--no-stop-prediction` 可关闭。
6. **前馈估计在样本不足时沿用上次的值，最多 0.15 s**：短窗口加一帧缺失时，估计器会直接输出 0，
   机械臂就一顿一顿地冲。
7. **RealSense 不重复发布同一彩色帧**（按帧号去重）：深度或红外帧凑出的 frameset 会带着旧的彩色帧，
   拍照时间重新换算后能绕过时间戳去重。

## 3. 在新机械臂（如 Piper）上复现的步骤

每一步都用 `analyze_servo_log.py` 读日志，**先看数再调参**：

```powershell
python robot_toolkit/examples/station_aruco_servo/analyze_servo_log.py robot_toolkit/outputs/<run>.jsonl
```

输出四组：`loop`（频率、丢帧原因、延迟）、`latency_ms`（指令→参考→实际动作）、`jumps`（前馈掉 0、
指令加速度）、`reversals`（折返时冲过多少 mm、晚多少秒；需要有人来回移动 marker）。

1. **先用默认保守参数跑通**（marker 静止，15 s）。期望：
   - `station_send_hz` 接近设定的伺服频率。不到的话，先查 CPU 和 GIL 争用（用 py-spy
     `record --threads --gil`），不要先调控制参数。
   - `unready` 基本只有 `duplicate_image`（客户端轮询比相机快，属于正常）。
   - `image_age_ms` p50 ≤ 1.5 帧周期。
2. **定频率**：`--control-hz` 不超过相机 fps，`--servo-rate-hz` ≥ 2 × control-hz，并且最好等于
   控制器原生频率。**Piper 的相机配置是 30 fps**，所以 control-hz 最高 30，servo-rate 至少 60。
3. **测延迟**：来回移动 marker 跑一次，看 `latency_ms`。`reference_to_motion` 是机械臂自身跟随
   参考的滞后（UR 约 60 ms），这是硬件特性；`command_to_reference` 由 jerk 和加速度决定。
4. **定增益**：增益 × 总延迟（`command_to_motion` + 图像延迟）≈ 0.3–0.5。UR5：3 × 0.13 ≈ 0.4。
5. **定加速度和 jerk**：从该臂规格的一小部分开始。太硬会"猛"、有声音，太软会滞后。UR5 上
   jerk 60→120 只少了约 10 ms 延迟，收益有限。
6. **开前馈**：`--feedforward .7 --ff-window` 取 3–5 帧周期（60 fps 用 0.08 s，**30 fps 建议 0.12–0.15 s**），
   确认 `feedforward_dropouts=0`。
7. **最后放速度上限**：`--max-linear-speed`、`--max-joint-speed` 不超过 station 的
   `limits.max_velocity`。看 `reversals` 里冲过折返点的最大值和 `command_accel_p99_max`：
   冲过多 → 降前馈或缩短窗口；加速度峰值高 → 查有没有前馈掉 0 或重复帧。

## 4. 共享内存图像通道（同一台电脑上的算法）

station 启动时加 `--image-channels`，每台相机都会把每一帧镜像到一块共享内存（3 槽环形缓冲区，用序列锁
保证读不到写了一半的帧）。本机的任何进程都可以直接读最新帧，不经过 HTTP，也不占 station 的 GIL：

```python
from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.camera.shm import FrameReader

client = StationClient('http://127.0.0.1:8770')
reader = FrameReader(client.image_channels()['wrist_camera']['name'])   # 例如 rtk8770_wrist_camera
rgb, meta = reader.wait(newer_than=0, timeout=1.0)   # meta: seq, frame_number, capture_t, host_time
# capture_t 是 perf_counter 时钟，在同一台电脑的所有进程里一致；
# 需要拍照时刻的位姿时，调用 client.servo_observe(camera, stamp=meta['capture_t'])（伺服会话中）
```

- 写入开销约 0.09 ms/帧；跨进程从发布到读到 p50 约 1.2 ms（主要是 0.5 ms 的轮询间隔）。
- 视觉伺服用 `--detect shm`：从通道取图、在客户端检测，再只按拍照时间戳查询位姿。UR5 实测
  （两轮，机器负载不同）：

  | | `--detect station` | `--detect shm` |
  |---|---|---|
  | 拍照→发出指令 p50 | 24–46 ms | 16–18 ms |
  | 每秒可用帧 | 28–41 | 45–51 |
  | station 伺服发送 | 65–99 Hz | 98–112 Hz |

  station 端检测也要占 station 进程的 GIL；shm 模式下 station 只做 FK 和雅可比，负载高时更稳。
  这两轮都没到 125 Hz，是因为当时电脑负载较高（CPU 约 60%）。
- 只限同一台电脑。外部机器上的算法仍然走 HTTP（`capture`），可以用 JPEG 或降分辨率减少传输量，
  并带上拍照时间戳回传结果。

## 5. 经验教训

- **先测延迟构成，再优化。** 一开始以为是 CPU 忙，实际是 GIL 和图像搬运；后来以为 jerk 是主因，
  拆开后发现 UR 跟随才是大头。
- 同一进程里的重计算会拖慢实时循环：要么放到释放 GIL 的 C 代码里，要么推迟到需要时再算，要么放到别的进程。
- 估计器遇到缺数据不能直接输出 0，在执行端那就是一次冲击。
- 这组参数是"跟手"用的，偏激进；普通取放任务用默认保守参数就够了。
