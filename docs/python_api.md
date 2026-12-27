# Python 接口：契约、后端与各模块用法

在自己的程序里直接调用本库时看这里。命令行用法见 [README](../README.md) 和 [tasks.md](tasks.md)。

## 跨平台边界

上层（`RobotBackend` / `TeleopRunner` / `TeachRecorder` / `EpisodeCollector` /
`CalibrationSession`）不按操作系统分支；但**底层跨平台不等于上层自动跨平台**，
平台差异必须收在适配器或配置里：

| 边界 | Windows | Linux | macOS |
| --- | --- | --- | --- |
| Piper CAN | `agx_cando` / `0` | `socketcan` / `can0` | `slcan` / `/dev/ttyACM0` |
| Piper SDK | `pyAgxArm` + `python-can-agx-cando` | `pyAgxArm` + SocketCAN | `pyAgxArm` + slcan |
| Robotiq 串口 | `COM5` 默认 | `/dev/ttyUSB0` 默认 | `/dev/ttyUSB0` 默认 |
| 编码器/相机 | OpenCV 使用 DSHOW | V4L2 | AVFoundation |
| Joy-Con | HID/蓝牙驱动 | HID/蓝牙驱动 | HID/蓝牙驱动 |
| 键盘示教 | `msvcrt` | `termios` | `termios` |
| LeRobot 视频 | FFmpeg/TorchCodec 需正确安装 | 同左 | 同左 |

`rtk doctor` 按功能分组打印可选依赖，缺失项会直接给出对应的
`pip install -e ".[extra]"`，同时显示当前平台和默认串口（安装见 [README](../README.md#安装)）。
上层的坐标系、单位、状态/动作维度和安全逻辑保持一致；跨平台验证应覆盖
`mock`、真实机器人、相机、手柄、键盘和 LeRobot 导出，而不是只看 Python 能否导入。

## 统一契约

## 状态与动作

```python
RobotSpec.ur5e().state_names
# ['shoulder_pan.rad', 'shoulder_lift.rad', 'elbow.rad',
#  'wrist_1.rad', 'wrist_2.rad', 'wrist_3.rad', 'robotiq_2f85.width_m']
```

* `observation.state`：`t` 时刻的关节角 + 夹爪开度。
* `action`：同一控制周期算出的**绝对**目标，在下一次观测前执行。
* 夹爪统一用**米**：`0.0` 闭合，`max_width` 全开。Robotiq 的 0–255 寄存器
  只在 `gripper/robotiq.py` 内部转换。
* 角度统一用弧度，位姿旋转统一用旋转向量（Rodrigues），与 UR
  `getActualTCPPose` 一致。

## 相机与深度

| 项目 | 约定 |
| --- | --- |
| 彩色 | `HxWx3 uint8`，RGB 顺序 |
| 深度 | `HxW uint16`，毫米，`0` 无效 |
| 内参 | 3×3 `K` |
| 外参 | `T_world_camera`，相机光学系 x 右 / y 下 / z 前 |
| 时间 | 主机 `perf_counter()` 秒；多相机可用同一时钟比较新旧 |

## 数据集

`collect/schema.py` 是唯一事实来源，导出的 `capture_contract.json` 会写明：

```json
{
  "state_action": {"names": ["shoulder_pan.rad", "..."], "dim": 7,
                   "action": "absolute joint targets plus absolute gripper opening"},
  "depth": "uint16 millimeters, 0 invalid",
  "extrinsics": "T_world_camera, optical: x right, y down, z forward"
}
```

---

## 核心用法

## 同一个控制循环，驱动仿真或真机

```python
from robot_toolkit.runtime.profiles import build_robot
from robot_toolkit.robot import SafeRobot
from robot_toolkit.safety.limits import JointLimits, SafetyGuard

robot = build_robot('ur_rtde')          # 换成 'mock' 或 'mujoco' 即可
robot = SafeRobot(robot, SafetyGuard(JointLimits.symmetric(6, 3.14, 1.0)))

robot.connect()
state = robot.state()
print(state.q, state.tcp)
robot.move_j(home, speed=0.3)           # 任意后端都有；真机用原生 moveJ
robot.servo_j(target, dt=1 / 125)       # 回放 / 遥操的高频原语
robot.stop_motion()
robot.disconnect()
```

一个后端只要实现 `state()` 和 `servo_j()` 就能被所有上层功能使用；
`move_j`、`hold`、`wait_until_settled` 都有通用实现。

## 遥操

```python
from robot_toolkit.core.mathutils import rotvec_to_matrix
from robot_toolkit.teleop import (CartesianMappingConfig, CartesianTeleop,
                                  JoyConSource, TeleopRunner, TeleopRunnerConfig)

state = robot.state()
mapping = CartesianTeleop(CartesianMappingConfig(
    translation_speed=0.08,
    workspace_lower=(-0.4, -0.4, 0.05),
    workspace_upper=(0.5, 0.4, 0.4),
    smoothing=0.2,
    max_linear_acceleration=0.6,
    max_angular_acceleration=1.0,
), robot.spec.gripper)

source = JoyConSource(controller, gripper_max=robot.spec.gripper.max_width,
                      gripper_button='zr', enable_button='y')
source.calibrate()                      # 水平放置 2 秒，重置陀螺仪/偏航

runner = TeleopRunner(robot, gripper, source, mapping,
                      TeleopRunnerConfig(rate_hz=50, stale_s=0.4,
                                         move_p_hz=20,
                                         tracking_translation_m=0.03))
result = runner.run()
```

`TeleopRunner` 是两端共用的控制循环：

* UR5e 的 `capabilities.servo_l=True`，直接走 RTDE `servoL`；
* Piper X 没有 `servo_l`，走 `capabilities.move_p=True` 的 20 Hz 点到点流，
  由控制器做 IK；
* 映射、安全、输入过期停机、夹爪事件和示教/回放完全不区分机器人。

设备只产生 `TeleopCommand`（归一化 xyz / rpy / 绝对四元数 / 夹爪速率 /
使能按钮），映射、限位、安全、录制都与设备无关。`JoyConSource` 的
`enable_button` / `gripper_button` 可配置；`paused`（陀螺仪校准）会强制
禁用运动，避免校准抖动被当成指令。

## 示教与回放

```python
from robot_toolkit.teach import TeachRecorder, Replayer

with TeachRecorder(robot, gripper, rate=125) as recorder:
    robot.freedrive(True)
    # ... 人拖动机械臂 ...
    recorder.mark('close', label='grasp')
    robot.freedrive(False)

trajectory = recorder.build()
recorder.save('outputs/my_task/trajectories')

result = Replayer(robot, gripper, rate=125, max_joint_speed=1.0).run(
    trajectory, speed_scale=0.3, abort_event=operator_stop)
```

* 标记：`mark / close / open / move / hold / phase`；
* 回放自动做平滑、重采样、起点缓慢接近、夹爪事件冻结保持；
* 超速直接拒绝，除非显式 `allow_fast=True`；
* `Replayer` 只依赖 `servo_j`，所以仿真和真机共用同一段回放代码。

## 连续动作流

真机部署中，Ruckig 用来把 10 Hz 策略动作接到 125 Hz `servoJ` 上，并在动作块
之间保持位置/速度/加速度连续；工具库把这部分抽成了机器人无关的 `control` 层。

```python
from robot_toolkit.control import (ContinuousConfig, SequenceSource,
                                   run_continuous_stream)

config = ContinuousConfig(
    control_hz=125, action_hz=10,
    max_joint_speed=0.8, max_joint_accel=1.2, max_joint_jerk=8.0,
)
result = run_continuous_stream(robot, gripper, source, config,
                               abort_event=operator_stop)
```

* `source.next_chunk(action_index)` 可以是 HTTP 策略客户端、录制轨迹或
  `SequenceSource`；网络请求在后台线程，不会阻塞 servo 循环。
* 共享动作时钟在机械臂跟不上时暂停推进，不会把后续动作“跳着播”。
* 夹爪动作要等参考位置和实测位置都进入门控范围才下发，避免边动边夹。
* `initPeriod()/waitPeriod()` 是 ur_rtde 的控制器专属接口，不是工具库的通用
  API。工具库统一暴露的是 `RobotBackend.init_period()/wait_period()`：UR 覆盖为
  RTDE 控制器周期；Mock / Piper / MuJoCo 没有控制器周期时返回 `None/False`，
  上层自动回退到 `time.perf_counter()` + `sleep()` 的软件时钟。
* UR 在 Windows/Linux 使用控制器周期；macOS 保留实测稳定的主机时钟分支。
* `ContinuousReference` 的 `auto/ruckig` 路径要求 Ruckig；未安装时在发令前报错，
  不再静默换算法。安装方式：`pip install robot-toolkit[control]`。
  旧 `fallback` 已观察到固定目标振荡，仅供显式离线实验，连续执行器禁止真机使用。
* 同名 `servo_j` 不保证相同的执行语义：Piper 是 SDK `move_j` 位置目标更新，
  UR 是 RTDE `servoJ`，MuJoCo 是仿真步进。用 `describe()['capabilities']` 查询
  `servo_j_kind`、`servo_j_timing` 和 `stop_motion_kind`；详见
  [控制契约与实机经验](control_contract.md)。
* Robotiq URCap 可设置 `require_fresh_measurement=true`：实测宽度超过 1 秒
  未更新时直接报错，不再用最后的目标宽度冒充观测。

## 采集

```python
from robot_toolkit.collect import (CameraSpec, DatasetSchema,
                                   EpisodeRecorder, export_lerobot)

# 方案 A：只有机器人，没有任何相机（状态/动作 7 维）
schema = DatasetSchema.for_robot(spec, cameras=(), fps=10,
                                 repo_id='local/my_piper_task')

# 方案 B：按实际硬件选择任意相机组合
cameras = (
    CameraSpec.from_camera(wrist_camera),       # 已打开的 Camera 对象
    CameraSpec('external_camera', 640, 480, depth=True),
)
schema = DatasetSchema.for_robot(spec, cameras=cameras, fps=10,
                                 repo_id='local/my_piper_cameras')

recorder = EpisodeRecorder('outputs/my_task/recordings', schema,
                           export=export_lerobot)   # 或 export_manifest
recorder.start('stack the cube')
recorder.capture(state_vector, action_vector, images=..., depth=...)
recorder.save(success=True)
recorder.close()
```

应用层可以直接用 `EpisodeCollector`，它会复用同一套 schema/recorder，并自动
读取相机快照：

```python
from robot_toolkit.collect import EpisodeCollector

collector = EpisodeCollector(
    'outputs/my_task/dataset', schema,
    robot=robot, gripper=gripper,
    cameras=(wrist_camera, external_camera),   # 可以省略
    fps=10,
)
collector.start('stack the cube')
collector.capture_state()        # 自动抓取 robot.state + 相机帧
collector.stop(success=True)
collector.close()
```

已有的示教轨迹可以直接转成数据集：

```python
from robot_toolkit.collect import collect_trajectory
collector = collect_trajectory(trajectory, schema, 'outputs/my_task/dataset',
                               task='stack the cube')
collector.close()

# 或用统一的 Piper 入口
# --source trajectory: 导出 piper_teach 的轨迹
# --source teleop:     Joy-Con 采集，支持 --cameras-json
python -m robot_toolkit.examples.piper_collect --source teleop --cameras-json cameras.json --yes
```

等价的 JSON 配置可以直接交给 `DatasetSchema.from_dict()`：

```json
{
  "robot": {
    "name": "piper_x",
    "joint_names": ["j1", "j2", "j3", "j4", "j5", "j6"],
    "gripper": {"name": "piper_gripper", "max_width": 0.08, "min_width": 0.0}
  },
  "cameras": [],
  "fps": 10,
  "require_images": false,
  "repo_id": "local/my_piper_task"
}
```

* `DatasetSchema.for_robot(..., cameras=())` 表示 robot-only；
  `require_images` 会自动变成 `False`，`capture()` 不要求 `images`。
* 相机可以只选一个、两个或全部；LeRobot features 只包含实际声明的相机。
* JSON 配置中写 `"cameras": []` 明确表示无相机；不写 `cameras` 才使用默认三相机。
* 采集循环不阻塞：帧写入队列，写盘线程落 `.npz`；
* 导出线程/延迟导出二选一；失败不会破坏已保存的 episode；
* `export_lerobot` 使用 LeRobot 官方 writer，并保留深度 side-car；
  已适配 LeRobot 0.4（`vcodec=`）与 0.6（`resume()`、`use_videos=`）两代 API；
* 没装 LeRobot 时用 `export_manifest`，生成 `episodes.jsonl` + `schema.json`。

人手演示（仅视频）也走同一个 `DatasetSchema` / `EpisodeCollector`，只是把
`include_state_action` 关掉；导出的仍是标准 LeRobot 数据集：

```python
from robot_toolkit.collect import (CameraSpec, DatasetSchema,
                                   export_lerobot, record_hand_demos)
from robot_toolkit.core.conventions import RobotSpec

schema = DatasetSchema.for_robot(
    RobotSpec(name='hand_demo', joint_names=(), gripper=None),
    cameras=(CameraSpec('front', 640, 480),), fps=30,
    repo_id='local/hand_demo', include_state_action=False)

stats = record_hand_demos(
    (front_camera,), 'outputs/hand_dataset', schema, fps=30,
    task='pick the cube by hand', auto_record=True, export=export_lerobot,
)
# stats['saved'] / stats['frames'] / stats['dataset_root']
```

需要自己控制开始/结束时用 `EpisodeCollector`：`start()`、`capture_frame()`、
`stop()`、`discard()`；`capture_frame()` 只抓相机帧，`stop()` 后由同一个
`export_lerobot` 写入 `data/`、`videos/`、`meta/`。

## 标定

```python
from robot_toolkit.calibrate import (CalibrationStore, solve_hand_eye,
                                     estimate_intrinsics)

# 内参：视图 = {'object_points': Nx3(Z=0), 'image_points': Nx2}
intrinsics = estimate_intrinsics(views, image_size=(640, 480))

# 手眼：eye_in_hand -> T_tcp_camera；eye_to_hand -> T_base_camera
result = solve_hand_eye('eye_in_hand', base_tcp_poses, cam_target_poses)

store = CalibrationStore('outputs/my_task/calib/calibration.json')
store.set_intrinsics('wrist_camera', intrinsics.K, intrinsics.dist, (640, 480))
store.set_hand_eye('wrist_camera', 'eye_in_hand', result.transform, result.rotation_rms)
store.save()

store.apply(camera, base_tcp=robot.state().tcp)   # 写入 T_world_camera
```

两种解算都是纯 NumPy（Zhang / Park-Martin），没有 OpenCV 也能跑；
装了 OpenCV 时内参会自动精修。`CalibrationStore.import_legacy()` 可以直接
读取现有 `config.json` 的 `tcp_camera` / `base_camera`。

标定求解与存储不依赖机器人；`base_tcp` 统一是 `[x,y,z,rx,ry,rz]` 旋转向量。
Piper 的 `state().tcp` 已归一化到该约定，所以同一个 `CalibrationStore.apply()`
可以用于 UR5e 和 Piper。

通用采集会话把“机器人当前 TCP + 相机帧 + 标定板位姿”串起来：

```python
from robot_toolkit.calibrate import (CalibrationSession, ChessboardDetector)

session = CalibrationSession(
    robot=robot,
    camera=wrist_camera,
    detector=ChessboardDetector(pattern=(9, 6), square_size=0.025),
    mode='eye_in_hand',
)
for pose in calibration_poses:
    robot.move_j(pose)
    session.capture()                 # 检测棋盘格 + 记录 T_base_tcp
result = session.solve_hand_eye()
session.save('outputs/calib/calibration.json', apply=True)
```

`ChessboardDetector` 是 OpenCV 棋盘格实现；ChArUco/ArUco 可以注入一个
返回 `BoardObservation` 的自定义 detector，或使用 `session.add_sample()`。
采集循环本身仍由应用控制，但机器人、相机、求解和存储均复用同一套接口。

---

## 接入一台新机械臂

只需要一个文件，通常 30–80 行：

```python
from robot_toolkit.robot.base import (Capabilities, RobotBackend, RobotState)
from robot_toolkit.core.conventions import RobotSpec

class MyArm(RobotBackend):
    def __init__(self, sdk):
        super().__init__(RobotSpec(name='my_arm',
                                   joint_names=('j1', 'j2', 'j3', 'j4', 'j5', 'j6')),
                         Capabilities(servo_j=True, move_j=True, freedrive=False))
        self.sdk = sdk

    def connect(self):
        self.sdk.open()
        self._connected = True
        return self

    def state(self):
        q, qd, pose = self.sdk.read()
        return RobotState(t=self.sdk.timestamp(), q=q, qd=qd, tcp=pose,
                          protective_stop=self.sdk.has_fault())

    def servo_j(self, joints, dt):
        return self.sdk.write_joints(joints, dt)

    def stop_motion(self, deceleration=2.0):
        return self.sdk.quick_stop()
```

然后注册到 `runtime.profiles.build_robot()`（或直接实例化），即可使用全部遥操、
示教、回放、采集和标定能力。夹爪实现 `GripperBackend`（或直接用
`CallbackGripper` 包住 SDK 的读写函数），相机实现 `Camera.read()`。

Piper：`RobotSpec.piper_x()` 已经提供关节/夹爪命名；真机按上面的模板包一层
`piper_sdk`（CAN 读写）即可，仿真则直接复用 `MujocoRobot`，把模型里的
关节名和执行器名传进去。UR 与 MuJoCo 已经各有一个完整实现可参考。

---

## 真机与仿真如何统一

| 能力 | 仿真（MuJoCo） | 真机（UR） |
| --- | --- | --- |
| 状态 | `MujocoRobot.state()`：qpos/qvel/site 位姿 | `UrRtdeRobot.state()`：RTDE `getActualQ/TCPPose` |
| 高频控制 | `servo_j` 写 `ctrl` 并步进物理 | `servo_j` 调 `servoJ` |
| 笛卡尔伺服 | `servo_l` 用 `DlsIk` 解算后 `servo_j` | `servo_l` 用控制器原生 `servoL` |
| 点位运动 | 通用插值或 `move_j` | 原生 `moveJ/moveL` |
| 拖动示教 | 可自定义（重力补偿） | `freedriveMode` / `teachMode`（CB3 回退） |
| 安全 | `SafeRobot` | 同一个 `SafeRobot` |

`MujocoRobot` 默认开启重力/科氏力补偿（`gravity_compensation=True`），
因为纯位置执行器在重力下会有稳态下垂，和真机伺服的手感不一致。
实测 UR5e 场景：`servo_l` 追踪误差约 0.15 mm，`move_j` 正常收敛。

差别只存在于后端内部；示教、回放、采集、遥操循环完全相同。

---

## 安全

* 真机第一次回放务必 `speed_scale=0.3`，人守在急停旁；
* `Replayer` 会在超速时直接拒绝，除非显式 `allow_fast=True`；
* `SafeRobot` 同时做关节限位和单步限幅；`servo_l` 后会复核关节增量；
* `CameraHub.snapshot(strict=True)` 会拒绝过期帧，避免用旧图像采集；
* `TeachRecorder` / `EpisodeRecorder` 的失败只影响当前 episode，不会删除已保存数据。

仿真里验证过的映射、轨迹和数据集，迁移到真机前仍需完成：限位、急停、
TCP/负载、手眼外参、夹爪开度标定。

## 临时工具坐标系

使用 `ToolFrame` 为一次任务定义笔尖等工具点。偏移相对工作站的
`T_world_control`，Piper 的默认控制点在两指之间。若量的是法兰到笔尖的长度，
先扣除法兰到控制点的偏移。工具对象只在调用端生效，多个对象可以共存。

```python
import numpy as np
from robot_toolkit.agent.tool_frame import ToolFrame

# 示例尺寸，仅用于预览。实物需在夹紧后测量。
pen = ToolFrame.from_offset([0., 0., 0.080], rotvec_rad=[0., 0., 0.])
start = pen.read_pose(station)  # Station、RemoteStation 或 StationClient
# 从当前笔尖出发，在世界 XY 平面生成半径 40 mm 的圆，姿态保持不变
targets = []
for a in np.linspace(0., 2*np.pi, 97):
    pose = start.copy()
    pose[:3, 3] += 0.040 * np.array([np.cos(a)-1, np.sin(a), 0.])
    targets.append(pose)
preview = pen.control_path(targets)  # 只做坐标转换，不求 IK 或检查碰撞

# 明确要执行且已检查工具、路径和周围空间时才调用
# receipt = pen.move_path(station, targets, speed=0.2, accel=0.4)
```

已有标定矩阵时直接使用 `ToolFrame(T_control_tool)`。目标转换为
`T_world_control = T_world_tool @ inv(T_control_tool)` 后一次性交给原工作站。
速度和加速度参数沿用关节单位 rad/s 和 rad/s²。返回值仍是工作站原始回执。
工具变换只作用于路径点，变姿态时需给出足够密的中间位姿。原有碰撞模型不会自动包含
工具实体，接触绘画还需单独处理纸面、笔尖压入限制和工具碰撞。
