# robot_toolkit

一套**不绑定具体机械臂**的机器人工具库：同一套代码驱动 UR、Piper、MuJoCo 仿真和 mock，
用来做**标定、示教回放、遥操、数据采集、视觉伺服**，并把机器人包装成一个可以通过 HTTP
调用的**工作站（station）**，供上层程序或 Agent 使用。

- 机器人厂商 SDK（ur_rtde、pyAgxArm）只用来通讯，规划、碰撞检查、平滑和安全检查都在本库里完成，**不依赖 ROS**。
- 核心只需要 NumPy；机器人、相机等 SDK 按需安装，用不到就不会被导入。
- 所有入口统一成一个命令 `rtk`。

| 支持的硬件 | |
|---|---|
| 机械臂 | UR3/UR5/UR10（CB3、e-Series，RTDE），AgileX Piper / Piper X，MuJoCo，mock |
| 夹爪 | Robotiq 2F-85（URCap / Modbus），AgileX 夹爪 |
| 相机 | Intel RealSense（RGB-D），普通 USB 相机（OpenCV） |

---

## 安装

需要 Python 3.10–3.13。克隆后**保持文件夹名为 `robot_toolkit`**，因为任务配置里的资源路径是按这个名字写的。

```powershell
git clone https://github.com/Juzhan/robot_toolkit.git
cd robot_toolkit
python -m venv .venv
.venv\Scripts\activate              # Linux / macOS: source .venv/bin/activate
pip install -e ".[ur5]"             # 按你的机器人选一个，见下表
rtk doctor                          # 检查哪些 SDK 已就绪，缺什么会给出安装命令
rtk selftest                        # 不接硬件，检查核心计算
```

| 你要做什么 | 安装命令 |
|---|---|
| UR 真机（+ RealSense + Robotiq）：工作站、标定、视觉伺服 | `pip install -e ".[ur5]"` |
| Piper 真机（+ RealSense，含 Drake 碰撞模型） | `pip install -e ".[piper]"` |
| 只跑离线 / mock / 看代码 | `pip install -e .` |
| 额外：MuJoCo 仿真 / LeRobot 导出 / Joy-Con / 跑测试 | 再加 `sim` / `lerobot` / `joycon` / `dev`，如 `".[ur5,dev]"` |

装完之后，`rtk` 在任何目录都能用，不需要设置 `PYTHONPATH`。所有 extra 的说明见 [pyproject.toml](pyproject.toml)。

---

## 先跑起来（不接硬件）

```powershell
rtk demo                                  # 离线跑完整链路：遥操 → 示教录制 → 回放 → 采集导出
rtk task --list                           # 列出 configs/tasks/ 里的所有任务
rtk serve ur5e_agent --mock --execute     # 用 mock 设备起一个可运动的工作站
```

工作站启动后，浏览器打开 `http://127.0.0.1:8770/ui` 就是内置的控制台（不接硬件也能用）。
也可以在另一个终端里用 Python 调用这个工作站：

```python
from robot_toolkit.agent.station_client import StationClient

station = StationClient('http://127.0.0.1:8770')   # 同一台机器上 token 会自动读取
print(station.read()['q'])                          # 当前关节角
```

---

## 功能

### 1. 工作站：把机器人变成一个 HTTP 服务

`rtk serve <任务>` 启动一个进程，**独占**机械臂、夹爪和相机，对外提供读取状态、拍照、
运动（关节 / 位姿 / 直线 / 路径）、夹爪控制、实时伺服、动作队列等接口。每一个运动指令
在执行前都会经过关节限位、碰撞模型、地面和工作空间检查；出错时会锁住，必须由人工确认后才能恢复。

```powershell
rtk serve ur5e_agent --execute --image-channels    # --execute 才允许运动；默认只能观察
rtk station-check --url http://127.0.0.1:8770      # 只读检查工作站、配置和设备
rtk nudge ur5e_agent 0 0 3 --yes                   # 让末端向上移动 3 cm（先用 --mock 看计划）
```

- 客户端：[`agent/station_client.py`](agent/station_client.py) 是一个只依赖标准库和 NumPy
  的单文件，复制到任何程序里都能用。
- `--image-channels`：把相机帧放进共享内存，同一台电脑上的算法可以直接读最新帧，不用经过 HTTP。
  开了硬件深度（相机配置 `"depth": true`）的 RealSense 还会多出两路 uint16 深度：
  `<相机>_depth_raw`（深度传感器像素网格，未对齐，`image_channels()` 附带内外参）和
  `<相机>_depth`（全分辨率、对齐到彩色图，单位 mm）。对齐由工作站另起的子进程完成，
  约 12 ms/帧，跟得上 30 Hz，不占工作站的 GIL（不影响 100 Hz 伺服），读一次约 0.1 ms：
  `FrameReader(station.image_channels()['wrist_camera_depth']['name']).latest()`。HTTP 的
  `capture(depth=True)` 不变（配置了 `agent.stereo_depth` 时仍是 FoundationStereo，约 0.25 s/次）。
  D435 硬件深度测不到约 0.17–0.2 m 以内的物体（如腕部相机看球拍），这部分读数为 0。
- **浏览器控制台（内置 `/ui`）**：工作站直接提供页面，不需要额外前端或构建；启动后打开
  `http://<机器人IP>:8770/ui`。上方是腕部/外部两路实时画面，下方是按住才运动的
  方向键（平移 X/Y、旋转、Z、Roll，支持 World/Tool 坐标系和速度滑杆）、键盘控制，以及
  「使能/解除伺服」「张开/闭合夹爪」「回 Home」「停止」按钮；状态区实时显示控制点位姿、姿态、
  夹爪宽度和关节角。`/ui/frame` 只取相机的 RGB 帧（不做深度对齐），令牌只保存在当前标签页的
  `sessionStorage`。所有运动仍然经过工作站限位、碰撞、工作空间和指尖地面检查；页面上的「停止」
  是软件停止，不是物理急停。Piper 与 UR 都支持位姿方向键，说明见 [docs/real_robot_run.md](docs/real_robot_run.md)。
- **UR 宿主 IK / Windows**：UR 的流式位姿方向键需要宿主 IK（`robot.options.ik_backend: auto`）。
  Linux/macOS 可直接安装 Drake（`pip install -e ".[collision]"`）；Windows 无法安装 pydrake 时，
  在 WSL 或 Linux 上运行 `python -m robot_toolkit.robot.ik_service --port 8790`（该环境需装
  `drake` 和 `numpy`），并在任务配置里设置 `robot.options.ik_service: "127.0.0.1:8790"`
  （`configs/tasks/ur5e_agent.json` 已配置）。服务不可用时 `auto` 会打印提示并退回控制器 IK；
  显式设为 `drake` 时则启动报错。`ur5e_agent.json` 示例还关闭了两路 RealSense 的红外流
  （`infrared: false`）。
- 接口约定：[docs/agent_api.md](docs/agent_api.md)；控制方式和实机经验：[docs/control_contract.md](docs/control_contract.md)。

### 2. 相机标定（内参 + 手眼）

机械臂自动移动到一组规划好的位姿、采集标定板图像，同时求解相机内参和手眼外参，并输出精度报告和独立验证结果。
支持棋盘格、ChArUco，以及 ChArUco + AprilGrid 双图案板；纸板不平时，可以把板面弯曲作为优化变量一起求解。
相机固定在场景里、机械臂末端贴少量稀疏标签时可用 `board: "tag_cluster"`，并可同时观测场景中可能被遮挡的固定标定板（`scene_board: "hybrid"` 或 `"aprilgrid"`，后者对应 `assets/AprilGrid_Tag6_150mm_16.5mm_A4.pdf`，预设 `tag6_150`）。

```powershell
rtk task ur5e_calibrate calibrate --dry-run   # 先看计划，不动机器人
rtk task ur5e_calibrate calibrate --yes       # 自动扫描标定（会移动机械臂）
rtk calib-show <calibration.json>             # 查看结果摘要
```

验收标准、可重复性测试、内参模型怎么选：[calibrate/README.md](calibrate/README.md)。

### 3. 视觉伺服

腕部相机看着 ArUco 标记，机械臂实时跟随移动的标记。基于 IBVS，伺服流 125 Hz，
加入了刹停预测，在 UR5 上实测能平稳跟上 0.3–0.45 m/s 的手部移动，停下时不过冲。

```powershell
python examples\station_aruco_servo\station_aruco_servo.py --url http://127.0.0.1:8770 --execute --yes
```

启动命令、调参方法、在其他机械臂上复现：[examples/station_aruco_servo/TUNING.md](examples/station_aruco_servo/TUNING.md)。

### 4. 示教、回放与遥操

拖动示教（freedrive）录制轨迹，回放时自动平滑并限速；也可以用 Joy-Con 或键盘遥操。
Joy-Con 常驻会话一个手柄就能完成"示教 → 回放 → 采集"整个流程。

```powershell
rtk task ur5e_session                 # UR5e + Joy-Con：B 示教 / A 保存 / X×2 回放并采集
rtk task piper_master_slave           # Piper 主从示教，同时录数据
```

详见 [docs/teleop.md](docs/teleop.md)、[docs/piper.md](docs/piper.md)。

### 5. 数据采集（LeRobot 格式）

录制关节状态、动作和多路相机画面。采集时先把原始帧写到磁盘，再在后台导出成 **LeRobot v3** 数据集；
导出失败不会影响已经录好的数据。也支持只录人手演示的视频。

```powershell
rtk task hand_demo                    # 只录人手演示视频
rtk task <任务> collect               # 按任务配置采集
```

任务配置的所有字段和采集细节：[docs/tasks.md](docs/tasks.md)。

### 6. 运动规划与安全

- 一般动作：用 Drake 轨迹优化（失败时退回 RRT-Connect）规划无碰撞路径，再按速度、加速度、jerk 限制做时间参数化，以 100 Hz 下发。
- 实时伺服和策略动作流：用 Ruckig 逐拍生成平滑参考，每一拍都检查限位和碰撞，随时能平稳刹停。
- 安全包络：拖动机械臂划定允许的工作范围（`rtk drag-envelope`），超出就拒绝执行。

见 [docs/motion_speed.md](docs/motion_speed.md)、[docs/control_contract.md](docs/control_contract.md)。

### 7. 感知与场景任务

通过外部 SAM3 分割服务和双目深度识别桌面物体，用工作站完成搬积木等场景任务。
见 [docs/scene.md](docs/scene.md)、[docs/external_tools.md](docs/external_tools.md)。

---

## 写自己的程序

上面这些命令都是现成功能。要写自己的逻辑，有两种方式：

**方式一：通过工作站（推荐，真机首选）**。先 `rtk serve <任务> --execute`，你的程序用
`StationClient` 调用它。规划、平滑、碰撞和安全检查都由工作站完成，你的程序崩溃也不会让机械臂失控；
同一时间也可以有多个程序观察同一台机器人。

```python
import numpy as np
from robot_toolkit.agent.station_client import StationClient, StationError

station = StationClient('http://127.0.0.1:8770')
state = station.read()                                  # q, T_world_control(4x4), gripper_width
frames = station.capture()                              # 每路相机：rgb, depth_m, K, T_world_optical
point = station.pixel_to_world(frames['wrist_camera'], (320, 240))   # 像素 -> 世界坐标 (m)

target = np.asarray(state['T_world_control'])
target[2, 3] += 0.02                                    # 上抬 2 cm
if station.reachable([target], line=True)[0]['ok']:     # 先检查，不动
    station.move_line(target)                           # 规划 + 检查 + 执行
station.gripper(0.0)                                    # 0 闭合，1 全开

station.servo_start(rate_hz=100)                        # 自己的实时循环：以任意频率发目标
for q in my_joint_targets:                              # 你的算法算出的关节角
    station.servo_target(joints=q)
station.servo_stop()
```

完整的可运行示例：[examples/my_program.py](examples/my_program.py)（`rtk serve ur5e_agent --mock --execute`
起一个 mock 工作站就能直接跑）。更多接口：拍照时间对齐的伺服观测（`servo_observe`）、动作队列（`queue`）、
共享内存读图（`camera.shm.FrameReader`），见 [docs/agent_api.md](docs/agent_api.md) 和
[TUNING.md](examples/station_aruco_servo/TUNING.md)。被安全检查拒绝时抛 `StationError`（`kind == 'Rejected'`），
机械臂不会动。UR 在伺服流运行时不能求逆解，所以 `servo_target` 只发关节角，位姿请先用 `station.solve()` 换算。

**方式二：在自己的进程里直接用底层模块**，适合仿真、离线处理、接入新硬件。
机器人后端、相机、标定、轨迹、采集都可以单独使用：

```python
from robot_toolkit.robot import MockRobot, SafeRobot      # 换成 UrRtdeRobot / MujocoRobot / 你的后端
from robot_toolkit.safety.limits import JointLimits, SafetyGuard

robot = SafeRobot(MockRobot(), SafetyGuard(JointLimits.symmetric(6, 3.14, 1.0)))
robot.connect()
robot.move_j(robot.state().q + 0.1, speed=0.5)
```

各模块的用法（遥操、示教回放、连续动作流、采集、标定）和怎样接入一台新机械臂（实现
`state()` 和 `servo_j()` 两个方法即可），见 [docs/python_api.md](docs/python_api.md)。

---

## 命令速查

| 命令 | 作用 |
|---|---|
| `rtk doctor` / `rtk selftest` | 检查依赖 / 离线自检 |
| `rtk task --list` | 列出任务配置 |
| `rtk task <任务> [模式] [--dry-run \| --mock \| --yes]` | 按任务配置运行（标定、采集、示教、会话……） |
| `rtk serve <任务> [--execute] [--image-channels]` | 启动工作站 |
| `rtk station-check --url <地址>` | 只读检查运行中的工作站 |
| `rtk nudge <任务> x y z [--mock \| --yes]` | 末端按厘米平移 |
| `rtk calib-show <文件>` | 查看标定结果 |
| `rtk drag-envelope <任务> --yes` | 拖动机械臂记录安全工作范围 |
| `rtk piper-check` / `rtk piper-scan` | Piper 只读自检 / CAN 总线扫描 |
| `rtk policy run/check/export` | 策略部署：直接从 RLinf 训练 checkpoint 运行/检查关节策略、EKF 策略和 24 维工具空间（关节增量 / 6-DoF 工具增量 + L3 IK）策略（导出含 `estimator.json` 与链参数的自包含部署包），见 [docs/policy_run.md](docs/policy_run.md) |
| `rtk --help` | 全部子命令 |

**会让机械臂运动的命令都需要显式加 `--yes` 或 `--execute`**；第一次运行先用 `--dry-run` / `--mock`。

---

## 目录

| 目录 | 内容 |
|---|---|
| `agent/` | 工作站（`station.py`）、HTTP 服务、浏览器控制台（`agent/ui/`）、客户端、实时伺服会话 |
| `robot/` `gripper/` `camera/` | 硬件后端：UR、Piper、MuJoCo、mock（含 Windows 用的 `ik_service.py`）；Robotiq、AgX 夹爪；RealSense、USB 相机、共享内存图像通道 |
| `control/` `core/` `safety/` | 轨迹规划与时间参数化、实时参考生成、碰撞模型、安全检查 |
| `calibrate/` | 内参、手眼、标定板、质量评估 |
| `teach/` `teleop/` `collect/` | 示教回放、遥操、数据采集与导出 |
| `perception/` | 分割、深度、物体定位 |
| `tasks/` `configs/` | 任务运行器与任务配置（`configs/tasks/*.json`）、标定结果 |
| `examples/` | 视觉伺服、Piper 示例、仿真示例 |
| `docs/` | 详细文档（见下） |
| `tests/` | 测试：`pip install -e ".[dev]"` 后运行 `pytest` |

## 文档

| 文档 | 内容 |
|---|---|
| [docs/tasks.md](docs/tasks.md) | 任务配置、采集、人手演示、标定任务、现场命令 |
| [docs/python_api.md](docs/python_api.md) | 在自己的程序里调用：统一契约、各模块用法、接入新机械臂 |
| [docs/agent_api.md](docs/agent_api.md) | 工作站 HTTP 接口 |
| [docs/control_contract.md](docs/control_contract.md) | 各后端的控制语义与实机经验 |
| [docs/real_robot_run.md](docs/real_robot_run.md) | 真机上线前的检查 |
| [calibrate/README.md](calibrate/README.md) | 标定方法与验收 |
| [examples/station_aruco_servo/TUNING.md](examples/station_aruco_servo/TUNING.md) | 视觉伺服启动与调参 |
| [docs/piper.md](docs/piper.md) / [docs/teleop.md](docs/teleop.md) | Piper、遥操 |
| [docs/scene.md](docs/scene.md) / [docs/external_tools.md](docs/external_tools.md) | 场景任务、外部感知服务 |
| [docs/calibration_architecture.md](docs/calibration_architecture.md) / [docs/motion_speed.md](docs/motion_speed.md) | 标定模块结构、运动速度 |

## 安全

- 真机第一次运行任何动作前，确认急停可用、工作区内没有人。
- 工作站默认只读；`--execute` / `--yes` 才会让机械臂运动。
- 新任务先用 `--dry-run` 或 `--mock` 看计划；回放先用低速（`--speed-scale 0.3`）。

## 许可

MIT，见 [LICENSE](LICENSE)。
