# robot_toolkit — 机器人无关的遥操 / 示教 / 采集 / 标定工具库

这是一个**不针对具体机器人**的机器人工具基础库。目标是：

> 一套契约，多种后端。仿真、UR5、Piper 以及以后新增的机械臂，共用同一套
> 遥操、示教、回放、采集、标定和数据集代码。

可以独立安装使用：装好对应 SDK 后，同一份任务配置在 mock、仿真和真机之间切换，
示教、回放、采集、标定的代码不变。

> **安装什么、能干什么**：核心只需 NumPy；UR 真机、Piper、RealSense、连续动作流、
> agent 服务、LeRobot 导出等按需选装，对照表见
> [5.0 安装：先决定要驱动什么](#50-安装先决定要驱动什么)。
> 装完用 `python -m robot_toolkit.cli doctor` 自查，缺什么会直接给出对应 extra；工作站上线前用
> `python -m robot_toolkit.cli station-check --task <任务> --url <工作站>` 只读检查配置、服务和设备。

最直接的用法是**按任务配置文件启动**：

```powershell
python run.py --list                 # 列出 configs/tasks 下的任务
python run.py piper_master_slave     # 按 JSON 里的 mode 启动
```

跨平台等价入口是 `python run.py ...`；解释器选择与配置字段见第 5.1 节。

Agent / Python 调用的统一只读状态、能力查询与实测运动结果：
[接口约定与示例](docs/agent_api.md)。保留原有布尔运动接口，不自动使能、不绕过安全包装器。

实际控制方式、PBVS/IBVS 真机经验与验收边界：
[控制契约与实机经验](docs/control_contract.md)。同名 `servo_j` 不代表相同的原生伺服、时序或停止能力。

---

## 1. 设计原则

1. **一个契约**：`observation.state` / `action` 永远是
   `[关节1..关节N (rad), 夹爪开度 (m)]`，动作用绝对关节角，不用增量。
   这与已落盘的 7 维数据集保持一致。
2. **接口只依赖能力**：上层只面向 `RobotBackend`、`GripperBackend`、`Camera`，
   从不判断“这是仿真还是真机”。
3. **安全是装饰器，不是后端特性**：`SafeRobot` 包住任何后端，统一做关节限位、
   单步限幅、速度限制。仿真和真机走完全相同的检查。
4. **依赖按需加载**：核心只依赖 NumPy；`mujoco`、`ur_rtde`、`pyrealsense2`、
   `opencv`、`lerobot` 都在真正用到时才 import。没有装 SDK 也能跑自检和离线演示。
5. **数据先落盘，再导出**：采集线程只写原始 spool 帧（`collect.compress` 可开压缩），
   导出在后台线程完成；
   网络、编码、LeRobot 版本问题都不会破坏已经录到的原始数据。
6. **坐标系/单位写死在契约里**：位姿是 `xyz + rotvec(rad)`，深度是
   `uint16 mm, 0 无效`，外参是 `T_world_camera`（光学系 x 右 / y 下 / z 前）。

---

## 2. 目录结构

```text
robot_toolkit/
├── __init__.py               # 公共导出 + 版本
├── __main__.py               # python -m robot_toolkit，与 run.py 等价
├── run.py                    # 唯一启动入口：选解释器 -> tasks（配置文件启动）
├── cli.py                    # 统一命令行：selftest / demo / calib-* / piper-* / doctor / station-*
├── task_runner.py            # 兼容入口，实现在 tasks/
├── tasks/                    # 每个模式一个模块
│   ├── config.py             # 任务 JSON 发现、加载、校验
│   ├── options.py            # 各模式的选项 dataclass
│   ├── build.py              # 机器人/夹爪/相机的共用构造
│   ├── teach.py replay.py export.py collect.py
│   ├── master_slave.py hand_demo.py calibrate.py session.py safety.py
│   └── cli.py                # 计划、分派与参数解析
├── config.py                 # JSON + dataclass 递归配置
├── runtime/
│   ├── profiles.py           # 由配置构建 mock / ur_rtde / agx_piper / mujoco 后端
│   ├── robot_platform.py     # RobotPlatform：统一状态/动作/证据
│   ├── link_check.py         # 只读连接自检（机器人/从臂/夹爪/相机/CAN）
│   └── reports.py            # 面向 agent 的操作汇报视图
├── perception/
│   ├── perception.py         # 感知帧与外部工具编排
│   ├── scene.py              # 场景估计与布局校验
│   ├── obstacle_map.py       # 点云 -> 占据栅格
│   ├── reconstruction.py     # 多视角重建
│   ├── robokit_sdf.py        # robokit TSDF/ESDF -> NumPy 距离场（可选依赖）
│   └── external_tools.py     # 外部视觉工具配置（SAM3 等）
├── control/
│   ├── chunks.py             # 绝对动作块 + 本地 SequenceSource
│   ├── continuous.py         # 连续参考、共享动作时钟、跟踪/夹爪门控
│   ├── robokit_planner.py    # robokit 规划器 + 本库安全校验（可选依赖）
│   ├── drake_planner.py      # Drake 轨迹优化规划（RRT 兜底，碰撞检查复核；可选依赖）
│   └── contact.py            # 关节力矩残差 -> 接触检测模型与运动中监测
├── core/
│   ├── conventions.py        # RobotSpec / GripperSpec，7 维契约
│   ├── mathutils.py          # 位姿/旋转/四元数/齐次变换（纯 NumPy）
│   ├── reference.py          # 连续运动参考生成（Ruckig；旧回退仅供离线实验）
│   ├── rate.py               # 定频循环 + 超时统计
│   ├── collision.py          # 碰撞检查接口 + 球体后端（障碍物、自碰撞、深度障碍）
│   └── drake_collision.py    # Drake 后端：URDF 网格凸包、附加物（如腕部相机）、自碰撞
├── robot/
│   ├── base.py               # RobotBackend / RobotState / Capabilities
│   ├── mock.py               # 一阶关节模型（可带 FK/IK），测试与演示用
│   ├── mujoco.py             # 通用 MuJoCo 机械臂后端 + DLS IK
│   ├── ur_rtde.py            # UR3/UR5/UR10（CB3 & e-Series）
│   ├── agx_piper.py          # AgileX Piper / Piper X（pyAgxArm）
│   ├── ik.py / drake_ik.py   # 宿主侧 IK：robokit（GPU）/ Drake（CPU）
│   └── safety.py             # SafeRobot 装饰器
├── safety/
│   ├── limits.py             # JointLimits / SafetyGuard / WorkspaceBox / Watchdog
│   └── envelope.py           # 人工引导录制并回放的安全包络
├── gripper/
│   ├── base.py               # GripperBackend（统一用米）
│   ├── mock.py               # 有限速度的 MockGripper
│   ├── callback.py           # 任意读写函数 -> 夹爪接口
│   ├── robotiq.py            # Robotiq 2F：mock / URScript / URCap / Modbus
│   └── agx.py                # AgileX AgxGripper（通过 Piper 后端）
├── camera/
│   ├── base.py               # Camera / CameraFrame / ThreadedCamera
│   ├── mock.py               # 合成彩色 + 深度
│   ├── opencv.py             # USB 摄像头
│   ├── realsense.py          # RealSense 彩色 + 对齐深度
│   └── hub.py                # 多相机同步快照 + 过期检测
├── teleop/
│   ├── base.py               # TeleopCommand / TeleopBridge / ScriptedSource
│   ├── mapping.py            # 设备无关的笛卡尔映射 + 工作空间限位
│   ├── joycon.py             # Joy-Con 适配器（不直接连机器人）
│   ├── joycon_buttons.py     # Joy-Con 按键 hub（session / 示教）
│   └── runner.py             # servo_l / move_p 两种后端的通用控制循环
├── teach/
│   ├── trajectory.py         # 轨迹模型、平滑、重采样、停顿检测、夹爪事件
│   ├── recorder.py           # 拖动示教采样
│   ├── console.py            # 通用键盘拖动示教（任意后端）
│   ├── replay.py             # 变速回放、事件、急停/中止
│   └── editor.py             # 补标记、裁剪、变速、摘要
├── collect/
│   ├── schema.py             # 数据集契约 + LeRobot features
│   ├── recorder.py           # 异步 episode 录制（帧落盘 + 后台导出）
│   ├── session.py            # 机器人/夹爪/相机 -> episode 采集会话
│   ├── passive.py            # 被动采样循环（只读，供主从示教/配置驱动复用）
│   ├── hand_demo.py          # 仅视频的人手演示采集（预留手部跟踪接口）
│   ├── speech.py             # 语音播报（蓝牙保持流、抢占与重试）
│   ├── audio.py              # 提示音与唤醒音
│   ├── observation.py        # CameraFrame -> images/depth
│   └── export.py             # LeRobot / manifest / 视频数据集导出
├── calibrate/
│   ├── intrinsics.py         # 纯 NumPy Zhang 标定（可选 OpenCV 精修）
│   ├── handeye.py  ****          # 纯 NumPy Park-Martin AX=XB
│   ├── capture.py            # 棋盘格/ChArUco/双图案板检测 + 机器人位姿采集
│   ├── hybrid.py             # 同页 ChArUco + AprilGrid 双图案板
│   ├── board_shape.py        # 板面形变优化变量（二次曲面 / 双图案折角）
│   ├── intrinsics_auto.py    # 自动内参扫描（让板走到画面四边）
│   ├── store.py              # JSON 标定存储、旧配置导入/导出
│   └── contact.py            # 接触检测标定：空载运动采集力矩 + 拟合（cli calib-contact）
├── examples/
│   ├── mock_pipeline.py      # 完整离线链路示例
│   ├── piper_control.py      # Piper / Piper X 真机读写示例
│   ├── piper_teach.py        # Piper 键盘示教 + 轨迹回放（无需相机）
│   ├── piper_collect.py      # Piper 主从示教被动采样 / 遥控 / 轨迹 -> 数据集
│   └── joycon_teleop.py      # 同一 Joy-Con 栈驱动 UR5e / Piper X
├── assets/                   # 可打印的 ChArUco 标定板（PDF / PNG）
├── deploy/                   # robot-station.service：工作站 systemd 用户服务模板
├── docs/                     # 手册：piper.md、teleop.md、real_robot_run.md、motion_speed.md 等
├── pyproject.toml            # 打包配置；可选依赖 extras 清单见 5.0 节
├── requirements/             # 按用途拆分的依赖清单（见 requirements/README.md）
└── tests/                    # 纯 NumPy 测试
```

任务配置放在本项目的 `robot_toolkit/configs/tasks/*.json`；`task_runner` 会按
`ROBOT_TASK_CONFIG_DIR` → 项目 `configs/tasks` → 工作区 `configs/tasks` →
`outputs/robot_tasks/<name>/task.json` 的顺序查找。

---

## 3. 跨平台边界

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

`python -m robot_toolkit.cli doctor` 按功能分组打印可选依赖，缺失项会直接给出对应的
`pip install -e ".[extra]"`，同时显示当前平台和默认串口（安装清单见 5.0 节）。
上层的坐标系、单位、状态/动作维度和安全逻辑保持一致；跨平台验证应覆盖
`mock`、真实机器人、相机、手柄、键盘和 LeRobot 导出，而不是只看 Python 能否导入。

## 4. 统一契约

### 4.1 状态与动作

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

### 4.2 相机与深度

| 项目 | 约定 |
| --- | --- |
| 彩色 | `HxWx3 uint8`，RGB 顺序 |
| 深度 | `HxW uint16`，毫米，`0` 无效 |
| 内参 | 3×3 `K` |
| 外参 | `T_world_camera`，相机光学系 x 右 / y 下 / z 前 |
| 时间 | 主机 `perf_counter()` 秒；多相机可用同一时钟比较新旧 |

### 4.3 数据集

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

## 5. 快速开始

### 5.0 安装：先决定要驱动什么

**有源码时不需要安装 `robot_toolkit` 本身。** 在仓库根目录直接 `python run.py ...`
就能跑，`run.py` 会自己把父目录加进 `sys.path`。只有两种场景才需要
`pip install -e .`：想在任意目录或别的项目里 `import robot_toolkit`，
或者想用下面的 extras 一次装齐第三方依赖。

目录约定（和是否安装无关）：

| 命令 | 可以在哪执行 |
|---|---|
| `python run.py ...` | 仓库根目录 `robot_toolkit/` |
| `python -m robot_toolkit.cli ...` | **仓库根目录的父目录**，或任意目录并设 `PYTHONPATH` 指向父目录 |
| `python -m robot_toolkit.examples...` | 同上 |

在包目录内部直接执行 `python -m robot_toolkit.cli` 会报
`No module named 'robot_toolkit'`——这是包名解析规则，不是没装依赖。

**核心只依赖 NumPy**，装完就能跑自检、离线演示、mock 全链路和示教/回放/采集。
其余能力全部按需选装，没有装对应 SDK 时相关命令会明确报缺依赖，不会静默降级。

| 要做什么 | extra | 安装内容 |
|---|---|---|
| 离线自检 / mock / 示教回放 / 无相机采集 | 无 | 仅 `numpy` |
| 标定、ChArUco、图像质量评估、标定位姿规划 | `vision` | `opencv-python`、`scipy` |
| 连续动作流（`auto` / `ruckig`） | `control` | `ruckig` |
| 网格碰撞检查、IK、轨迹规划（任意有 URDF 的机械臂；配置选 `drake` 后端时必需） | `collision` | `drake`（CPU，pip 直接安装） |
| UR3 / UR5 / UR10 真机（CB3 与 e-Series） | `ur` | `ur_rtde` |
| RealSense 彩色 + 对齐深度 | `cameras` | `pyrealsense2`、`opencv-python` |
| USB 摄像头 | `vision` 或 `cameras` | `opencv-python` |
| Piper / Piper X（CAN） | `piper` | `pyAgxArm`、`python-can`（Windows 另需 CAN 插件） |
| Robotiq 经 Modbus（`tool_modbus` / `modbus_rtu`） | `modbus` | `pymodbus` |
| Agent HTTP 服务（`robot_toolkit.agent.uni`） | `server` | `fastapi`、`uvicorn` |
| 导出 / 合并 / 编辑 LeRobot 数据集 | `lerobot` | `lerobot`（版本随现场数据集） |
| 点云与重建 | `reconstruction` | `open3d` |
| MuJoCo 仿真示例 | `sim` | `mujoco`、`Pillow`、`imageio` |
| Joy-Con 遥操 | `joycon` | `hidapi`、`PyGLM`、`scipy`（库本体已内置） |
| Windows 语音播报（`hand_demo` / 提示音） | `voice` | `comtypes`（仅 Windows，其余平台自动降级） |
| GPU 宿主 IK（可选；CPU 上可用 `collision` 里的 Drake IK） | `ik` | `robokit` + `warp`，从 GitHub 安装 |
| 跑单元测试 | `dev` | `pytest` |

```powershell
# 从源码开发（仓库根目录执行；extras 一定要加引号）
pip install -e .                                      # 只跑离线链路
pip install -e ".[vision,control]"                    # 标定 + 连续动作流
pip install -e ".[ur,cameras,server,dev]"             # UR 真机 + 相机 + agent 服务 + 测试
pip install -e ".[piper]"                             # Piper / Piper X
pip install -e ".[cameras,control,collision,piper]"   # agent 工作站 = 通用部分 + 机械臂驱动（UR 把 piper 换成 ur）

# 发布版等价写法
pip install "robot-toolkit[ur,cameras,server]"
```

extras 是 pip 的能力，必须伴随安装本包；如果完全不想安装本包，直接装第三方依赖
也一样能跑。按需逐项安装（与上面的表格一一对应）：

按用途装也可以直接用 `requirements/` 下的清单（与 extras 一一对应，见
[requirements/README.md](./requirements/README.md)）：

```bash
pip install -r requirements/ur5.txt        # UR5 真机
pip install -r requirements/sim.txt        # MuJoCo 仿真
pip install -r requirements/piper.txt      # Piper
```

```powershell
python -m pip install numpy                                        # 核心，必需
python -m pip install "opencv-python>=4.8,<5" "scipy>=1.10"         # vision
python -m pip install "ruckig>=0.12"                                # control
python -m pip install "drake>=1.58"                                 # collision
python -m pip install "ur_rtde>=1.6,<2"                             # ur
python -m pip install "pyrealsense2>=2.54"                          # cameras
python -m pip install "fastapi>=0.110" "uvicorn>=0.29"              # server
python -m pip install "pymodbus>=3.6,<4"                            # modbus
python -m pip install lerobot                                       # lerobot
python -m pip install "open3d>=0.19,<0.20"                          # reconstruction
python -m pip install "mujoco>=3.0" "Pillow>=10" "imageio>=2.31"    # sim
python -m pip install "hidapi>=0.14" "PyGLM>=2.7"                   # joycon
python -m pip install "comtypes>=1.2"                                # voice（仅 Windows）
python -m pip install "pytest>=7"                                   # dev

# Piper 驱动只能从 GitHub 装，见 docs/piper.md；GPU 宿主 IK（robokit）见 robot/ik.py
python -m pip install "python-can>=4.0"
python -m pip install "git+https://github.com/agilexrobotics/pyAgxArm.git"
python -m pip install "git+https://github.com/agilexrobotics/python-can-agx-cando.git"
```

常见组合一条命令（离线 + 标定 + UR 真机 + 相机 + agent + 测试）：

```powershell
python -m pip install numpy scipy "opencv-python>=4.8,<5" "ruckig>=0.12" `
            "ur_rtde>=1.6,<2" "pyrealsense2>=2.54" `
            "fastapi>=0.110" "uvicorn>=0.29" "pytest>=7"
```

装完先自查，缺什么、该装哪个 extra 会直接打出来：

```powershell
python -m robot_toolkit.cli doctor
```

各后端的硬件侧准备（CAN 驱动、RTDE 网络、相机序列号、真机安全）不在 extras 里，
分别见 `docs/piper.md`、`docs/teleop.md`、`docs/real_robot_run.md`。

### 5.1 主入口：配置文件驱动（`run.py`）

真机任务都由 `configs/tasks/<name>.json` 描述（机器人、夹爪、相机、采集参数都在
profile 里），`run.py` 是唯一的启动入口，Windows / macOS / Linux 通用；
仓库自带五个可直接改的 demo 配置：

| 配置 | 机器人 | 模式 |
|---|---|---|
| `hand_demo` | 无机器人（仅相机，录人手演示） | `hand_demo` |
| `piper_master_slave` | Piper X（主从示教，只读采样） | `master_slave` |
| `piper_calibrate` | Piper X + 腕部相机（手动摆位标定） | `calibrate` |
| `piper_calibrate_auto` | Piper X 单臂（自动扫描标定，需 `--yes`） | `calibrate` |
| `ur5e_session` | UR5e + Robotiq（Joy-Con 常驻会话） | `session` |

查找顺序：项目 `robot_toolkit/configs/tasks` → 工作区 `configs/tasks`
（兼容旧配置）→ `outputs/robot_tasks/<name>/task.json`；`ROBOT_TASK_CONFIG_DIR` 可整体覆盖。
`ur5e_session` 里的 `robot.options.ip` 和相机 `serial` 需要在现场按实际设备填。

相机 `kind` 按**相机型号**选，和机器人无关：

| `kind` | 适用 | 关键字段 |
|---|---|---|
| `realsense` | Intel RealSense（D435i 等） | `depth`；`serial` 可选 |
| `opencv` | 普通 UVC/USB 相机 | `index`（0/1/…） |

`serial` 只在**同时接多台同款相机**时必须填（否则两个条目会抢同一台设备）；单台留空即可。
仓库里的 demo 都留空，现场多相机配置可参考 `open_the_door.json`（两台 D435i 各带 serial）。
同一个 RealSense 用 `opencv` 也能出图（走 UVC RGB 通道），但没有深度和真实内参，
所以录制数据集时应优先用 `realsense`。枚举已连接的设备：

```powershell
python -c "from robot_toolkit.camera.realsense import list_devices; print(list_devices())"
```

```powershell
python run.py --list                       # 列出可用任务（工作区 + 仓库 demo）
python run.py ur5e_session                 # UR5e：Joy-Con 常驻会话（B 示教 / X×2 回放采集）
python run.py piper_master_slave           # Piper 主从示教：链路就绪即录，空格结束保存，q 退出
```

```bash
# Linux / macOS
python run.py --list
python run.py ur5e_session
```

配置里已经写全了采集参数，所以**不需要尾巴参数**。默认和 UR5 的 `collect` 一样是
**一条命令就开录**：链路就绪后立即录制，操作员按空格结束并保存（再按空格录下一条），
不设时长、不设帧数上限。

需要无人值守/测试时才显式打开限制：

| 字段 | 默认 | 作用 |
|---|---|---|
| `master_slave.auto_record` | `true` | 启动即录；设 `false` 改成按空格才开始 |
| `master_slave.sample_seconds` | `0` | `>0` 才启用「到点自动结束」的总时长窗口 |
| `collect.max_frames` | `0` | `0` = 单条 episode 不限帧数；`>0` 才截断 |
| `master_slave.fps` | `30` | 采集频率，建议与相机帧率对齐 |
| `collect.feature_names` | `unit` | 列标签风格：`unit` = `joint_1.rad` / `piper_gripper.width_m`；`pos` = `joint_1.pos` / `gripper.pos`（LeRobot 社区惯例，仅改标签，数值与列顺序不变） |
| `collect.compress` | `false` | 是否压缩 spool 的 `.npz` 帧。`false` 写原始帧：640×480 RGB+深度约 1.5 MB/帧（30 Hz ≈ 45 MB/s），但每帧只要 ~3 ms；`true` 省约 5% 空间却要 ~50 ms/帧，30 Hz 会撑爆写队列并中断 episode |

CLI 的 `--auto-record` / `--sample-seconds` / `--dataset-root` / `--mock` 只是临时覆盖：

```powershell
python run.py piper_master_slave master_slave --dry-run        # 不连硬件，只看解析结果
python run.py piper_master_slave --mock --sample-seconds 5      # 离线跑通链路
```

写盘说明：原始帧落在 `outputs/robot_tasks/<slug>/dataset/<会话>/take_*/`，导出成 LeRobot
之后并不删除（保留是为了以后能重导）。10 s / 30 Hz / 640×480 RGB+深度 的一条大约 460 MB，
长条建议关掉相机 `depth` 或打开 `collect.compress`。

### 5.2 人手演示采集（仅视频）

有些演示只需要录下人的操作过程，不需要机械臂状态和动作。`hand_demo` 模式复用同一套
任务配置、按键录制、take 落盘和导出流程，只是数据集里**只有视频**：

```powershell
python run.py hand_demo                              # 启动后按空格开始；空格保存，再按开始下一条
python run.py hand_demo --input joycon               # 用 Joy-Con：B 开始，A 保存，- 退出
python run.py hand_demo hand_demo --dry-run          # 不接硬件，只看解析结果
python run.py hand_demo --mock --sample-seconds 5    # 离线跑通链路
```

按键：空格结束并保存（再按开始下一条），`x` 丢弃当前片段，`d` 删除最后一条
（按两次确认），`q` 退出。
语音播报默认开启（开始录制 / 第 N 条已保存 / 已丢弃 / 已删除 / 采集结束），临时关闭用
`python run.py hand_demo --no-voice`。播报实现与旧项目一致：Windows 使用 SAPI
（`comtypes`，并带蓝牙音频保持流），macOS 使用系统 `say -v Tingting`；
Linux 没有语音引擎时回退为提示音。
想沿用 Joy-Con 连续录很多条时，把 `hand_demo.input` 设为 `joycon`：按键与 `session`
模式一致——B 开始、A 结束保存、Y 取消当前（按两次）、加号键删除最后一条
（按两次确认）、Home 查看状态、`-` 退出；X/R 在仅视频模式没有对应动作，
不会执行任何操作。

| 字段 | 默认 | 作用 |
|---|---|---|
| `collect.cameras` | — | 复用相机配置；可配一个或多个视角 |
| `hand_demo.fps` | `0` | `0` = 使用 `collect.fps`；只有需要单独给人手演示设帧率时才填正数 |
| `hand_demo.auto_record` | `false` | 启动后等 B/空格开始；设 `true` 才启动即录 |
| `hand_demo.sample_seconds` | `0` | `>0` 时到点自动结束 |
| `collect.max_frames` | `0` | 单条片段帧数上限；达到后保存并结束会话 |
| `collect.record_state_action` | `true` | `false` 只记录相机，不写 `observation.state`/`action`（`hand_demo` 必须为 `false`） |
| `collect.export` | `lerobot` | 与机械臂采集相同：`lerobot` 或 `manifest` |
| `hand_demo.input` | `keyboard` | `keyboard` 或 `joycon` |
| `hand_demo.voice` | `true` | 开始/保存/丢弃时语音播报（复用旧项目的 `speech.py`）；`--no-voice` 可临时关闭 |
| `hand_demo.tracker` | `""` | 预留：手部跟踪通道名；目前只提示，跟踪结果会写成 spool 的 `tracker_*` 附加字段 |

输出是标准 **LeRobot v3** 数据集，与机械臂采集同构；因为
`collect.record_state_action=false`，features 里只有相机：

```text
<root>/<slug>/dataset/<会话>/
├── take_<id>/*.npz              # 原始 spool 帧（保留，可重导）
└── dataset/                     # LeRobot 数据集
    ├── data/chunk-000/file-000.parquet
    ├── videos/observation.images.front/chunk-000/file-000.mp4
    ├── meta/info.json           # features 只有 observation.images.front
    ├── meta/tasks.parquet
    └── meta/capture_contract.json
```

手部跟踪的预留扩展点是 `collect.hand_demo.HandTracker.read(timestamp, images)`：
返回的 dict 会作为 `tracker_*` 字段写入 spool 帧，默认不启用。

### 5.3 标定（棋盘格）

标定同样是配置驱动（`mode: "calibrate"`），采集和求解都在一个循环里：

```json
"mode": "calibrate",
"calibrate": {
  "kind": "handeye",         // handeye | intrinsics | both
  "eye": "eye_in_hand",      // eye_in_hand | eye_to_hand
  "camera": "wrist_camera",
  "pattern": [9, 6],         // 棋盘内角点数
  "square_size": 0.025,      // 米
  "min_samples": 8,
  "path": "",                // 空 = outputs/robot_tasks/<slug>/calibration.json
  "apply": false             // 求解后立即应用到相机对象
}
```

```powershell
python run.py piper_calibrate            # 空格=采集一帧，s=求解并保存，q=退出
```

- `handeye` 用从臂 `TCP`（含 `robot.options.tcp_offset`）+ 腕部相机；`intrinsics` 只采棋盘视角、不读机器人位姿；
- 主从联动时摆位就是拖主臂，命令本身**不发送任何运动指令**；
- 输出是 `CalibrationStore` JSON，可用 `python -m robot_toolkit.cli calib-show <path>` 查看摘要。

标定板可以是普通棋盘格（`board: "chessboard"`）、ChArUco（`board: "charuco"`），
或一张纸上同时印 ChArUco + AprilGrid 的双图案板（`board: "hybrid"`）。纸贴在木板上
不平可以当优化变量解：`shape: "quadratic"`（整板二次曲面）或 `shape: "fold"`
（双图案板两块之间的相对倾斜），与手眼变换一起求解。细节、实测偏移和验收方式见
[calibrate/README.md](calibrate/README.md)。

**全自动扫描**（只适用于主机单独控制的一台臂；会移动机械臂，必须 `--yes`）：

```powershell
python run.py piper_calibrate_auto --yes
```

流程：按 `pose_count` 生成位姿（或直接用 `poses` 数组）→ 逐点 `move_j` → 停 `settle_s` →
检测棋盘 → 攒够 `min_samples` 自动求解保存；检测失败的位姿自动跳过，最后按实际样本数决定是否保存。

```json
"calibrate": {
  "auto": true, "pose_count": 12, "pose_delta_rad": 0.25, "pose_seed": 0,
  "settle_s": 0.8, "speed_scale": 0.2, "poses": []
}
```

⚠️ 主从**硬件联动**下不能用这个自动模式（发运动指令会打断联动）；那种接线只能用手动摆位版 `piper_calibrate`。

#### 标定质量协议与独立验证

粗标定引导的固定视角规划通过 `calibrate/plan_cli.py` 生成：

模块边界、其他机械臂接入要求及离线测试见
[标定与安全模块复用](docs/calibration_architecture.md)。

```bash
python -m robot_toolkit.calibrate.plan_cli --task configs/tasks/piper_calibrate_auto.json \
  --solution /path/to/solution.json --anchor configs/poses/piper_x_default.json \
  --out outputs/calibration_plans/new_plan
python run.py piper_calibrate_auto --pose-plan outputs/calibration_plans/new_plan/plan.json --yes
```

规划只读取机器人/FK，不使能、不发运动目标。候选采用确定性 Halton 关节采样
（保持原有 ±0.25 rad 幅度），利用粗标定预测整板位置，要求 24 px 画面余量、
6%–75% 图像占比、≤55° 斜视角，并按相机朝向、画面位置和距离的差异挑选视角。
规划结果包含预测轮廓 SVG、27 个 train + 8 个 verify 位姿和安全边界快照。
这是基于 FK 的可见性筛选，不是 IK 笛卡尔轨迹规划，也不能保证一定提高标定精度。

当前 `piper_calibrate_auto` 默认使用本地生成的
`outputs/calibration_plans/wrist_guided_v1/plan.json`，等待时间为 3 秒。
重跑同一清单会先检查到保存 anchor 的路径并低速回位，然后按固定顺序采样。
任何到位/检测失败都会中止，保留已采数据，避免样本角色错位；安全边界、
相机/板参数、FK 模型变化时拒绝旧清单。相机安装和标定板移动后应重新粗标定与规划。
每轮保存清单 ID、目标关节、实际关节、到位偏差、等待时间与原始图像。
`--verify-solution` 是另一套独立验证入口，会清除默认清单，不允许与 `--pose-plan` 混用。

`piper_calibrate` / `piper_calibrate_auto` 现采用旧 UR5 协议：7×10 ChArUco、
26 mm 方格、19.5 mm 标记、DICT_5X5_100；27 个有效标定位姿，每处聚合 6 个
不同的新帧，再采 8 个留出验证位姿。`pose_count=128` 是自动模式的候选上限，
不是样本数；目标为 35 个有效位姿，板子需要在整个过程中保持固定。
保留 Piper 现有的关节扰动幅度、停稳时间和速度，未复制 UR5 的笛卡尔运动幅度。
自动任务通过 `robot.limits.workspace` 启用末端空间保护：使用保存包络的 XYZ
边界向内收缩 30 mm，按 ≤0.01 rad 的关节间隔检查 FK 路径，执行时检查实测
TCP、FK 一致性及每个插值目标。标定规划另留 10 mm 跟踪余量，硬件关节限位
仍参与筛选。仅支持有可信 FK 的后端；缺失 FK/反馈时拒绝运动。
这属于采样式末端保护，不是连续碰撞证明，也不覆盖肘部、夹具和墙面的碰撞。
当前场地配置只启用 Y 双侧与 Z 下侧：
`lower_enabled=[false,true,true]`、`upper_enabled=[false,true,false]`（XYZ 顺序）。
以当前保存包络计，保护边界为 Y ∈ [-0.142934, 0.203792] m、
Z ≥ 0.114475 m；标定候选路径另留 0.01 m。它们是拖动范围推导的操作边界，
不是实测墙面/桌面位置。若更换夹具或相机安装，需重新核对末端占用空间。

数值层 `calibrate/quality.py` 不依赖机器人 SDK，捕获层 `calibrate/protocol.py`
只使用通用相机/机器人接口。求解先用 AX=XB 初始化，再做鲁棒重投影优化和异常
视角剔除；以两折交叉验证选择原厂或重标内参，PnP、求解和保存使用同一套内参。
依赖 NumPy、OpenCV（含 aruco）和 SciPy。硬件适配和运动规划仍由任务配置决定。

每次运行产生时间戳子目录，保留 `views.json`、原始图片、`solution.json`、
`calibration.json`、`report.json`、`verify.json` 和 `overlays/`。
绿色圈为检测点、红色十字为预测点、黄色线为残差。离线数据没有图片时使用空白
底图；不会伪造实拍画面。样本不足会保存观测与 `incomplete.json`，不会产出新解。
拟合满足 27 个而验证不足 8 个时，会保存候选解并将验证标为不足，退出码为 1。

验证使用冻结的解，报告每视角/均值/最差像素误差、深度误差及独立重解偏差。
腕部均值阈值为通过 ≤1 px、一般 ≤2 px；外部为 ≤1.5 / ≤3 px。
深度分别使用 4/8 mm 和 6/12 mm 阈值，单独报告；`status` 是重投影判定，
不能替代真实任务的定位精度验收。独立重解保持所选内参不变，避免把内参变化混入外参漂移。
重复采样位姿、验证复用拟合位姿、相机/板子参数不匹配会拒绝。
结果默认不自动应用。

已有新格式解时，可以单独采 8 个验证位姿（自动模式仍需要 `--yes`）：

```bash
python run.py piper_calibrate_auto --verify-solution /absolute/path/solution.json --yes
# 手动摆位/被动采样使用 piper_calibrate，空格采一个多帧位姿，s 保存。
python run.py piper_calibrate --verify-solution /absolute/path/solution.json
```

旧的仅包含 `calibration.json` 的 Piper 结果缺少原始观测和固定板位姿，
且使用了旧尺寸，不能直接补做这种验证，需要重新采集。

完全离线地重算、验证（`--out` 使用新目录）：

```bash
python -m robot_toolkit.calibrate.quality_cli solve views.json --out solved
python -m robot_toolkit.calibrate.quality_cli verify verify_views.json --solution solved/solution.json --out checked
python -m robot_toolkit.examples.calibration_regression /path/ur5_calib_package_20261020.zip --out regression
```

解释器选择（不写死任何本机路径）：

1. 环境变量 `ROBOT_TOOLKIT_PYTHON`
2. `run.py` 同目录或上级目录的 `.robot_toolkit_python` 文件（内容为解释器路径，已 gitignore；
   在工作区根目录放一份，仓库里的 `run.py` 也能找到）
3. PATH 里的 `py` / `python`

需要 LeRobot 导出时，把上面任一项指向装了 `lerobot` 的环境；否则把任务 JSON 的
`collect.export` 改成 `manifest`。

### 5.4 诊断与单模块命令

以下命令都在**仓库根目录的父目录**执行（或先设 `PYTHONPATH` 指向它）；若已
`pip install -e .`，则任意目录均可。

```powershell
# 不接硬件，验证核心数学、接口和录制链路
python -m robot_toolkit.cli selftest

# 查看统一契约 / 已安装的可选 SDK
python -m robot_toolkit.cli info
python -m robot_toolkit.cli doctor

# Piper X 只读自检（真实 CAN；加 --mock 可不接硬件）
python -m robot_toolkit.cli piper-check --model piper_x

# Piper 总线被动扫描：列出总线上出现的 CAN ID / 帧率，判断有几台手臂在线
python -m robot_toolkit.cli piper-scan --seconds 3

# 恢复主从示教：广播 0x470 联动配置（--yes 确认；一次只给一台手臂上电）
python -m robot_toolkit.cli piper-linkage --role leader --yes
python -m robot_toolkit.cli piper-linkage --role follower --yes

# 主从示教直接采样（只读，不发送任何报文；空格=开始/结束一条 episode）
python -m robot_toolkit.examples.piper_collect --source master-slave --fps 15

# Piper X 控制示例（需要 --yes；安装/CAN/固件详见 docs/piper.md）
python -m robot_toolkit.examples.piper_control --enable

# Piper X 键盘拖动示教（无相机；空格切换夹爪，s 保存）
python -m robot_toolkit.examples.piper_teach --name piper_01 --speed-percent 20

# Joy-Con 遥操；同一脚本换 --robot ur_rtde 即可驱动 UR5e
python -m robot_toolkit.examples.joycon_teleop --robot piper_x --yes

# 离线全链路：脚本遥操 -> 示教录制 -> 回放 -> 采集 -> manifest 导出
python -m robot_toolkit.cli demo --out outputs\robot_toolkit_demo

# 单元测试（纯 NumPy；LeRobot 相关测试按环境自动跳过）
python -m pytest tests -q
```

真机任务由 `tasks/` 读取的任务 JSON 驱动，`robot` / `gripper` /
`camera` 都由 profile 决定（见 `runtime/profiles.py`），业务启动器放在应用层。
`run.py` 只是把包路径和解释器选好，然后转给 `tasks`。

`demo` 会生成：

```text
outputs/robot_toolkit_demo/
├── trajectories/trajectory.npz|json   # 示教轨迹
├── collect/<session>/dataset/          # 采集结果（episodes.jsonl + schema.json）
└── summary.json
```

### 5.5 真机环境准备与 UR5e 启动案例

依赖清单见 [5.0 安装](#50-安装先决定要驱动什么)；本节只讲现场解释器怎么固定和自查。
原则是两层：本库本身只要 NumPy；机器人 SDK 装在现场用的解释器里。

```bash
# 解释器换成现场用的 venv，仓库路径换成自己的 checkout
$PY -m pip install -e /path/to/robot_toolkit              # 本库
$PY -m pip install pyrealsense2                           # RealSense 相机
$PY -m pip install -e "/path/to/robot_toolkit[piper]"     # Piper：pyAgxArm + python-can
$PY -m pip install ur_rtde                                # UR5e：rtde_control / rtde_receive
```

不需要 activate。`run.py` 会按 5.3 节的顺序选解释器，`cli doctor` 会列出缺什么：

```bash
python -m robot_toolkit.cli doctor    # 解释器、平台、各 SDK 是否就绪
```

| 缺什么 | 影响 | 处理 |
|---|---|---|
| `pyrealsense2` | 相机打不开 | `pip install pyrealsense2` |
| `pyAgxArm` | Piper 连不上 CAN | 装 `[piper]` extra |
| `rtde_control` | UR5e 连接直接报错 | `pip install ur_rtde` |

**UR5e 案例**（先 `--mock` 只看计划，不碰硬件）：

```bash
python -m robot_toolkit.cli nudge ur5e_agent 0 0 3 --mock
# start xyz_m [0.0, 0.0, 0.0]
# delta_m [0.0, 0.0, 0.03] steps 2 (max 0.0285 m per step)
# mock: nothing sent to hardware
```

真机（**会让机械臂动**，先在现场确认急停可用）：

```bash
python -m robot_toolkit.cli nudge ur5e_agent 0 0 3 --yes
# step 1/2 accepted=True outcome=completed
# end xyz_m [...]
```

只读观察用 agent 服务（`--execute` 才能动，默认只观察）：

```bash
python -m robot_toolkit.agent.uni ur5e_agent \
  --run-id ur5e-observe-1 --instruction "observe scene" --output-dir /tmp/ur5e-observe
```

上真机前必须确认 `configs/tasks/ur5e_agent.json`：

- `robot.options.ip`（当前 `192.168.1.50`）与 `gripper.options.urcap_port`（63352）对应现场设备
- 两个相机 `serial`：腕部 `846112070112`、外部 `342522071753`
- `agent.T_world_base` 仍是单位矩阵，需要按场景标定后填入

标定在 `configs/calibration/ur5e_collect_cameras.json`（腕部 eye-in-hand、外部 eye-to-hand）。

`execute` 只起服务、等规划器客户端发 `/steps`；`INSTRUCTION` 只是元数据，不会自己动。
要验证位移用 `nudge`，要跑完整一局接 StrangeLoop 的中间件。

---

## 6. 核心用法

### 6.1 同一个控制循环，驱动仿真或真机

```python
from robot_toolkit.profiles import build_robot
from robot_toolkit.robot import SafeRobot
from robot_toolkit.core.safety import JointLimits, SafetyGuard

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

### 6.2 遥操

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

### 6.3 示教与回放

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

### 6.4 连续动作流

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
  [控制契约与实机经验](docs/control_contract.md)。
* Robotiq URCap 可设置 `require_fresh_measurement=true`：实测宽度超过 1 秒
  未更新时直接报错，不再用最后的目标宽度冒充观测。

### 6.5 采集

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

### 6.6 标定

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

## 7. 接入一台新机械臂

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

然后注册到 `profiles.build_robot()`（或直接实例化），即可使用全部遥操、
示教、回放、采集和标定能力。夹爪实现 `GripperBackend`（或直接用
`CallbackGripper` 包住 SDK 的读写函数），相机实现 `Camera.read()`。

Piper：`RobotSpec.piper_x()` 已经提供关节/夹爪命名；真机按上面的模板包一层
`piper_sdk`（CAN 读写）即可，仿真则直接复用 `MujocoRobot`，把模型里的
关节名和执行器名传进去。UR 与 MuJoCo 已经各有一个完整实现可参考。

---

## 8. 真机与仿真如何统一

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

## 9. 依赖

| 功能 | 必需 | 可选 |
| --- | --- | --- |
| 核心、示教、标定数学、manifest 导出 | NumPy | SciPy（本项目未使用） |
| MuJoCo 后端 | — | `mujoco` |
| UR 真机 | — | `ur_rtde` |
| RealSense | — | `pyrealsense2` |
| USB 相机 / 棋盘格检测 | — | `opencv-python` |
| 语音播报 | — | Windows：`comtypes`（SAPI）+ 蓝牙保持流；macOS：系统 `say`；Linux：提示音回退 |
| LeRobot 导出 | — | `lerobot>=0.4.3` |
| Robotiq Modbus | — | `pymodbus` |

`python -m robot_toolkit.cli doctor` 会列出本机实际可用的组件。

### 已验证组合

* 基础环境（NumPy 2.1）：99 个测试通过（1 个按环境跳过），`selftest` 7/7；
* MuJoCo 3.8.1 + 现有 UR5e Menagerie 场景：`servo_l` 误差 0.15 mm、`move_j` 收敛；
* LeRobot 0.6.1：单 episode 导出、追加第二个 episode、深度 side-car 均通过。

---

## 10. 安全

* 真机第一次回放务必 `speed_scale=0.3`，人守在急停旁；
* `Replayer` 会在超速时直接拒绝，除非显式 `allow_fast=True`；
* `SafeRobot` 同时做关节限位和单步限幅；`servo_l` 后会复核关节增量；
* `CameraHub.snapshot(strict=True)` 会拒绝过期帧，避免用旧图像采集；
* `TeachRecorder` / `EpisodeRecorder` 的失败只影响当前 episode，不会删除已保存数据。

仿真里验证过的映射、轨迹和数据集，迁移到真机前仍需完成：限位、急停、
TCP/负载、手眼外参、夹爪开度标定。
