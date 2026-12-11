# 任务配置：采集、示教、标定与现场命令

所有真机流程都由 `configs/tasks/<name>.json` 描述，用 `rtk task <name> [mode]` 启动。
本文是从旧 README 拆出来的完整参考；入门先看 [README](../README.md)。

## 主入口：配置文件驱动（`rtk task`）

真机任务都由 `configs/tasks/<name>.json` 描述（机器人、夹爪、相机、采集参数都在
profile 里），`rtk task` 是启动入口，Windows / macOS / Linux 通用；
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
rtk task --list                       # 列出可用任务（工作区 + 仓库 demo）
rtk task ur5e_session                 # UR5e：Joy-Con 常驻会话（B 示教 / X×2 回放采集）
rtk task piper_master_slave           # Piper 主从示教：链路就绪即录，空格结束保存，q 退出
```

```bash
# Linux / macOS
rtk task --list
rtk task ur5e_session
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
rtk task piper_master_slave master_slave --dry-run        # 不连硬件，只看解析结果
rtk task piper_master_slave --mock --sample-seconds 5      # 离线跑通链路
```

写盘说明：原始帧落在 `outputs/robot_tasks/<slug>/dataset/<会话>/take_*/`，导出成 LeRobot
之后并不删除（保留是为了以后能重导）。10 s / 30 Hz / 640×480 RGB+深度 的一条大约 460 MB，
长条建议关掉相机 `depth` 或打开 `collect.compress`。

## 人手演示采集（仅视频）

有些演示只需要录下人的操作过程，不需要机械臂状态和动作。`hand_demo` 模式复用同一套
任务配置、按键录制、take 落盘和导出流程，只是数据集里**只有视频**：

```powershell
rtk task hand_demo                              # 启动后按空格开始；空格保存，再按开始下一条
rtk task hand_demo --input joycon               # 用 Joy-Con：B 开始，A 保存，- 退出
rtk task hand_demo hand_demo --dry-run          # 不接硬件，只看解析结果
rtk task hand_demo --mock --sample-seconds 5    # 离线跑通链路
```

按键：空格结束并保存（再按开始下一条），`x` 丢弃当前片段，`d` 删除最后一条
（按两次确认），`q` 退出。
语音播报默认开启（开始录制 / 第 N 条已保存 / 已丢弃 / 已删除 / 采集结束），临时关闭用
`rtk task hand_demo --no-voice`。播报实现与旧项目一致：Windows 使用 SAPI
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

## 标定（棋盘格）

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
rtk task piper_calibrate            # 空格=采集一帧，s=求解并保存，q=退出
```

- `handeye` 用从臂 `TCP`（含 `robot.options.tcp_offset`）+ 腕部相机；`intrinsics` 只采棋盘视角、不读机器人位姿；
- 主从联动时摆位就是拖主臂，命令本身**不发送任何运动指令**；
- 输出是 `CalibrationStore` JSON，可用 `rtk calib-show <path>` 查看摘要。

标定板可以是普通棋盘格（`board: "chessboard"`）、ChArUco（`board: "charuco"`），
或一张纸上同时印 ChArUco + AprilGrid 的双图案板（`board: "hybrid"`）。纸贴在木板上
不平可以当优化变量解：`shape: "quadratic"`（整板二次曲面）或 `shape: "fold"`
（双图案板两块之间的相对倾斜），与手眼变换一起求解。细节、实测偏移和验收方式见
[calibrate/README.md](../calibrate/README.md)。

**全自动扫描**（只适用于主机单独控制的一台臂；会移动机械臂，必须 `--yes`）：

```powershell
rtk task piper_calibrate_auto --yes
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

### 标定质量协议与独立验证

粗标定引导的固定视角规划通过 `calibrate/plan_cli.py` 生成：

模块边界、其他机械臂接入要求及离线测试见
[标定与安全模块复用](calibration_architecture.md)。

```bash
python -m robot_toolkit.calibrate.plan_cli --task configs/tasks/piper_calibrate_auto.json \
  --solution /path/to/solution.json --anchor configs/poses/piper_x_default.json \
  --out outputs/calibration_plans/new_plan
rtk task piper_calibrate_auto --pose-plan outputs/calibration_plans/new_plan/plan.json --yes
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
rtk task piper_calibrate_auto --verify-solution /absolute/path/solution.json --yes
# 手动摆位/被动采样使用 piper_calibrate，空格采一个多帧位姿，s 保存。
rtk task piper_calibrate --verify-solution /absolute/path/solution.json
```

旧的仅包含 `calibration.json` 的 Piper 结果缺少原始观测和固定板位姿，
且使用了旧尺寸，不能直接补做这种验证，需要重新采集。

完全离线地重算、验证（`--out` 使用新目录）：

```bash
python -m robot_toolkit.calibrate.quality_cli solve views.json --out solved
python -m robot_toolkit.calibrate.quality_cli verify verify_views.json --solution solved/solution.json --out checked
python -m robot_toolkit.examples.calibration_regression /path/ur5_calib_package_20261020.zip --out regression
```

需要 LeRobot 导出时，在装了 `lerobot` 的环境里安装本库（`pip install -e ".[lerobot]"`）；
否则把任务 JSON 的 `collect.export` 改成 `manifest`。

## 诊断与单模块命令

装好本库后（见 [README 安装](../README.md#安装)），任意目录执行：

```powershell
# 不接硬件，验证核心数学、接口和录制链路
rtk selftest

# 查看统一契约 / 已安装的可选 SDK
rtk info
rtk doctor

# Piper X 只读自检（真实 CAN；加 --mock 可不接硬件）
rtk piper-check --model piper_x

# Piper 总线被动扫描：列出总线上出现的 CAN ID / 帧率，判断有几台手臂在线
rtk piper-scan --seconds 3

# 恢复主从示教：广播 0x470 联动配置（--yes 确认；一次只给一台手臂上电）
rtk piper-linkage --role leader --yes
rtk piper-linkage --role follower --yes

# 主从示教直接采样（只读，不发送任何报文；空格=开始/结束一条 episode）
python -m robot_toolkit.examples.piper_collect --source master-slave --fps 15

# Piper X 控制示例（需要 --yes；安装/CAN/固件详见 docs/piper.md）
python -m robot_toolkit.examples.piper_control --enable

# Piper X 键盘拖动示教（无相机；空格切换夹爪，s 保存）
python -m robot_toolkit.examples.piper_teach --name piper_01 --speed-percent 20

# Joy-Con 遥操；同一脚本换 --robot ur_rtde 即可驱动 UR5e
python -m robot_toolkit.examples.joycon_teleop --robot piper_x --yes

# 离线全链路：脚本遥操 -> 示教录制 -> 回放 -> 采集 -> manifest 导出
rtk demo --out outputs\robot_toolkit_demo

# 单元测试（纯 NumPy；LeRobot 相关测试按环境自动跳过）
python -m pytest tests -q
```

真机任务由 `tasks/` 读取的任务 JSON 驱动，`robot` / `gripper` /
`camera` 都由 profile 决定（见 `runtime/profiles.py`），业务启动器放在应用层。
`rtk task` 只是把命令行转给 `tasks`。

`demo` 会生成：

```text
outputs/robot_toolkit_demo/
├── trajectories/trajectory.npz|json   # 示教轨迹
├── collect/<session>/dataset/          # 采集结果（episodes.jsonl + schema.json）
└── summary.json
```

## 真机环境准备与 UR5e 启动案例

安装见 [README 安装](../README.md#安装)（UR 用 `pip install -e ".[ur5]"`，Piper 用 `".[piper]"`）。
`rtk doctor` 会列出缺什么：

```bash
rtk doctor    # 解释器、平台、各 SDK 是否就绪
```

| 缺什么 | 影响 | 处理 |
|---|---|---|
| `pyrealsense2` | 相机打不开 | `pip install -e ".[cameras]"` |
| `pyAgxArm` | Piper 连不上 CAN | `pip install -e ".[piper-sdk]"` |
| `rtde_control` | UR5e 连接直接报错 | `pip install -e ".[ur]"` |

**UR5e 案例**（先 `--mock` 只看计划，不碰硬件）：

```bash
rtk nudge ur5e_agent 0 0 3 --mock
# start xyz_m [0.0, 0.0, 0.0]
# delta_m [0.0, 0.0, 0.03] steps 2 (max 0.0285 m per step)
# mock: nothing sent to hardware
```

真机（**会让机械臂动**，先在现场确认急停可用）：

```bash
rtk nudge ur5e_agent 0 0 3 --yes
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
