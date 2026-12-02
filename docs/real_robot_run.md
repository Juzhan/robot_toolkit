# 真机运行

本文件讲现场怎么把解释器、SDK 和配置对齐，以及一条命令验证机械臂能不能动。
所有命令都在**仓库根目录的父目录**执行（或先 `pip install -e .`）。

## 1. 解释器与依赖

不需要 activate。`run.py` 按下面的顺序选解释器，三个平台一致：

1. 环境变量 `ROBOT_TOOLKIT_PYTHON`；
2. `run.py` 同目录或上级目录的 `.robot_toolkit_python`（内容为解释器路径，已 gitignore）；
3. 当前运行 `run.py` 的解释器。

用 `python -m robot_toolkit.cli doctor` 核对，它会打印解释器、平台和每个 SDK 是否就绪：

```bash
python -m robot_toolkit.cli doctor
```

| 缺什么 | 影响 | 处理 |
|---|---|---|
| `rtde_control` | UR5e 连接直接报错 | `pip install -r requirements/ur5.txt` |
| `pyrealsense2` | 相机打不开 | `pip install -r requirements/cameras.txt` |
| `pyAgxArm` | Piper 连不上 CAN | `pip install -r requirements/piper.txt` |
| `fastapi` / `uvicorn` | agent 服务起不来 | `pip install -r requirements/server.txt` |

## 2. 只读检查（不动机器人）

相机是否枚举得到：

```bash
python -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().devices])"
```

UR 只读（RTDE，不发送任何运动）：

```python
from rtde_receive import RTDEReceiveInterface
r = RTDEReceiveInterface("192.168.1.50", 125.0)
print("connected:", r.isConnected(), "mode:", r.getRobotMode(), "safety:", r.getSafetyMode())
print("q_deg:", [round(v * 57.29578, 2) for v in r.getActualQ()])
print("tcp:", [round(v, 4) for v in r.getActualTCPPose()])
print("speed_scaling:", r.getSpeedScaling())
r.disconnect()
```

走项目自己的适配器读同一份状态：

```python
import numpy as np
from robot_toolkit.task_runner import load_task_config
from robot_toolkit.runtime.profiles import build_robot

task = load_task_config("ur5e_agent")
robot = build_robot(task.robot, mock=False)
robot.connect_read_only()
state = robot.state()
print(np.round(np.degrees(state.q), 2).tolist())
print(np.round(state.tcp, 4).tolist())
robot.disconnect()
```

## 3. 验证位移：nudge

`nudge` 沿世界坐标轴按厘米移动控制点，一条指令走完并打印回执。

先 `--mock` 只看计划：

```bash
python -m robot_toolkit.cli nudge ur5e_agent 0 0 3 --mock
# start xyz_m [0.0, 0.0, 0.0]
# delta_m [0.0, 0.0, 0.03]
# mock: nothing sent to hardware
```

真机必须显式确认（**会让机械臂动**，先确认工作区无人、急停在手）：

```bash
python -m robot_toolkit.cli nudge ur5e_agent 0 0 3 --yes
# accepted=True outcome=completed reason=completed
# end xyz_m [...]
```

参数顺序是 `nudge <task> [x] [y] [z]`，单位厘米，缺省 `0 0 3`。
不加 `--mock` 也不加 `--yes` 时只打印提示并退出，不会发指令。

## 3.1 只读：定位一个颜色目标

`red-cube` 用已标定的相机（外参 + 内参）把一块彩色物体定位到世界米制坐标，
全程只读连接，不使能、不运动。它用来给任务判据取数值、定阈值。

```bash
python -m robot_toolkit.cli red-cube piper_agent --camera external_camera --repeats 3
```

输出每帧一个 JSON，关键字段：

| 字段 | 含义 |
|---|---|
| `point_world_m` | 掩码像素反投影后的中位点（推荐用这个做区域判定，帧间最稳） |
| `robust_center_world_m` / `robust_size_m` | 5–95 分位包围盒的中心与尺寸（钝化轮廓拖尾） |
| `aabb_center_world_m` / `aabb_size_m` | 真实 min/max 包围盒，会被边缘打到桌面的深度像素撑大 |
| `depth_m` / `depth_mad_m` / `depth_p5_m` / `depth_p95_m` | 深度中位数、绝对偏差、分位区间（判断掩码是否干净） |
| `spread_m` | 点云 95 分位半径，用来当"掩码质量"门限 |
| `ok` / `reason` | `no_color` / `ambiguous` / `clipped` / `no_depth` / `too_large` |

已知行为：
- 打开数据流后的前几帧还没完成自动曝光，命令默认丢弃 `--warmup 5` 帧；
- 同一帧可能被连续读到，命令会等到时间戳变化才采样；
- 木桌反光会留下小碎斑，只有面积达到最大连通域 `ambiguous_ratio`（默认 25%）的
  第二块才算真歧义，碎斑在 `ignored_components` 里报告。

带目标区域判定（区域自定，这里是示意）：

```bash
python -m robot_toolkit.cli red-cube piper_agent --camera external_camera \
  --goal-lower 0.20 -0.05 0.00 --goal-upper 0.40 0.15 0.06 --tolerance-m 0.02
```

`--save-dir` 会另存 `rgb*.png` / `mask*.png` / `depth*.png`，用于肉眼核对阈值。

## 4. agent 服务

`python -m robot_toolkit.agent.uni` 把一个工作站包装成环境服务：

```bash
python -m robot_toolkit.agent.uni ur5e_agent \
  --run-id ur5e-observe-1 --instruction "observe scene" --output-dir /tmp/ur5e-observe
```

- 默认只观察：`--execute` 才允许运动；
- `--instruction` 只写进 episode 元数据，没有解析器会去执行它；
- 服务自身不会产生动作，要等规划器客户端连端口发 `/steps`；
- `--output-dir` 必须是不存在的新目录。
- 加 `--station-url http://<机器人IP>:8770`（或设 `ROBOT_STATION_URL`）时不再自己打开设备，而是作为客户端连到已经在跑的工作站服务（见 4.1），和 StrangeLoop 等客户端共用同一个工作站。

## 4.1 远程工作站（通讯方式对接）

连着机械臂和相机的机器上起一个 Station 服务，任何 agent 框架在别的机器上用
`RemoteStation(url)` 代替 `Station`，调用完全相同（`read` / `capture` / `move_pose` /
`move_joints` / `hold` / `home` / `stop` / `clear_block`）。限位、工作空间、速度、标定都只在服务端的任务配置里。
`home` 回到任务配置 `agent.home_joints_rad` 的关节角（未配置时拒绝）；`describe()` 返回该 home 和
关节安全余量 `limits.joint_margin_rad`（任务配置 `agent.joint_margin_rad`，默认 0.09 rad：路径不能比起点更深地
进入各关节限位旁的这段区间）。
机械臂停在略超硬件限位的折叠休息位时（Piper 关节 2/3 约超 0.01–0.02 rad），运动从最近的限位内姿态起步、先回到限位内；
超出 `agent.start_limit_tolerance_rad`（默认 0.05 rad）则拒绝并提示手动推回。

任务配置 `agent.recording`（`agent/recording.py`）让工作站在打开期间持续录制：每个相机的 RGB（不算双目深度）
和机械臂状态按 `fps` 采样，最近 `window_s` 秒保存在内存里；配置了 `directory` 时同时写到
`<directory>/<UTC 分钟>/<相机>/<毫秒>.jpg` 和 `robot.jsonl`，超过 `keep_s` 的分钟目录会被删除。
`station.look_back(seconds_ago=[...])` 取最接近这些时刻的帧和当时的机械臂记录，
`look_back(sheet_seconds=..., count=...)` 取一段时间内等间隔帧拼成的缩略图；都只读、运动中也能调用。
StrangeLoop 的真机后端把它作为 `invoke(operation="look_back")` 开放给 Agent。

```bash
# 机器人机器：默认只观察、只监听本机；--execute 允许运动，--host 0.0.0.0 才对外开放
python -m robot_toolkit.agent.remote serve piper_agent --execute --host 0.0.0.0 --port 8770
# 首次启动生成令牌 ~/.config/robot_toolkit/station.token（0600），或用 ROBOT_STATION_TOKEN 指定
```

```python
# 远程机器：令牌放在 ROBOT_STATION_TOKEN
from robot_toolkit.agent import RemoteStation
station = RemoteStation('http://<机器人IP>:8770').open(execute=True)
state = station.read(); frames = station.capture()
station.move_pose(target, gripper=1.0)
```

- StrangeLoop：`ROBOT_STATION_TOKEN=... sl run environment=real_station_rpc ...`，默认连
  `http://10.76.7.228:8770`（`ROBOT_STATION_URL` 可改）；StrangeLoop 那边不需要部署 robot_toolkit：
  识别（SAM3，只在本机 127.0.0.1:6767）、任务判定和自动复位都由本机服务执行：任务像 LIBERO 的 BDDL
  一样写成数据文件 `configs/scene_tasks/<name>.json`（物体及其 SAM3 文字描述、目标谓词 `on`/`all`/`any`/`not`、
  容差、给 agent 的说明），客户端按名字调用 `task.scene_task` / `task.goal_verdict` / `task.locate_objects`，
  加新任务只需加一个文件；StrangeLoop 用 `REAL_TASK=<name>` 选任务（默认 `stack_red_on_green`）。
  目标谓词有 `on`（叠在上面）、`in`（放进容器）、`near`（水平距离不超过给定值）、`in_region`（在世界坐标水平框内）、
  `lifted`（离桌面至少给定高度），可用 `all`/`any`/`not` 组合；看不清的物体给出“无法判断”而不是失败。
  任务也可以不写文件、直接以同样格式内联传入（按内容哈希得到 `inline-…` 身份）；`task.catalogue` 列出谓词、已打包任务和
  本工位已知物体（`configs/scene_objects.json`），`task.inventory` 返回相机当前看到哪些物体。
  自动复位只会摆开红绿蓝方块，任务含其他物体时拒绝，需人工布置。
  `task.reset_blocks` 负责自动复位，`REAL_AUTO_RESET=true` 才会在每个 episode 前自动复位；
  复位只做抓放、不推：每轮重新看一次，把最高的拥挤方块（叠着的从上往下）放到可达的空位；抓空时张开
  夹爪回到观察位重看再试，每块最多 2 次，仍失败就换它旁边拥挤的方块；夹爪可能还夹着方块时直接停下交给操作员；复位完成后回到 `agent.home_joints_rad`（未配置时停在观察位）；
- 运动指令串行执行；`stop`、`read`、`capture` 在运动中也会立即应答，`stop` 会中断正在执行的移动；
- 它机器上的 `nudge` / `red-cube` / `examples/stack_blocks.py` 加 `--station-url http://<机器人IP>:8770`
  （或设 `ROBOT_STATION_URL`）就会用这个服务，不再打开本地设备；`nudge` 和抓方块仍需 `--yes`，
  远程服务只读时报错退出；原本只为 `127.0.0.1` 填的 `0.0.0.0` 会自动改成回环地址；
- 规划留在原机：FK、IK、关节/工作空间检查、伺服流都由服务端的 `station.*` 路由执行，
  客户端只传目标和关节路径，所以链路延迟不影响运动平滑度；升级代码后要重启服务才带新路由；
- 线路是 HTTP + 令牌，没有加密：只在实验室内网用，跨网络走 SSH 隧道或 VPN；
- 软件 `stop` 不是急停，现场必须有人握着急停。

示例脚本两种跑法都可以（在工作区根目录 `/home/jz/ws`，不需要设 `PYTHONPATH`）：

```bash
python -m robot_toolkit.examples.stack_blocks --yes --station-url http://127.0.0.1:8770
python robot_toolkit/examples/stack_blocks.py --yes --station-url http://127.0.0.1:8770
```

速度只在任务配置一处设置：`agent.move_options` 的 `speed`（rad/s，关节峰值速度）和
`accel`（rad/s²），station 的所有运动都用它；`robot.limits.max_velocity` 是机器人上限，
`speed` 超过它时 station 启动即报错。

### 独立客户端、伺服与录像导出

`agent/station_client.py` 是单文件客户端，只依赖标准库和 NumPy，不需要安装 robot_toolkit：复制这一个文件
即可在插件、notebook 或其他框架里连工作站（地址取 `ROBOT_STATION_URL`，令牌取 `ROBOT_STATION_TOKEN` 或
`~/.config/robot_toolkit/station.token`）。它复用一条 HTTP/1.1 长连接（服务端已开启 keep-alive 并关闭 Nagle）。
在机器人主机上实测：`read` 中位 0.28 ms，空调用约 0.08 ms；每次新建连接的旧客户端 `read` 为 0.64 ms。

- `move_pose` / `move_joints` / `gripper` / `home`：规划后执行，返回回执；被拒绝时抛 `StationError(kind='Rejected')`，机械臂不动。
- `servo_start(rate_hz=100, max_speed_rad_s, hold_timeout_s=0.2)` → 反复 `servo_target(joints=… 或 T_world_control=…, gripper=…)` → `servo_stop()`：
  工作站后台按固定频率朝最新目标走，每步限速，并逐步经过关节限位、工作空间、指尖地板和障碍物检查；
  目标不必按伺服频率发：工作站在相邻两个目标之间按实际到达间隔线性插补（多一个目标间隔的延迟），
  稀疏目标（例如 10 Hz）也是匀速连续运动，而不是“冲一下、停一下”。
  超过“目标间隔 + `hold_timeout_s`”没有新目标就原地保持，客户端断开也不会继续动。伺服期间其他运动命令会被拒绝。
  `servo_target` 只返回关节、控制点位置、夹爪宽度、跟踪误差和状态。真机实测（关节 1 做 ±0.08 rad 正弦）：
  流 100 Hz（发送间隔 p99 10.5 ms），`servo_target` 中位 1.2 ms，关节跟踪误差 ≤ 7.4 mrad；位姿目标每次多一次 IK（中位 1.2 ms）。
- `video(seconds, camera, path)`：从持续录像导出最近一段为 MP4（每帧标注是几秒前），用于回看运动过程。

### Agent 技能：`skills/robot-station`

`skills/robot-station/SKILL.md` 是给编程 Agent（Antigravity/Gemini 机器人插件、Claude、Codex 等）的技能文档，
配套 `scripts/station_cli.py`：describe、state、capture（RGB、深度、标定）、point（像素转世界坐标）、move、
joints、gripper、home、stop、look-back、catalogue、inventory、verdict。客户端只需要 numpy 和可导入的
robot_toolkit，设 `ROBOT_STATION_URL` 和令牌即可；运动命令必须加 `--yes`，规划和安全检查都在工作站里。
放进 Agent 的技能目录即可使用，例如 `ln -s <robot_toolkit>/skills/robot-station <插件>/skills/robot-station`。

## 5. UR5e 上机前核对

`configs/tasks/ur5e_agent.json`：

- `robot.options.ip`（当前 `192.168.1.50`）与 `gripper.options.urcap_port`（63352）对应现场设备；
- 两个相机 `serial`：腕部 `846112070112`、外部 `342522071753`；
- `agent.T_world_base` 仍是单位矩阵，需要按场景标定后填入。

标定在 `configs/calibration/ur5e_collect_cameras.json`（腕部 eye-in-hand、外部 eye-to-hand）。

## 6. Windows 现场笔记

依赖一次装齐（仓库根目录）：

```powershell
pip install -e ".[ur,cameras,server,vision,control]"
python -m robot_toolkit.cli doctor
```

### 网络（必须先做对）

- 有线走 USB 网卡，静态地址 `192.168.1.100`，掩码 `255.255.255.0`，**网关留空**；
- 机器人是 `192.168.1.50`，本机网卡**不能也设成 `.50`**：Windows 会标成
  `AddressState=Duplicate`，`ping` 全部超时；
- Clash Verge / `verge-mihomo` 的 TUN 会劫持 `192.168.1.50`（`Find-NetRoute`
  显示 NextHop `198.18.0.1`），RTDE 报 `RuntimeError: read: End of file`。
  把 `192.168.1.0/24` 设为直连，或临时关闭 TUN。

自检：

```powershell
Get-NetIPAddress -InterfaceAlias '以太网 3' -AddressFamily IPv4
Find-NetRoute -RemoteIPAddress 192.168.1.50   # InterfaceAlias 必须是物理网卡
ping 192.168.1.50
```

### 踩过的坑

- **`speed_scaling = 0`**：示教器速度滑块在 0% 时控制器照样接受 `moveJ`/`servoJ`，
  只是机器人不动，很容易误判成执行成功。`robot/ur_rtde.py` 会在发送运动指令前读一次
  速度标度，为 0 时抛 `RobotUnavailable`；读不到不影响发送。
- **相机没插**：`Station.open()` 会等满 8 秒后抛 `cameras did not deliver frames`，
  只验证机械臂时不要走 agent 服务。
