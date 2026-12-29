# 真机运行

本文件讲现场怎么把解释器、SDK 和配置对齐，以及一条命令验证机械臂能不能动。
先按 README 的「安装」装好（`pip install -e ".[ur5]"` 或 `".[piper]"`），之后在任意目录用 `rtk`。

## 1. 解释器与依赖

`rtk` 装在哪个虚拟环境里，就用哪个环境的解释器；激活该环境，或直接写全路径
（Windows `.venv\Scripts\rtk.exe`，Linux `.venv/bin/rtk`）。

用 `rtk doctor` 核对，它会打印解释器、平台和每个 SDK 是否就绪：

```bash
rtk doctor
```

| 缺什么 | 影响 | 处理 |
|---|---|---|
| `rtde_control` | UR5e 连接直接报错 | `pip install -e ".[ur]"` |
| `pyrealsense2` | 相机打不开 | `pip install -e ".[cameras]"` |
| `pyAgxArm` | Piper 连不上 CAN | `pip install -e ".[piper-sdk]"` |
| `fastapi` / `uvicorn` | agent 服务起不来 | `pip install -e ".[server]"` |
| `pydrake` | 配置选了 `drake` 碰撞/IK 后端的工作站启动时报缺 Drake | `pip install -e ".[collision]"` |

整机一次装齐：UR 用 `pip install -e ".[ur5]"`，Piper 用 `pip install -e ".[piper]"`
（机械臂驱动 + RealSense + 视觉 + 连续运动；Piper 另含 Drake）。
SAM3 分割和双目深度是单独运行的服务，不在这些清单里。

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
from robot_toolkit.tasks import load_task_config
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
rtk nudge ur5e_agent 0 0 3 --mock
# start xyz_m [0.0, 0.0, 0.0]
# delta_m [0.0, 0.0, 0.03]
# mock: nothing sent to hardware
```

真机必须显式确认（**会让机械臂动**，先确认工作区无人、急停在手）：

```bash
rtk nudge ur5e_agent 0 0 3 --yes
# accepted=True outcome=completed reason=completed
# end xyz_m [...]
```

参数顺序是 `nudge <task> [x] [y] [z]`，单位厘米，缺省 `0 0 3`。
不加 `--mock` 也不加 `--yes` 时只打印提示并退出，不会发指令。

## 3.1 只读：定位一个颜色目标

`red-cube` 用已标定的相机（外参 + 内参）把一块彩色物体定位到世界米制坐标，
全程只读连接，不使能、不运动。它用来给任务判据取数值、定阈值。

```bash
rtk red-cube piper_agent --camera external_camera --repeats 3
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
rtk red-cube piper_agent --camera external_camera \
  --goal-lower 0.20 -0.05 0.00 --goal-upper 0.40 0.15 0.06 --tolerance-m 0.02
```

`--save-dir` 会另存 `rgb*.png` / `mask*.png` / `depth*.png`，用于肉眼核对阈值。

### 红块上的小螺母（UR5e，实验性）

`python -m robot_toolkit.examples.nut_pick --token-file station.token` 默认只读，使用本机
Station 或 `ROBOT_STATION_URL`。要求红色平顶上只有一个浅色圆斑状目标，操作者须确认是螺母。
连续采集 7 对图像，以红色邻域估计支撑面，不用金属表面的深度。未指定尺寸时 XY 是投影到
各自支撑面的粗估。双相机 XY 或 Z 相差超过 2 mm、单机最大偏差超过 1.5 mm 或邻域高度
P90−P10 超过 4 mm 时拒绝。重复性不等于绝对精度；先用已知基准检查外参、TCP 和深度对齐。

追加 `--mm BLOCK_TOP_Z NUT_HEIGHT ACROSS_FLATS`（毫米，依次为实测红块顶面世界 Z、
螺母高度和对边宽）按螺母顶面投影并预检直线路径，仍不运动。仅在确认夹爪闭合全程
指尖伸出不超过 30 mm、夹持力适合工件、路径和周围净空充足、无人进入工作区且急停可用时，
由现场人员追加 `--execute`。起始夹爪张开，TCP 在红块上方 180–400 mm、水平偏移不超过
120 mm。程序在悬停处预收爪并复核目标，垂直下探、夹紧，宽度符合时试提 10 mm 后保持。
宽度不能证明已抓牢，需目视确认；异常时不自动退回或松爪，须现场接管。

#### 仅外部相机：示教点附近的重复性（不运动）

两颗螺母叠放时不能把总高度当成单颗厚度。腕相机在示教点可能裁掉目标，可用固定外部
相机完整轮廓的质心做相对测量。Station 的 `capture` 和 `capture_fresh` 只检查所请求的相机；
未指定名称时仍要求所有相机正常。示教 JSON 需包含 Station 的 `robot_id`、`control_site`、
`q_rad`、`T_world_control` 和 `gripper_width_m`。保持示教位姿、开度、相机和工件不动：

```powershell
python -m robot_toolkit.examples.nut_repeatability outputs\taught.json --token-file station.token --top-mm 66 --record outputs\ref.json
python -m robot_toolkit.examples.nut_repeatability outputs\taught.json --token-file station.token --top-mm 66 --compare outputs\ref.json
```

`--top-mm` 为估计的叠放顶面世界 Z，仅用于把像素差换算成水平位移，不读取金属深度。
首次用 7 帧建立基准，另取 10 组各 7 帧的中位数比较。建立基准后，比较和试提仅在
外轮廓包含示教像素的红色区域内寻找螺母。同一区域有多个候选仍拒绝。偏差超过 2 mm 不做路径预检。
输出区分静态图像重复性、模型正解与示教 TCP 的差值、逆解回代误差和预测相对位移误差。
这些都不是实物抓取误差。此工具不发送动作，也不替代双相机抓取程序的准入检查。

#### 红块平移后的双相机复核（只读）

在原试提终点附近、腕相机能看到完整螺母时，保持原叠放高度和朝向，使用原基准：

```powershell
python -m robot_toolkit.examples.nut_repeatability outputs\nut_taught_20261224_171235.json --top-mm 66 --relocate outputs\nut_ref_171235.json --token-file station.token
```

21 对图像分别估计外部相机相对平移和腕相机绝对位置，不再要求旧像素落在红块上。
平移超过 100 mm、最大帧间偏离中位数超过 1 mm，或平移后夹爪轴与腕相机估计相差超过 2 mm 时拒绝。
通过后仅检查抬高、平移、下探、试提的几何可达性，不检查实物净空，不发送运动或夹爪命令。
这些筛选阈值不是抓取精度保证；不得将结果用于原位示教放宽模式。

也可在上述命令后追加 `--recording outputs\recording\20261224T1006 --bore-uv 221 234`。
这是本次成功闭爪前的录像目录及 320×240 图中的孔心种子，不是新位置坐标。
程序选取 19 张示教关节与张爪开度匹配的同步帧，从孔心估计腕相机相对位移，
与外部相机相对位移比较，取代绝对夹爪轴比较。仅适用于腕相机安装、内参、
录像缩放方式和目标高度不变的情况。两路位移一致不能证明绝对落点或叠放高度正确。

**腕相机 XY 闭环离线回放**（仅读取当前闭爪画面，不控制机器人）：

```powershell
python -m robot_toolkit.examples.nut_visual_replay outputs\nut_taught_20261224_171235.json --reference-px 442.92534 467.48649 --token-file station.token
```

这里的全分辨率孔心是上面 19 帧录像的实测中位数，录像滚动清理后仍可用于本次示教。
每步对同一张图作平面透视变换并重新检测孔心，比较当前视角有无固定夹指遮挡框、虚拟升高
40/80 mm 时能否进入 2 px 范围。遮挡框仅适用于本工装闭爪视角。每组假设的平面与投影模型相同，
不模拟深度误差、反馈延迟、夹指运动或真实接触，结果不是实机收敛或抓取精度。

第二组张爪对准位姿可用以下命令检查画面边缘裁切。要求实测关节仍在该位姿附近、开度约 84 mm。
回放在原视角与虚拟升高 40 mm 两种条件下，分别注入世界 X、Y 方向 ±10 mm 初始偏移：

```powershell
python -m robot_toolkit.examples.nut_visual_replay outputs\nut_aligned_20261224_202000.json --reference-px 441.90268 448.88562 --token-file station.token --open-view
```

**独立尺度复核**（默认离线；追加 `--live --token-file station.token` 只读重测 63 对图像）：

```powershell
python -m robot_toolkit.examples.nut_scale_check outputs\nut_contrast_scale.npz outputs\nut_contrast_trial.npz outputs\nut_contrast_reference.json
```

本次实验数据保存在本机。标定 NPZ 的 `samples` 每行是同一静止螺母在一个停稳姿态的
`[u, v, TCP_X, TCP_Y, TCP_Z]` 中位数（全分辨率像素、米），另含 `K`、`dist`、
参考腕相机位姿 `T` 和参考控制点位姿 `tcp`。要求相机安装不变、工具姿态不变、两轴都有平移。
每次留出一整个姿态检验，其余姿态用去畸变后的射线求静止点的投影平面。
盲测 NPZ 含双路 `ts`、`uv`（外部在前）、当前腕相机位姿 `wrist` 及外部基准 `external_uv`；
参考 JSON 含 `aligned` 和 `live_bore_uv`。所有孔心均使用局部亮度分位数提取，
不要混用旧固定曝光阈值的基准。外部仍按原 66 mm 假设独立比较。分歧超过 2 mm 时退出码为 2。
**拟合值只用于估算 XY 尺度，不是工件物理高度或下探目标**。留出误差不涵盖重新叠放、跨高度、
视野外推和不同相机的系统误差。该报告不会修改抓取门限或执行运动。

**单腕相机孔心跟踪（只读）**：无需外部相机或二维码。使用同一组标定和成功样本，
以参考孔心为目标，按当前观察高度和相机畸变更新目标像素，不追踪旧的世界 XY。

```powershell
python -m robot_toolkit.examples.nut_track outputs\nut_contrast_scale.npz outputs\nut_contrast_reference.json --token-file station.token --seconds 5 --output outputs\nut_tracking_view.png
```

绿圈为检测孔心，黄色十字为目标，误差为检测值减目标值。连续 3 帧在 2 px 内才显示
`aligned`，偏离达到 4 px 后恢复 `tracking`。遮挡或候选不唯一时报告 `lost` 并重新搜索；
帧间隔超过 0.2 秒重置连续计数。张爪时最后一帧另做虚拟平面回放。单个孔心只能反映
图像平移，不能验证旋转、夹持高度或净空；跟踪状态不替代双相机抓取复核。

**腕相机分步视觉伺服抓取**（默认只观测并检查第一步路径；`--execute` 才驱动实机）：

```powershell
python -m robot_toolkit.examples.nut_servo_pick outputs\nut_contrast_scale.npz outputs\nut_contrast_reference.json --token-file station.token --execute
```

起点须为示教抓取高度上方 15–45 mm、示教姿态、张爪。高位按孔心像素误差分步平移
（单步 ≤25 mm、总计 ≤150 mm，误差 >6 px 时增益 0.8），≤2 px 后竖直下降到示教高度，
再以同一像素目标微调（单步 ≤2 mm、总计 ≤4 mm），然后闭爪；开度在 14.5–19.5 mm
之外则重新张开并停止，否则竖直上提 10 mm 并保持。所有平移都是模型关节空间内的定姿直线，
并提交 Station 路径检查。示教器上手动点动会停止 UR 外部控制程序，需重启 Station 后再运行。
2026-12-24 首次实测：红块平移约 52 mm，高位 4 次修正收敛到 0.23 px，低位 0.21 px，
闭爪 15.33 mm，上提 10.06 mm，横向偏移 0.011 mm。

若腕相机看不到完整螺母（例如被夹指挡住或在画面边缘），高位第一步改用外部相机粗定位
（参考 JSON 的 `external_uv`，66 mm 平面），最多两次，之后交给腕相机。
`--release` 将夹着的螺母下降 9 mm、张爪（约 1 mm 落差）、再抬回观察高度。
第 2 轮实测：外部粗定位后腕相机 4 步收敛到 0.61 px，闭爪 15.33 mm，上提 10.03 mm；
但贴合原高度张爪时螺母从叠放上滑落，故放回改为高 1 mm 张爪。
同一红块上出现两个螺母时检测会拒绝，需人工重新叠放。
若外部相机也看不到（夹爪挡住红块），机械臂在当前高度沿直线退回到原示教点正上方的观察位置，
再重新搜索。螺母靠近红块边缘或受光面饱和度降到 S≈80 时，先用 S≥115 的严格掩膜，
找不到才改用 S≥70 的红色掩膜，并在红块腐蚀后的凸包内找非红色紧凑斑块；仍要求唯一。
第 3、4 轮：红块平移 88 mm、需要退回观察位等情况均收敛，闭爪 15.33 mm，上提约 10 mm。

#### 示教点单次试提（仅适用于已验证闭爪反馈为 16.33 mm 的本次工装）

```powershell
python -m robot_toolkit.examples.nut_taught_lift outputs\taught.json outputs\ref.json --token-file station.token
```

默认仅预检。单次采集 21 帧（重复时间戳不计入），中位偏移和首尾各 7 帧的中位位置差
均不得超过 0.5 mm，任一帧偏移不得超过 1 mm。采集超时、时间戳倒退或持续重复均拒绝。
若示教位姿已由操作者在现场验证、目标相对基准的偏移仍在有效夹持范围，可追加
`--trust-taught`：此时 0.5–4 mm 的稳定偏移仅记录为诊断信息，仍拒绝不稳定、超过 4 mm
或同一红块多个候选的情况。仅在本机独占控制、现场确认工件对齐、夹持力合适、
工作区无人且急停在手后，由现场人员追加 `--execute` 并在终端输入 `LIFT`。
不做视觉纠偏或下探。夹爪目标开度 14 mm，连续 3 次反馈为 16 ± 1.5 mm 才会尝试
竖直上提 10 mm；之后再检查 5 次。
上提以实测关节为起点，在同一正运动学模型中用雅可比规划 5 段各 2 mm 的相对位移，
避免把控制器实测 TCP 和模型绝对坐标的差异带入目标。各路点预测位置误差须在 0.2 mm 内，
由 Station 检查关节路径并计时执行。最终仍以控制器实测位姿验收，位置容差 0.8 mm。
反馈超限即停止后续指令，不自动松爪、退回或重试。须目视确认上层随动且下层留在原位。
若出现 `stream_error`，运动结果未知。保留客户端完整报错和 Station 服务端异常堆栈，
由现场人员检查控制器、工件及实际停止状态。不要自动清锁或重试，路径可达不代表允许执行。
试提程序需要 `ur` 可选依赖和到 `ur5e_agent` 所配置控制器的只读 RTDE 连接。
已闭爪时可在上述命令后追加 `--check-held`，只检查锁定、示教位姿、开度和控制器状态，
不清锁、不发送夹爪或运动命令。正常试提会在闭爪前及上提前检查程序运行位和速度标度。

若在上次上提终点手动张开夹爪，确认两颗螺母已恢复叠放、张爪回程无障碍后可追加
`--return-to-teach`。默认仅预检回位和上提路径。与 `--execute` 合用时先张爪状态回到示教关节，
到位后重新检查视觉对齐；超差即停在示教点，不闭爪。若 Station 缓存仍为闭爪指令，
程序会先同步张爪指令并验证开度，再执行原试提流程。回位不适用于任意初始姿态。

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

碰撞检查（`robot.limits.obstacles`）有两种实现，用 `backend` 选择，接口相同，规划、路径检查、
`SafeRobot` 和 servo 的每一拍都经过它：

- `"backend": "drake"`（`core/drake_collision.py`，需要 `pip install drake` 或 `.[collision]`）：
  直接用 URDF 里每个连杆的碰撞网格（取凸包）计算距离，换机器人只需要它的 URDF。
  STL 网格会在第一次使用时转成 OBJ，缓存在 `~/.cache/robot_toolkit/drake/`。
  不在受检关节里的关节（夹爪手指）固定在 `fixed_joints` 给出的位置。Piper 配置用的是这一种。
- `"backend": "spheres"`（默认，`core/collision.py`）：用每个连杆上拟合的球体近似，
  额外支持深度障碍物和挂在连杆上的工具盒；需要为每台机器人维护球体文件。

`margin_m` 是连杆到障碍物（桌面等）的最小距离，障碍物的 `ignore_links` 列出允许靠近它的连杆。
加上 `"self_collision": {"margin_m": m}` 后，还检查同一机械臂上连杆之间的距离，
比如夹爪折回压到底座附近的 link1、link2。和 MoveIt 的 SRDF 一样，以下连杆对不检查：
用关节直接相连的连杆，包括固定关节焊在一起的连杆，例如焊在 link6 上的夹爪底座和 link5；
在关节范围中点或几乎所有采样姿态下都贴在一起的连杆对；以及 `ignore_pairs` 里手动列出的连杆对。
规划器和刹车额外要求的安全距离只作用于障碍物，自碰撞只按它自己的余量判断，
因为有些连杆在结构上一直只隔几毫米（Piper 的 link2 经过底座时约 5 mm）。
Piper 的 3 mm 余量是用历次真机运行记录的姿态核对过的：正常姿态里最近的一对连杆间距约 5.4 mm，
夹爪压到 link2 时为 −10 mm。机械臂当前已经处在碰撞姿态时，所有运动都会被拒绝，需要手动把机械臂移出该姿态。

碰撞模型里可以给连杆附加盒子（`attached`），例如腕部相机：
`{"link": "link6", "camera": "wrist_camera", "camera_calibration": "<手眼标定文件>"}`
会按标定里相机相对连杆的位姿放一个 D435 大小的盒子，重新标定后盒子跟着移动。
附加的盒子和它所在连杆一样参与障碍物检查和自碰撞检查；不检查的连杆对按「几何组」划分
（每个连杆自身的网格、每个附加物各算一组），所以相机总是贴着 link4 不会让 link4 和 link6 之间不再检查。
桌上的方块不是障碍物，碰撞模型不知道它们在哪里。

运动回执里的 `position_offset_m` 是停下时控制点减去目标点（世界坐标），比如 `[0, 0, 0.007]`
表示停在目标上方 7 mm。在容差（`position_tolerance_m`，Piper 为 1 cm）之内仍算到达，
所以夹爪被方块托住时也会报告到达，要看这个偏移才能发现。中途停止时也会报告。

接触检测（`control/contact.py`）：机械臂上报关节力矩（`RobotState.effort`，Piper 来自电机电流）时，
用准静态模型 `k·重力 + c·tanh(qd/0.02) + v·qd + b` 预测无接触时的力矩，实测减预测得到残差。
判断看的是**残差相对这次运动开始时的变化**，而不是残差本身：静止时静摩擦和随姿态变化的模型误差
会留下最多约 1 N·m 的偏置，若按绝对值判断，机械臂停在偏置大的姿态后就再也动不了，连离开接触都不行。
开始时已经顶着东西的话，往外退残差变小，不报警；继续往里推则会报警。
重力项由 Drake 按 URDF 计算，参数和每个关节的阈值从空载运动中拟合：

```bash
rtk calib-contact collect --url http://HOST:8770 --out data/contact_samples.npz --yes
rtk calib-contact fit data/contact_samples.npz \
    --out robot_toolkit/configs/calibration/piper_x_contact.json --fixed gripper_joint1=0.038 gripper_joint2=-0.038
```

`collect` 会让机械臂在 home 附近的一组姿态之间运动，期间不能碰到任何东西（`calibrate/contact.py`；
用 `--task` 代替 `--url` 时在本进程打开任务配置）。碰撞模型不知道桌上的物体，
所以控制点会低于 `--min-height`（默认 0.2 m）的姿态会被跳过。
在任务配置里设置 `agent.contact_calibration` 指向拟合结果后，每次运动期间都会监测；
残差变化连续 3 个采样（约 30 ms）超过阈值时停止运动，回执原因为 `contact_detected`，
`diagnostics.contact` 给出关节和残差。没有停下的运动同样会报告 `diagnostics.contact`：
这次运动中最接近停止阈值的关节、它的力矩增加量和 `ratio`（增加量除以阈值，0 表示完全没阻力，1 是停止线），
`stopped` 为 false。比例在上升，说明已经顶到了东西，可以在被停下之前就收手。
一次运动因接触被停下后，工作站会记住这次运动的方向和停下的位置。在控制点沿反方向退开 1 cm 之前，
目标点继续朝这个方向推进（超过 2 mm）的运动会直接被拒绝，什么都不会动，拒绝原因以 `contact_in_path` 开头；
往回退或横向移动不受影响。另外，工作站还会记住当时受力关节的力矩水平：接触解除之前，后续运动只要让这些关节的力矩
超过记住的水平（或这次运动起点，取较高者）四分之一个阈值以上，就会停下。
这两条都在工作站内实现，不依赖客户端。客户端反复发同一个目标（例如 StrangeLoop 的 `move_to` 会一步步重试到达），
不会因此一次比一次压得更深：run_hard3 里，夹爪约 5 秒内被连续重试 8 次，j2 残差从 5.7 N·m 涨到 10.3 N·m；
现在第一次停下之后，后面的重试都会被拒绝，真机后端把拒绝当作错误返回，重试循环也就结束了。没有设置时不监测。

伺服（网页点动、`servo_target`）同样监测，条件是普通位置流（`mode='position'`、`response='planned'`）：
每次停稳后把当时的受力当作新的零点；停稳时已经多出半个阈值的受力不会被清零，零点累计最多移动一个阈值，
所以一点一点地往里压也会停。碰到东西后会话结束，原因为 `contact_detected`；重新使能后，
同方向的目标会以 `contact_in_path` 被拒绝，反方向退开 1 cm 后解除，不需要重启或「恢复控制」。
速度伺服和 `direct` 响应默认不监测，因为快速加减速本身就可能超过阈值；`servo_start(contact_stop=True/False)` 可以
强制打开或关闭（乒乓球策略在部署配置里关闭：`servo.contact_stop: false`）。
`station.status` 的 `contact` 给出是否在监测、离停止线多近（`ratio`）和被拒绝的方向。

UR5 用另一种信号，不需要 URDF 和 Drake：控制器会给出它按自身动力学模型算出的目标电流，
实测电流减去它，再乘以 `robot.options.joint_torque_per_amp`，就是外力在各关节产生的力矩
（`state.extra['external_effort_nm']`）。标定命令相同，`fit` 会自动识别信号，不用给 `--urdf`。
**当前的 `configs/calibration/ur5_contact.json` 是手工设的临时阈值**，依据只有慢速点动（不超过 0.12 rad/s）时的
空载残差；快速运动可能误停，也还没有做过实际碰压验证。正式使用前先跑一次 `calib-contact collect`（会移动机械臂）。
误停太多时调大 `agent.contact_options.scale`，再用 `rtk station-reload --url ...` 生效，不用重启。

这是接触检测，不是精确的力测量；最小能检测到的推力由摩擦和模型误差决定，标定结果里按关节给出。
灵敏度不需要重新标定就能调整：任务配置 `agent.contact_options` 的 `scale` 把标定出的阈值整体放大，
`min_threshold_nm`（一个数，或按关节给一组）是阈值的下限，`consecutive` 是需要连续超过的采样数
（`rate_hz` 默认 100）。Piper 配置用的是 `{"scale": 1.0, "min_threshold_nm": [2.5, 4.5, 3.5, 1.0, 0.6, 0.6],
"consecutive": 5}`：手腕两个关节的残差很小，按标定只有 0.3 N·m，相当于夹爪处约 3 N 就会停下，推一下碗这类动作
都会被打断，所以下限放到 0.6 N·m（约 6 N）。重新拟合时也可以用 `calib-contact fit --margin --floor` 改变规则。

快速运动（例如乒乓平衡时约 1–2 Hz 的小幅摆动）下准静态重力模型不够：关节惯性/科里奥利力矩本身
就可能超过阈值。可在 `agent.contact_options` 里显式换成完整逆动力学（默认仍为准静态，不改现有行为）：

```json
"contact_options": {
  "scale": 1.0, "min_threshold_nm": [2.5, 4.5, 3.5, 1.0, 0.6, 0.6], "consecutive": 5,
  "dynamics": "rnea",
  "payload": [{"link": "link6", "mass_kg": 0.09, "com_m": [0.0, -0.004, 0.22]}],
  "accel_filter": {"window_s": 0.05, "cutoff_hz": 0.0}
}
```

此时模型是 `k·(M(q)q̈ + C(q,q̇)q̇ + g(q)) + c·tanh(q̇/0.02) + v·q̇ + b`，刚体项由 Drake 的
Newton-Euler 逆动力学（`CalcInverseDynamics` 减重力广义力）按 URDF 计算。`q̈` 由监测线程根据状态时间戳
和关节角做**因果二次拟合**（默认 `window_s=0.05` s，在 100 Hz 采样下对 1.5 Hz 信号约 25 ms 滞后、幅值
衰减 <2%；可选一阶低通 `cutoff_hz`，0 为关闭），估计时刻与同一采样读到的 `q`/`qd`/`effort` 对齐。
`payload` 是 URDF 中缺少的附加质量（Piper X 的 URDF 已含夹爪本体 0.45 kg 和两根手指，拍子按仿真的
0.09 kg、link6 坐标系 `[0, -0.004, 0.22]` 配；腕部相机可另列一条），每条给 `link`、`mass_kg`，
可选 `com_m`（link 坐标系）和 `inertia_kg_m2`（`[ixx, iyy, izz]` 或 3x3，默认点质量）。
`station.status.contact.dynamics` 显示当前模式。

**现有的 `configs/calibration/piper_x_contact.json` 不能直接当 rnea 标定用**：它只按重力拟合，
joint1/joint6 的 `k` 被置 0（会让这两轴惯性项消失），其它关节的 `k` 是把重力力矩缩放到实测得到的
（约 1.2–1.9），快速运动的摩擦和电机电流响应也没在空载快速数据上验证。启用前需要新的快速空载数据并重新拟合
（以下步骤涉及机械臂运动，未在本改动中执行，须由操作者监督）：

1. 清空工作区；在任务配置里临时提高 `agent.move_options.speed/accel`（或使用受监督的低幅正弦伺服）
   以产生约 2–5 rad/s² 的加速度，确认全程不会碰到任何物体。
2. 采集空载样本（`--rate 100` 或更高）：
   `rtk calib-contact collect --url http://HOST:8770 --out data/contact_rnea_samples.npz --rate 100 --yes`
3. 拟合（`fit` 会用时间戳做居中二次拟合求 `qdd`，阈值仍按从静止出发的残差变化 99.9 分位统计）：
   `rtk calib-contact fit data/contact_rnea_samples.npz --out configs/calibration/piper_x_contact_rnea.json --dynamics rnea --payload '{"link":"link6","mass_kg":0.09,"com_m":[0,-0.004,0.22]}' --fixed gripper_joint1=0.038 gripper_joint2=-0.038`
4. 将 `agent.contact_calibration` 指向新文件、`contact_options` 加入 `"dynamics": "rnea"`（`payload` 可省略，
   若已写进标定文件），用 `rtk station-reload --url ...` 热加载。先在同一空载姿态用 `station.status.contact.ratio`
   和写入 runner 记录的 `effort` 对比重力/rnea 残差，再由慢到快做小幅空载摆动确认不误停，最后轻推确认仍会停。

用 Drake 碰撞检查时，工作站的单目标运动由 `control/drake_planner.py` 规划：
Drake 的 `KinematicTrajectoryOptimization` 先从起点到终点的直线出发优化一条 B 样条路径，
约束条件与碰撞检查一致：连杆和障碍物保持 `margin_m` 加 1 cm 规划缓冲，连杆之间保持自碰撞余量。
直线出发解不出来时，先用 RRT-Connect 找一条可行路径，再从它出发重新优化。
优化结果仍由工作站原来的时间参数化在速度、加速度、加加速度限制下排出时间，并逐段经过碰撞检查；
任何一步失败都退回 RRT 的路径，所以优化只会改进规划，不会绕过最后的检查。
在一个必须绕开方块的场景里，RRT 的运动时长为 12.9 s，优化后为 7.7 s，规划耗时约 0.5 s。
`move_pose` 沿直线运动时每一步的 IK 用 `DrakeIK`（任务配置 `robot.options.ik_backend`）。

任务配置 `agent.recording`（`agent/recording.py`）让工作站在打开期间持续录制：每个相机的 RGB（不算双目深度）
和机械臂状态按 `fps` 采样，最近 `window_s` 秒保存在内存里；配置了 `directory` 时同时写到
`<directory>/<UTC 分钟>/<相机>/<毫秒>.jpg` 和 `robot.jsonl`，超过 `keep_s` 的分钟目录会被删除。
`station.look_back(seconds_ago=[...])` 取最接近这些时刻的帧和当时的机械臂记录，
`look_back(sheet_seconds=..., count=...)` 取一段时间内等间隔帧拼成的缩略图；都只读、运动中也能调用。
StrangeLoop 的真机后端把它作为 `invoke(operation="look_back")` 开放给 Agent。

```bash
# 机器人机器：默认只观察、只监听本机；--execute 允许运动，--host 0.0.0.0 才对外开放
rtk serve piper_agent --execute --host 0.0.0.0 --port 8770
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

相机数量和名字都按任务配置走。需要特定用途的地方（场景判定/物体定位/复位用场景相机，复位看方块顶面和
`stereo_pair` 默认用腕部相机）通过 `station.camera_for('scene'|'wrist')` 取：先看 `agent.camera_roles`
（如 `{"scene": "external_camera", "wrist": "wrist_camera"}`），未指定时按标定推断——有到 TCP 的手眼标定的是腕部相机，
有到基座标定的是场景相机，未标定的相机不参与；没有或有多个候选时明确报错，要求在 `camera_roles` 里指定。
`describe()['camera_roles']` 给出解析结果，StrangeLoop 真机后端的 `goal_camera` 留空时就跟随它。

**机器人模型（URDF）**：`station.robot_model` 返回这个工作站实际安装的样子，合并成一份 URDF：机械臂、夹爪、
TCP、控制点和已标定的相机。别人不需要自己找模型：

```python
from station_client import StationClient, model_joints      # 单个文件，只依赖 numpy
station = StationClient('http://<机器人IP>:8770')
urdf = station.save_model('robot_model')                    # robot.urdf + meshes/ + model.json
model, state = station.robot_model(), station.read()
joints = model_joints(model, state['q'], state['gripper_width'])   # {URDF 关节名: 位置}，含夹爪各关节
```

根连杆 `world` 就是工作站的世界坐标系，因此对 `control` 连杆做正运动学就得到 `read()` 的 `T_world_control`（UR5 实测相差 1 mm、0.17°，见下）；
各坐标系的连杆名见 `frames`。UR5 工位的夹爪是 Robotiq 2F-85（`assets/robotiq_2f85`，BSD-3-Clause），
指尖位置和触碰桌面的实测相差约 1 mm；夹爪绕法兰的安装角按手指沿工具 x 轴开合设定。
机械臂部分是 UR5 的名义尺寸，不含这台机器的出厂校准，要毫米以下精度时以 `read()` 的位姿为准。换夹爪或新机械臂时，在后端实现 `description()` 即可。
模型不包含夹持的物体和相机外壳，做避障时要自己加上。

速度只在任务配置一处设置：`agent.move_options` 的 `speed`（rad/s，关节峰值速度）和
`accel`（rad/s²），station 的所有运动都用它；`robot.limits.max_velocity` 是机器人上限，
`speed` 超过它时 station 启动即报错。

### 浏览器控制台（方向键 / 键盘）

工作站启动后在浏览器打开 `http://<机器人IP>:8770/ui`（启动时也会打印 `console:` 地址）。
页面由工作站直接提供，同一套 HTTP 服务和令牌，不需要额外的 UI 服务或构建工具：

- 顶部显示全部相机的实时画面（当前配置为外部相机 + 腕部相机），约 10 fps；逐帧从
  `GET /ui/frame?camera=<名>&width=<像素>` 取图，端点要求 Bearer 令牌，图像优先用 OpenCV
  编成 JPEG、其次 Pillow，两者都没装时退回内置 PNG 编码，方便 mock 工作站离线使用；
- 下方是控制区，采用按住式上下左右方向键面板而不是虚拟摇杆/手柄 UI。World 方向以机器人
  底座坐标为准（未配置 `agent.T_world_base` 时即 Piper 底座：+X 向前、+Y 向左、+Z 向上），
  按“站在底座后方朝前看”标注：平移 ▲/▼ 前进/后退（±X）、◀/▶ 左移/右移（+Y/−Y）；
  旋转方向键绕控制点转动夹爪尖端：▲/▼ 抬头/低头（绕 −Y/+Y）、◀/▶ 左转/右转（绕 +Z/−Z）；
  平移方向键右侧两角为 Z 升降、旋转方向键上方两角为 Roll，下方是 World/Tool 坐标系切换（Tool 按控制点自身坐标轴）、速度滑杆
  （同时调整线/角速度与加速度上限，默认约 0.09 m/s）；关节点动模式提供每关节的
  按住式 `−/+` 按钮与选中关节；
- 有深度的相机默认彩色 + 深度并排显示（宽屏时相机区在左、控制区在右，四幅画面限制在一屏内）；
  每路画面右上角可切换 `RGB` / `深度` / `并排` / `叠加`，
  深度为伪彩（近红远蓝，带量程图例）。深度优先用相机自身的对齐深度；相机没开深度流但列在
  `agent.stereo_depth` 里时，用工作站的双目网络深度（实测约 0.2 s 一帧，彩色画面不受影响，
  多个页面共用同一次匹配）。端点：`GET /ui/frame?kind=depth`，`GET /ui/camera_model` 返回
  画面对应的 K 和 `T_world_optical`（彩色画面已按标定去畸变，与 `capture` 一致）；
- 主界面只保留相机、末端位置/姿态/夹爪/伺服状态条和运动控制；顶部「高级工具」展开后有
  感知工具（识别物体：调用 `task.inventory`/SAM3，在画面上标出物体顶面中心；深度并排；清除标注）、
  末端位姿（详细数值、画面标出末端、复制为 JSON）、步进移动（1/3/5 cm，`station.nudge`
  规划直线，伺服使能时先解除伺服）和详细数据（关节角、控制点说明）；展开状态保存在本机浏览器；
- 速度为 rlinf 样式的细轨道滑杆，可拖动、方向键微调，并有精细/常用/快速三个预设；
- 键盘与方向键面板等价：按住 **Space** 作 Deadman，W/S 前进/后退、A/D 左移/右移、
  R/F 上升/下降，E/Q 控制 Roll，↑/↓ 抬头/低头、←/→ 左转/右转，G 切换夹爪，Esc 停止，1–6 在关节模式选择关节；
  页面不再显示手柄状态，但浏览器接有标准手柄时仍兼容原手柄映射（可选）；
- 页面上的 `张开夹爪`/`闭合夹爪`、`回 Home`、`使能伺服`/`解除伺服` 和 `停止` 按钮都调用
  `station.*` 的正常接口；回 Home 需要确认，先解除伺服再调用 `station.home`。

安全和权限语义与直接调用工作站一致：

- 只有按住 Deadman（方向键/按住式按钮本身、键盘 Space，或可选手柄 LB）才发送运动目标；
  页面按加速度上限平滑速度，松开 Deadman 或窗口失焦时先平滑减速到 0 再停止发送目标，
  不会把滞后的测量位姿当作保持目标反向拉回；切换标签、断开手柄或页面隐藏会立即清零输入，
  工作站按 `hold_timeout_s` 保持最后目标；重新使能或失焦恢复后必须先松开再按 Deadman，
  避免残留输入立即运动；
- 伺服使用 `servo_start(rate_hz=100, hold_timeout_s=0.3, response='planned', max_accel_rad_s2=...)`
  + `servo_target` + `servo_stop`，流本身按关节加速度上限逐步改变速度（保持 `planned`
  响应，不切到固件直接跟随的 `direct`/`move_js`）；速度滑杆在点击「使能伺服」时决定该
  伺服会话的关节限速与加速度上限，运动中调高滑杆仍受该会话上限约束；每一步仍经过工作站的关节限位、余量、
  工作空间、指尖地板和碰撞检查；位姿模式要求后端能在伺服流中解 IK
  （`describe()['servo']['pose_targets']`）：Piper 用宿主 IK；UR 的控制器 IK
  （`getInverseKinematics`）在 servoJ 流中会阻塞约 300 s，所以 UR 需要宿主 Drake IK——
  `robot.options.ik_backend` 设为 `auto`（`ur5e_agent.json` 已设置：装了 pydrake 且
  `urdf_path` 存在时启用，否则退回控制器 IK）或 `drake`（缺失即启动报错），它按
  `tcp_offset` 和控制器基座 `fk_base_link` 求解 TCP 位姿，容差
  `ik_position_tolerance_m`/`ik_rotation_tolerance_rad` 默认 0.5 mm / 0.005 rad
  （流式目标以前一目标为种子，求解停在容差边界上，宽容差会留下等量的稳态偏差）；
  没有宿主 IK 的后端会自动切到关节点动模式；
- `停止` 按钮调用 `station.stop` 再结束伺服，是软件停止而不是物理急停；如果回执显示结果
  未知或工作站已锁定，页面不会自动清除锁定，必须在现场检查后由人点「恢复控制」（页面上的
  `停止` 不会解除锁定）；
- 令牌只存在当前标签页的 `sessionStorage`，通过 `Authorization: Bearer` 发给 `/call` 和
  `/ui/frame`；与 RPC 一样是 HTTP + 令牌明文，只在实验室内网使用。页面关闭或离开时用
  `keepalive` 请求 `servo_stop`，但浏览器异常退出仍以工作站的 `hold_timeout_s` 保底。

### 上线检查、热重载、开机自启、空闲收尾

```bash
# 只读，不动机器人：--task 用模拟设备构建配置（Drake 碰撞/IK、标定、接触模型）并探测 SAM3 与双目深度服务；
# --url 检查运行中的工作站：令牌、能否运动/是否被 block、机械臂状态与力矩、每个相机出图。全部通过退出码为 0
rtk station-check --task piper_agent --url http://127.0.0.1:8770
# 改了任务配置后免重启生效（servo 进行中会拒绝；改错了直接报错，原配置不变）
rtk station-reload --url http://127.0.0.1:8770
```

- 热重载生效的 `agent` 字段：容差、`joint_margin_rad`、`move_options`（速度/加速度）、超时、夹爪死区、
  静止判定、`contact_calibration`/`contact_options`、`idle`；其余（设备、相机、标定、录像、`T_world_base` 等）
  会列在 `needs_restart` 里，需要重启服务。
- 开机自启/崩溃自动重启：`deploy/robot-station.service`（systemd 用户服务，文件头有安装命令，改其中三处路径/任务名）。
  重启时 RealSense 可能还被上一个进程占着，相机启动会在 45 s 内自动重试，不用手动等。
- 空闲收尾 `agent.idle`（`piper_agent` 默认 `{"after_s": 30}`）：30 s 没有任何运动/夹爪/伺服指令后，
  若上次运动因接触被停下，沿原方向退回 2 cm；若夹爪被命令闭合却几乎闭死（≤ `empty_width_m`，默认 4 mm，
  说明没夹住东西），张开夹爪。夹着物体、只读、被 block、伺服中都不动；每个空闲期只做一次，
  有客户端调用在执行时让路。`relieve_contact` / `open_empty_gripper` 设为 false 可单独关闭，`{}` 整体关闭。

### 出故障后恢复（不用重启服务）

`station.status` 的 `arm_fault` / `gripper_fault` 说明为什么命令会被拒绝（正常为 None），网页横幅显示同样的文字。

| 情况 | 先在现场做 | 然后 |
|---|---|---|
| 保护性停止（例如压到物体） | 检查现场，在示教器上解除 | 网页「恢复控制」或 `station.recover()` |
| 示教器上手动点动、按过停止 | 停稳 | 同上 |
| 控制器重启、机器人网线拔插过 | 插好网线，上电并松开抱闸 | 同上 |
| 相机 USB 线拔插过 | 插回原来的线（最好是 USB 3 口） | 不用操作，约 5–10 秒自动恢复 |
| 夹爪对示教器和工作站都没反应 | 托住物体，手离开夹爪 | 「复位夹爪」或 `station.reset_gripper()` |

- `recover` 不移动机械臂：结束伺服、清空排队动作、重连断开的连接、重新加载 RTDE 控制脚本、确认静止，最后解除锁定。
  示教器上还有安全停止时会被拒绝；工作站不会远程解除保护性停止。
- 上表的机械臂和夹爪几行是 UR5 + Robotiq 的。Piper 上 `recover` 只做通用部分（结束伺服、确认静止、解除锁定），
  不会重连 CAN：CAN 线拔插后仍要重启服务；Piper 夹爪没有 `reset_gripper`，网页不显示「复位夹爪」。相机自动恢复两者相同。
- 恢复后如果夹爪还压着物体，先沿离开的方向移动。
- UR 的控制脚本会随保护性停止、示教器停止或手动点动退出，示教器上解除停止并不会重新启动它。运动命令这时
  直接以 `arm_not_ready` 拒绝，不会自动接管，避免和正在用示教器的人冲突。
- 相机（RealSense）约 4 秒没有新帧就重建数据流，连续重建仍没有画面时复位一次 USB 设备；共享内存通道和深度对齐
  接着用，客户端不用重连。重连会让其他线程停顿约 0.15 s（实测），所以只在机械臂没有伺服或运动时进行。
  掉线期间 `station.status` 的 `camera_faults` 会列出相机，网页显示离线，不再停在最后一帧。
- `reset_gripper` 会取消并重新激活夹爪（ACT 0 → 1），**手指完整开合一次，夹着的物体会掉落**，机械臂不动。
  复位后仍报故障，才需要给夹爪断电。
- Robotiq 故障码 0x0A 以上（过流、欠压、内部故障等）会锁存，示教器和工作站的命令都不再生效。工作站持续读取
  `ACT/STA/FLT`；“张开”命令 2.5 秒没有让手指动，也会在 `gripper_fault` 里提示。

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
  `max_speed_rad_s` 不受规划运动的 `move_options.speed` 限制，上限是 `robot.limits.max_velocity`（piper_agent 为 3 rad/s），
  客户端的控制环可以用到机器人允许的速度。`response='direct'`（须同时给 `max_accel_rad_s2`）让支持的机器人
  （Piper：`move_js`）对每个命令立即跟随，只在本次会话有效，结束后恢复 `planned`。Piper X 0.05 rad 阶跃实测：
  `planned` 为纯延迟 48–70 ms + 一阶时间常数 117–186 ms；`direct` 起动并不更快，且留下 17–38 mrad 稳态误差，默认仍用 `planned`。
- `stereo_pair(camera)` 另返回 `frame`：左图的 `frame_number`、`age_s`（拍摄到回复的秒数，相机时钟无法换算到主机时为 None）
  和 `received_age_s`（主机收到帧到回复）。用它把图像和拍摄时刻的关节状态配对；外部相机实测图像 50–65 ms 旧。
- `video(seconds, camera, path)`：从持续录像导出最近一段为 MP4（每帧标注是几秒前），用于回看运动过程。
- 运动补充（参照 ENPIRE 的 YAM 工具面）：`move_line`（控制点走直线，用于抓取、插入的最后几厘米）、`move_path`（多段直线一次执行）、
  `nudge(delta_m, rotate_rad, frame='world'|'tool')`（相对当前位姿直线微调）；`move_pose`/`move_joints`/`move_line`/`home` 可带
  `speed`/`accel` 只作用于本次运动（快动作，上限为 `robot.limits.max_velocity` 及按同比例放大的加速度）；`gripper(opening, wait=False)` 发出即返回；
  `gripper(0.0, force=N)`（`hold(..., force=)`）按指定夹持力夹紧，开度不变也会重发，用于夹牢手持工具（Piper 默认只有 1 N）。
- `capture(names, depth=False)`：只取彩色图，跳过深度（配置了 `agent.stereo_depth` 时每台相机要做一次约 0.2 s 的网络双目匹配），
  实测腕部相机约 5 ms 一帧，可以按 30 Hz 控制频率读图。
- `reachable(targets, line=False, start=None|'queue'|joints)`：一次检查多个目标（不动），逐个返回 `ok`、`why`（与真正下发时相同的拒绝原因）、
  `joints`、`joint_jump_rad`、`limit_margin_rad`。计算上就是逐个求 IK 和检查；价值在于 Agent 一次调用、一次模型往返看完全部候选，
  `start='queue'` 从排队动作结束的位置检查下一个动作。
- 流水线（`agent/actions.py`，参照 FastRUA）：`queue(actions)` 立即返回，工作站后台按顺序执行动作（每个动作是 `move_*`/`nudge`/`gripper`/`home`/`wait`
  步骤组成的数据），每步仍走同一套规划、检查、接触停止和回执；动作结束产生报告事件，`events(since, timeout)` 长轮询取回。
  某步被拒绝或失败时该动作记为 `error` 并丢弃后面排队的动作，机械臂停在原处；排队期间直接运动命令被拒绝，`stop` 中断并清空。
  最多 3 个动作等待。技能 CLI 每次调用都附带上次以来的报告，使报告自然出现在 Agent 的下一轮里。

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
rtk doctor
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

### 启动 station 服务

机械臂、夹爪 URCap 和相机都就绪后，把工作站暴露成 HTTP 服务：

```powershell
cd D:\ws\robot          # 仓库的父目录

# 只读：能读状态、拍照，运动请求一律拒绝
rtk serve ur5e_agent

# 允许运动；--host 0.0.0.0 才接受其他机器的连接
rtk serve ur5e_agent --execute --host 0.0.0.0 --port 8770

# 不接硬件，先验证配置、令牌和端口
rtk serve ur5e_agent --mock --execute
```

- 默认只监听 `127.0.0.1:8770`。
- 令牌首次启动生成到 `%USERPROFILE%\.config\robot_toolkit\station.token`，
  或用环境变量 `ROBOT_STATION_TOKEN` 指定。
- `Station.open()` 会连接机械臂（`--execute` 时加载 RTDE control 脚本）、Robotiq
  夹爪（63352）并打开全部相机；相机没插会等 8 秒后报
  `cameras did not deliver frames`。
- 运动要求示教器速度标度大于 0，否则适配器直接拒绝。

另开一个终端检查（只读，不动机器人）：

```powershell
rtk station-check --url http://127.0.0.1:8770
```

客户端用法不变：

```python
from robot_toolkit.agent import RemoteStation
station = RemoteStation('http://192.168.1.100:8770').open(execute=True)
print(station.read().q)
```

`station.home()` 使用任务配置的 `agent.home_joints_rad`；`ur5e_agent.json` 已填成与
`robot.options.home_joints` 相同的关节角。

### 踩过的坑

- **`speed_scaling = 0`**：示教器速度滑块在 0% 时控制器照样接受 `moveJ`/`servoJ`，
  只是机器人不动，很容易误判成执行成功。`robot/ur_rtde.py` 会在发送运动指令前读一次
  速度标度，为 0 时抛 `RobotUnavailable`；读不到不影响发送。
- **相机没插**：`Station.open()` 会等满 8 秒后抛 `cameras did not deliver frames`，
  只验证机械臂时不要走 agent 服务。
- **`station.solve` 对所有位姿都报无解**：控制器 IK 连"当前位姿本身"都返回空，通常是
  RTDE control 连接上的 TCP 偏移被重置了（机器人重启、示教器切换程序，或别的客户端
  调过 `setTcp`）。重启 station 服务即可恢复——启动时会重新下发
  `robot.options.tcp_offset`。`UrRtdeRobot.inverse_kinematics` 会把控制器异常吞成空列表，
  所以现场只看到"无解"。
- **机械臂一动不动、脚本却正常结束**：先查 RTDE 状态位和速度标度——

  ```python
  from rtde_receive import RTDEReceiveInterface
  r = RTDEReceiveInterface("192.168.1.50", 125.0)
  bits = r.getRobotStatus()
  print("program_running:", bool(bits & 0b10), " speed_scaling:", r.getSpeedScaling())
  ```

  `program_running=False` 说明 RTDE 控制脚本已经停了（示教器按了停止、切到示教/拖动
  模式，或示教器断开），此时 `servoJ`/`moveJ` 被接受但机器人不动，`getInverseKinematics`
  也可能返回空。`speed_scaling=0` 不等于速度滑块为零，还要核对 `getTargetSpeedFraction()`
  和控制器程序状态。现场确认工件已安全处置、人员撤离且控制器允许恢复后，再由操作员
  按规程恢复控制程序。不要靠调高速度或清除软件锁来代替故障排查。
