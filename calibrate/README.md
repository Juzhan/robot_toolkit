# 标定（calibrate）

基于标定板的手眼标定与内参标定。采集、求解、验证都在这一层，机器人/相机差异留在
`robot/`、`camera/` 适配器里。

## 能做什么

| `calibrate.kind` | 结果 | 用途 |
|---|---|---|
| `handeye` | `T_tcp_camera`（eye-in-hand）或 `T_base_camera`（eye-to-hand） | 把相机像素换算到机械臂坐标 |
| `intrinsics` | `K` + 畸变 | 相机内参，不需机器人 |
| `both` | 两套一起解 | 从零标定 |

`eye` 选择安装方式：`eye_in_hand`（相机装在腕部，标定板固定）或
`eye_to_hand`（相机固定，标定板夹在手上或由人举着）。

## 标定板

项目自带可打印的 ChArUco 板：`assets/board_charuco_300dpi.pdf`（及 `.png`）。

- **按 100% 比例打印**（不要"适合页面"），打印后量一下实际方格边长，
  写进 `calibrate.square_size`。300 dpi 打印缩放会让实际尺寸与名义值不同。
- 默认参数（旧 UR5 协议沿用至今）：

```json
"board": "charuco",
"squares": [7, 10],
"square_size": 0.026,
"marker_size": 0.0195,
"aruco_dict": "DICT_5X5_100",
"min_corners": 6
```

- 也支持普通棋盘格：`"board": "chessboard"`，`"pattern": [9, 6]`（内角点数），
  `"square_size"` 同样按实测填写。棋盘格要求整板可见，容错比 ChArUco 差。
- 板要平整、不反光；eye-in-hand 时把板固定在桌面上，标定过程中不能移动。

## 任务配置

在 `configs/tasks/<name>.json` 里写 `mode: "calibrate"` 和 `calibrate` 段，
字段对应 `calibrate/options.py` 的 `CalibrateOptions`。最小示例：

```json
{
  "slug": "ur5e_calibrate",
  "mode": "calibrate",
  "robot": {"kind": "ur_rtde", "options": {"ip": "192.168.1.50", "tcp_offset": [0, 0, 0.1488, 0, 0, 0]}},
  "gripper": {"kind": "none"},
  "collect": {"cameras": [
    {"kind": "realsense", "name": "wrist_camera", "width": 640, "height": 480,
     "fps": 30, "depth": false, "serial": "846112070112"}
  ]},
  "calibrate": {
    "kind": "handeye", "eye": "eye_in_hand", "camera": "wrist_camera",
    "board": "charuco", "squares": [7, 10], "square_size": 0.026,
    "marker_size": 0.0195, "aruco_dict": "DICT_5X5_100",
    "min_samples": 27, "frames_per_pose": 6,
    "quality_protocol": true, "verify_samples": 8, "verify_after": true,
    "auto": true, "pose_count": 64, "pose_delta_rad": 0.2,
    "settle_s": 1.0, "speed_scale": 0.25,
    "require_initial_board": true, "require_safety_envelope": false,
    "aim_at_board": true,
    "aim_hint_path": "robot_toolkit/configs/calibration/ur5e_collect_cameras.json"
  }
}
```

常用字段：

| 字段 | 说明 |
|---|---|
| `camera` | 参与标定的相机名；必须在 `collect.cameras` 里 |
| `min_samples` | 训练位姿下限；`quality_protocol` 时实际需求是 `min_samples + verify_samples` |
| `frames_per_pose` | 每个位姿采几帧（≥3），取最新且板停稳的帧 |
| `quality_protocol` | 保留图像/观测/报告，训练与独立验证分离，不自动应用新外参 |
| `verify_after` / `verify_samples` | 采完训练集后再采一组独立验证位姿并验收 |
| `auto` | 自动扫描（会移动机械臂，必须配 `--yes`） |
| `pose_count` / `pose_delta_rad` | 自适应扫描的尝试次数与每次关节步长 |
| `settle_s` | 每个位姿到位后等待时间；`settle_tol_rad` 到位判定 |
| `speed_scale` | 自动扫描的速度倍率 |
| `require_initial_board` | 起始位姿必须能看到板，否则直接失败 |
| `aim_at_board` / `aim_hint_path` | 用已有外参当粗略提示，视觉伺服把相机对准板中心再扫描 |
| `require_safety_envelope` / `safety_path` | 只用采样 TCP 范围约束运动；没有包络时置 false，靠任务的碰撞/工作空间检查 |
| `apply` | 求解后是否直接写回 `calibration_paths` 指向的标定文件；`quality_protocol` 下必须人工确认后再 apply |

## 运行

仓库根目录（`run.py` 所在）执行，或在父目录用 `python -m robot_toolkit.tasks.cli`：

```powershell
# 自动扫描标定（会动机械臂；确认工作区无人、急停在手）
python run.py ur5e_calibrate calibrate --yes

# 不接硬件，先看配置解析出的计划
python run.py ur5e_calibrate calibrate --dry-run

# 只读检查配置能否构建（mock 设备）
python run.py ur5e_calibrate calibrate --mock
```

手动摆位（`auto: false`）时程序会提示逐位姿摆放并回车采集，适合自动扫描不安全或
板只能在特定角度看到的场合。

结果默认为 `outputs/robot_tasks/<slug>/calibration.json`；`quality_protocol` 时写在
`<时间戳>/calibration.json`，同目录保存原始图像、观测、执行报告与重投影叠图。

## 验收标准

求解后看 `quality_protocol` 生成的报告：

- 训练重投影 RMS：eye-in-hand 优 < 1.0 px、可接受 < 2.0 px；
  eye-to-hand 优 < 1.5 px、可接受 < 3.0 px
- 独立验证（held-out）同样达标才算通过；训练残差不能替代验证
- 深度检查与像素检查分开报告
- 位姿覆盖：既有平移也有旋转激励；板总在同一角度会让某个自由度解不出来

确认后把 `<时间戳>/calibration.json` 中的外参合并进任务配置 `agent.calibration_paths`
指向的文件（`apply: true` 或手动），再重启 station 生效。

## 常见问题

- **`相机帧过期` / 打不开相机**：RealSense 被别的进程占着（例如 station 服务）。
  先停服务再跑标定；Windows 上杀进程后 USB 可能需要几秒到几十秒才重新枚举。
- **起始位姿看不到板**：`require_initial_board` 会直接失败。先用
  `nudge`/`move_pose` 把相机移到板上方约 0.3–0.5 m、板占画面 1/3 以上，
  再跑自动标定；或依赖 `aim_at_board` + `aim_hint_path` 的已有外参自动对准。
- **`no inverse-kinematics solution`**：位姿超出 UR5 可达范围，降低 `pose_delta_rad`
  或换起始位姿。
- **全空 / 机器人不动**：检查 `robot_status_bits` 的 `program_running` 位与示教器
  速度标度，参考 `docs/real_robot_run.md`。
- **`require_safety_envelope` 报缺 safety_path**：UR 任务可置 `false`，改由
  `robot.limits.obstacles`/`workspace` 与关节限位保护；Piper 任务通常保留包络。

## 目录

| 文件 | 职责 |
|---|---|
| `capture.py` | ChArUco/棋盘格检测、`CalibrationSession` 采集成对观测 |
| `protocol.py` | 新帧聚合、机械臂与板双重停稳、报告保存 |
| `auto.py` | 自动扫描：位姿来源 → 安全筛选 → 运动 → 采集 |
| `view_plan.py` | 固定 train/verify 位姿清单（FK + 工作空间约束） |
| `handeye.py` | Park-Martin AX=XB 求解 |
| `intrinsics.py` | Zhang 标定（可选 OpenCV 精修） |
| `identity.py` | 相机/板身份，防止换板后误用旧解 |
| `quality.py` | 独立验证、重投影叠图 |
| `store.py` | 标定 JSON 的读写与合并 |
| `options.py` | `CalibrateOptions` 字段定义 |
| `plan_cli.py` / `quality_cli.py` | 位姿规划与质量检查命令行 |

更细的分层与安全假设见 `docs/calibration_architecture.md`。
