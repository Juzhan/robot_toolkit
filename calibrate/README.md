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
`eye_to_hand`（相机固定，标定板夹在手上/由人举着，或在末端贴少量稀疏标签）。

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

### 双图案板（ChArUco + AprilGrid）

`assets/Hybrid_Calibration_A4_v2.pdf`、`assets/Hybrid_Calibration_A4_v3_large.pdf`
是左右并排的两块图案：左边 ChArUco，右边 AprilGrid（tag36h11），两者在同一张纸上
有固定的相对位置。`HybridDetector` 把两边都检出，并把 AprilGrid 的点换算到
ChArUco 板坐标系，一幅图从 42 个角点变成 186 个（v2），PnP 位姿更稳，板和相机
倾斜、有遮挡时也更不容易整帧作废。

| preset | ChArUco | 方格 | AprilGrid | 角点数 | 实测偏移 |
|---|---|---|---|---|---|
| `hybrid_v2` | 7×8 | 18 mm | 6×6 | 42 + 144 | (138.0, 5.0) mm |
| `hybrid_v3` | 5×6 | 24 mm | 4×4 | 20 + 64 | (144.0, 5.0) mm |

```json
"board": "hybrid",
"board_preset": "hybrid_v2",
"square_size": 0.018
```

`square_size` 填实测的 ChArUco 方格边长；标记边长、tag 尺寸、tag 间距和两图之间
的偏移都按 `square_size / 名义方格` 同比例缩放，所以只需要量一个尺寸。
`board_preset` 留空时按 `squares` 自动匹配。两种板都在 PDF 上印了 100 mm 校验尺，
打印后先量校验尺。

### 纯 AprilGrid 场景板（Tag6-150）

`assets/AprilGrid_Tag6_150mm_16.5mm_A4.pdf`（A4 100%，带 100 mm 校验尺与说明）和
`assets/AprilGrid_Tag6_150mm_16.5mm_150mm.pdf`（150 × 150 mm 精确页面）由
`assets/make_board_aprilgrid_tag6.py` 用代码生成（OpenCV 生成位图矩阵 + ReportLab
矢量绘制）：6 × 6 枚 `DICT_APRILTAG_36h11`（ID 0–35，左下为 0，x 向右、y 向上），
标签黑方块 16.5 mm，间距 4.95 mm，7 × 7 网格顶点有 4.95 mm 黑色角点块，中心距
21.45 mm，板面 150 × 150 mm（四周白边 8.175 mm）。检测器预设 `tag6_150` 在
`calibrate/aprilgrid.py`，通过 `scene_board: "aprilgrid"` 作为 `tag_cluster` 的固定
场景板使用；`scene_square_size` 填实测标签黑方块边长（0 使用名义 16.5 mm）。

注意：这块板占用了 `DICT_APRILTAG_36h11` 的 **ID 0–35**。和末端稀疏标签同时使用时，
末端标签必须选 36 及以上的 ID；`assets/EndEffector_AprilTag36h11_tag6.pdf` 提供了
30 mm（ID 36–39）和 20 mm（ID 40–43）两页，示例任务
`configs/tasks/piper_calibrate_tags_tag6.json` 使用 ID 36–39（30 mm）+ 该场景板。

### 眼在手外稀疏标签 + 可选固定场景板（`board: "tag_cluster"`）

相机固定、机械臂末端贴少量 AprilTag/ArUco 时，不需要把大标定板夹在手上：
末端标签刚贴在法兰/夹爪底座等刚体上，标定期间不会因为板掉落或碰撞受限。
每个标签的四角独立检测；标签相对 TCP 的布局**不需要事先知道**，求解器会把
`T_base_camera` 和每个标签的 `T_tcp_tag` 一起优化（先用同标签位姿对的 AX=XB
初始化，再做四角重投影的非线性拟合）。`board: "tag_cluster"` 目前只支持
`eye: "eye_to_hand"` 和 `kind: "handeye"`。

项目自带打印文件：

- `assets/EndEffector_AprilTag36h11_hybrid_v3.pdf`：50 mm（ID 16–19）+ 30 mm（ID 20–23）
- `assets/EndEffector_AprilTag36h11_hybrid_v3_small.pdf`：30 mm（ID 24–27）+ 20 mm（ID 28–31）
- `assets/EndEffector_AprilTag36h11_tag6.pdf`：30 mm（ID 36–39）+ 20 mm（ID 40–43），适配 Tag6-150 场景板
- 生成脚本：`assets/make_end_effector_tags.py`

使用 100% 缩放打印，量黑方块边长和 100 mm 校验尺；`tag_size` 填**黑方块边长**
（不含白边）。若和固定板 V3 同时使用，V3 板占用 `DICT_APRILTAG_36h11` ID 0–15
和 `DICT_5X5_100` ID 0–14，上面的 ID 段都不冲突；标签之间不要重复 ID。
标签要哑光、平整贴在刚性底板上；不要贴在会开合的手指上（除非单独建模）。

`scene_board` 是一个**场景中固定不动**的标定板（`hybrid_v3` 或 AprilGrid `tag6_150`）。它可以在
部分甚至大部分帧被机械臂挡住：只有检测到板的帧才参与，缺失帧直接跳过，不会导致
采集失败。若配置了 `require_scene_board: true`，则整次采集至少要有 `scene_min_views`
帧看到板。求解后会把固定板位姿写进标定结果：`meta.scene_board_pose` 同时给出
`T_cam_board` 和 `T_base_board`（后者可作为场景/工作台坐标系用于定位），并检查
各次观测是否稳定；独立验证阶段也会对比 held-out 帧里的板位姿。

注意：`tag_cluster` 用**固定内参**求解，`intrinsics_mode` 只能为 `factory`
（`auto` 会退化成 `factory`）；请先用相机驱动内参或已验证的 `intrinsics_path`，
不要用稀疏小标签同时重标焦距/畸变。末端标签布局是刚性的；如果换了贴法或标签，
`board.tag_ids/tag_size/tag_dictionary` 变化会让旧解失效（身份检查会拒绝）。

示例配置（`configs/tasks/piper_calibrate_tags_v3.json`，机器人/相机按实际修改）：

```json
"calibrate": {
  "kind": "handeye", "eye": "eye_to_hand", "camera": "external_camera",
  "board": "tag_cluster",
  "tag_dictionary": "DICT_APRILTAG_36h11",
  "tag_ids": [20, 21, 22, 23],
  "tag_size": 0.030,
  "min_tags": 1,
  "scene_board": "hybrid", "scene_board_preset": "hybrid_v3",
  "scene_square_size": 0.024,
  "scene_min_views": 1, "require_scene_board": false,
  "intrinsics_mode": "factory",
  "auto": true, "pose_count": 400, "pose_delta_rad": 0.5,
  "sweep_step_rad": 0.15, "sweep_reanchor": true,
  "min_samples": 24, "verify_samples": 8, "verify_after": true,
  "quality_protocol": true, "require_initial_board": true
}
```

自动采集使用关节空间自适应游走，起始位姿必须能看见末端标签（`require_initial_board`）；
`poses` 数组可给出固定位姿清单。标签在末端，不需要配置 `held_object_*` 或
`clamp_force_n`。求解结果写入 `CalibrationStore` 的 `base_camera`，并在 `meta` 中附带
`tag_poses`（各标签 `T_tcp_tag`）和 `scene_board_pose`（若检测到固定板）。报告包含
每个标签的可见帧数、独立验证的重投影/漂移，以及固定板位姿一致性的
`scene_board` 检查。定位时可用 `calibrate.tag_cluster.locate_tcp(state, view)` 从
一帧标签观测估计 `T_base_tcp`；固定板的 `T_base_board` 可作为场景坐标系。

### 评估起点（`start_eval`，不动机械臂）

自适应扫描只在起点附近（`pose_delta_rad`，按 `sweep_joint_weights` 加权，基座不转）游走，
所以起点决定了能拍到什么。`start_eval` 用一次已有结果（`solution.json` 的外参、标签布局和内参）
预测：从这个起点出发，扫描能到达的位姿（关节限位、安全包络、工作空间都会过滤）里，
哪些位姿能让相机看到标签（在画面内留边、朝向相机、足够大）。然后用这些位姿上标签角点重投影的
Fisher 信息，把标签布局当作冗余参数消去，预测外参的 1σ 误差（mm / °）：

```bash
python -m robot_toolkit.calibrate.start_eval configs/tasks/piper_calibrate_tags_v3.json \
    --solution <上次运行>/solution.json --station http://127.0.0.1:8770 [--improve]
```

`--q` 可以直接给关节角，并且可以写多次，一次比较多个起点。`--improve` 会在附近逐个关节试探 ±0.15 rad，
给出预测更好的起点。σ 是相对分数：它假设先验正确、噪声为白噪声，不包含滑动、晃动和检测偏差，
只能用来比较起点，不代表绝对精度。输出里还有被拒原因的计数，例如起点本身超出安全包络。
实测（Piper，外部相机）：好起点（TCP 离相机约 0.37 m，标签约 41–45 px）预测 0.2 mm，实际重新拟合
漂移约 3 mm；差起点（约 0.57 m 远，末端移动范围小）预测 0.4–0.5 mm，实际漂移 19–46 mm。
排序一致，只是实际差距比预测更大。

### 合并多次采集（`quality_cli merge`）

末端标签分布在不同面上时，一次扫描只能正对其中一面。可以每面各跑一次标定（各自正对相机），
再离线合并求解：

```bash
python -m robot_toolkit.calibrate.quality_cli merge runA/views.json runB/views.json \
    --per-run-layout --out outputs/robot_tasks/<任务>/merged_<时间>
```

- 各次采集的相机、序列号、板/标签定义、场景板和固定内参必须完全一致，否则拒绝合并。
- 训练视角和验证视角按各次采集时的角色保留：在训练视角上求解，在验证视角上独立验证，
  输出 `views.json`、`solution.json`、`report.json`、`verify.json`、`calibration.json`，
  不会自动应用。
- 不加 `--per-run-layout` 时所有运行共用一套标签布局，要求两次之间夹持物**完全没动**。
  加上后每次运行的标签位姿各自求解（ID 记作 `id + 1000·运行序号`），只共用相机外参，
  再靠固定场景板把各次运行连起来；夹持物在两次之间可能被碰动或滑动时应加上。
- 实测（Piper，夹爪夹着贴标签的盒子，默认 1 N 夹持力）：腕部转动 ±60° 后，盒子相对 TCP
  整体移动了 6–9 mm / 4–5°（同一面两个标签之间只差 0.4–0.8 mm），共用布局合并后残差从
  约 1 px 升到 1.9 px，按运行分开布局后回到 1.16 px。要让多面标签真正加强约束，应先把
  标签固定到法兰或夹紧，别只依靠夹爪的摩擦力。

## 板面形变（可选）

纸贴在木板上一定不平，长边或短边起拱会让重投影残差里出现一个随板坐标平滑变化的
分量。这个形变在每一帧都相同，所以它是**标定板的属性**，可以作为共享的优化变量和
手眼变换一起解：`calibrate.shape`。

| `shape` | 模型 | 适用 |
|---|---|---|
| `none`（默认） | 刚性平面板 | 现状，行为不变 |
| `quadratic` | 整板一张二次曲面，3 个参数 | 单块 ChArUco / 棋盘格 |
| `fold` | 两块图案各自刚性的相对位姿，6 个参数 | 双图案板 |

关键点是**规范固定**：板的旋转能吸收 `z += a·y`、`z += b·x`，平移能吸收 `z += c`，
所以只参数化 `{1, x, y}` 的正交补（在观测到的板点集上投影掉）。不这样做，形变会
和板位姿抢同一份残差，解不唯一。`fold` 同理：整体刚体运动归板位姿，只有两块图案
之间的相对倾斜无法被吸收。

使用方式：

```json
"shape": "quadratic"        // 或 "fold"（需要 board=hybrid）
```

注意事项：

- 形变参数是**全场共享**的，所以独立验证位姿可以直接受用它，不需要重新拟合。
- 训练残差一定会因为多了几个自由度而下降，**不能用训练残差判断有没有帮助**。
  比较方式：同一批数据分别以 `shape=none` 和 `shape=quadratic` 跑
  `quality_protocol`，看 `verify.json` 的 held-out `mean_rms_px` 和外参漂移。
  报告里的 `shape_comparison` 会同时给出两种模型的训练残差作参考。
- 建议固定内参估形变：板的弯曲和焦距在单目里高度耦合（弯曲看起来像另一个焦距）。
  把 `intrinsics_mode` 显式设为 `factory` 或先单独标好内参，不要同时放开 `K` 和形变。
- 若 `board_shape.sag_mm` 只有零点几毫米，而 held-out 残差没有改善，说明形变低于
  噪声水平，保持 `none` 更省事。

**实测（UR5，A4 双图案板 v3 贴在弯木板上）**：二次曲面解出拱起 1.74 mm，折叠模型解出
1.39°；残差只从 0.806 降到 0.800 / 0.792 px，三种模型的外参彼此差 0.1 mm / 0.01° 以内，
和平纸上两次游走的结果只差 0.3–0.5 mm / 0.05°，与平纸自身的重复性（0.22 mm / 0.05°）
同量级。也就是说，这个量级的弯曲**不会把手眼外参带偏**，刚性模型就够用。

弯曲真正会出问题的是**同时重新拟合内参**：弯曲和畸变互相冒充，那次运行里重拟合内参的
交叉验证误差（1.27 px）反而比零畸变还差。所以弯板上要冻结内参——配置
`intrinsics_path` 指向已验证的标定文件，再设 `intrinsics_mode: "factory"`。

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
| `board` | `charuco` / `chessboard` / `hybrid`（双图案板）/ `tag_cluster`（末端稀疏标签） |
| `board_preset` | `hybrid` 用的板型：`hybrid_v2` / `hybrid_v3`；留空按 `squares` 匹配 |
| `tag_dictionary` / `tag_ids` / `tag_size` / `min_tags` | `board=tag_cluster` 时的末端标签字典、ID 列表、黑方块边长（m）和每帧最少标签数 |
| `tag_corner_refine` | 末端标签角点精修：`apriltag`（默认，最精确，但标签四周都要有白边）、`subpix`（标签贴边或被夹爪挡住白边时用）或 `none` |
| `scene_board` / `scene_board_preset` / `scene_square_size` | 可选固定场景板（`hybrid` / `charuco` / `chessboard`）及其实测尺寸；只有检测到才参与，缺帧视为遮挡 |
| `scene_min_views` / `require_scene_board` | 整次采集至少多少帧看到固定板；`true` 时不足则拒绝求解，默认 `false` |
| `shape` | 板面形变优化变量：`none` / `quadratic` / `fold`，见上文 |
| `min_samples` | 训练位姿下限；`quality_protocol` 时实际需求是 `min_samples + verify_samples` |
| `frames_per_pose` | 每个位姿采几帧（≥3），取最新且板停稳的帧 |
| `quality_protocol` | 保留图像/观测/报告，训练与独立验证分离，不自动应用新外参 |
| `verify_after` / `verify_samples` | 采完训练集后再采一组独立验证位姿并验收 |
| `auto` | 自动扫描（会移动机械臂，必须配 `--yes`） |
| `pose_count` / `pose_delta_rad` | 自适应扫描的尝试次数与每次关节步长 |
| `settle_s` | 每个位姿到位后等待时间；`settle_tol_rad` 到位判定 |
| `approach_rad` | 同向接近：每个位姿先到 `q - approach_rad` 再到 `q`，让关节间隙总停在同一侧；0 = 关闭 |
| `speed_scale` | 自动扫描的速度倍率 |
| `use_native` | 机械臂移动方式。不填（默认）由后端决定：Piper 走宿主 min-jerk 流，UR 走控制器 moveJ。`true` 强制控制器规划；Piper 上扫描速度 0.2 rad/s 只对应约 6 % 速度档，固件规划在这个档位停下时会来回抖动（实测关节 6 移 0.1 rad，停后有 3–7 次反向）。`false` 强制宿主流 |
| `require_initial_board` | 起始位姿必须能看到板，否则直接失败 |
| `held_object_radius_m` / `held_object_drop_m` | 板夹在手上（眼在手外）：TCP 半径内的任何点都不能比起始高度低 `held_object_drop_m` 以上；每个位姿移动前沿关节线性路径检查，不满足就跳过。半径界很保守，带倾斜的位姿大多被拒 |
| `held_object_points_tool_m` | 用 TCP 坐标系下的实际点（例如夹着的平板四角，含厚度）代替半径界：这些点里最低的一个不能比起始时最低点低 `held_object_drop_m` 以上；非空时自动启用检查 |
| `clamp_force_n` | 采集前以该力（N）夹紧，夹爪开度变化超过 `clamp_slip_m` 时停止 |
| `drag` | 拖动采集：手臂进入拖动模式，关节在 `drag_still_s` 内变化不超过 `drag_still_tol_rad` 且和已采姿态至少有一个关节相差 `drag_min_change_rad` 时自动采一组；`drag_timeout_s` 为总时长上限，Ctrl-C 提前结束并求解。Piper 拖动时会放开夹爪，所以眼在手外的板必须用其他方式固定在法兰上 |
| `aim_at_board` / `aim_hint_path` | 用已有外参当粗略提示，视觉伺服把相机对准板中心再扫描 |
| `aim_grid` | `true` = 对准网格（只平移、始终瞄板心）；`false` = 对准后做自适应随机游走。UR5 用 `false`，见"可重复性" |
| `coverage_count` | 游走前先采的覆盖位姿数：在对准距离上取对准视角方向（板心→相机）及偏离它 `coverage_tilts_deg`（默认 30°）× `coverage_azimuths`（默认 4）个倾斜视点，相机原地转动让板心落在画面四角和四边中点（离主点 `coverage_image_fraction`，默认 0.5）；不受 `board_center_tol_px` 限制；`coverage_max_joint_delta_rad` 丢弃任一关节离对准位姿超过该值的位姿（0 = 不限）；`coverage_count` 为 0 = 关闭 |
| `require_safety_envelope` / `safety_path` | 只用采样 TCP 范围约束运动；没有包络时置 false，靠任务的碰撞/工作空间检查 |
| `intrinsics_mode` | `auto`（三种内参模型按交叉验证选）/ `factory` / `calibrated` / `calibrated_k2`，见"内参模型怎么选"；`tag_cluster` 只支持固定内参（`auto` 等价于 `factory`） |
| `intrinsics_path` | 已验证的标定文件；其中的内参作为 `factory` 候选和求解起点。留空则用相机驱动给的值（RealSense 报零畸变） |
| `apply` | 求解后是否直接写回 `calibration_paths` 指向的标定文件；`quality_protocol` 下必须人工确认后再 apply |

## 运行

装好本库后（见根目录 README「安装」），任意目录执行：

```powershell
# 自动扫描标定（会动机械臂；确认工作区无人、急停在手）
rtk task ur5e_calibrate calibrate --yes

# 单独标内参：自动把板扫到画面四边（需要已有的手眼外参当运动提示）
rtk task ur5e_intrinsics calibrate --yes

# 同一台设备、双图案板 + 面板形变（推荐先拿它和上一份结果对比）
rtk task ur5e_calibrate_hybrid calibrate --yes

# Piper X 腕部相机，双图案板 v3，对准后游走
rtk task piper_calibrate_hybrid calibrate --yes

# Piper X 外部固定相机：末端 AprilTag + 场景固定 V3 板（板可被遮挡）
rtk task piper_calibrate_tags_v3 calibrate --yes

# Piper X 腕部相机，拖动采集：手臂进入拖动模式，拖到新姿态停约 1 秒自动采一组，
# 不用按键；采够或 Ctrl-C 后用已采到的视角求解，结束时退出拖动模式并保持姿态
rtk task piper_calibrate_hybrid_drag calibrate --yes

# 现有 ChArUco 板，只把板面弯曲当优化变量
rtk task ur5e_calibrate_shape calibrate --yes

# 不接硬件，先看配置解析出的计划
rtk task ur5e_calibrate calibrate --dry-run

# 只读检查配置能否构建（mock 设备）
rtk task ur5e_calibrate calibrate --mock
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
- 独立验证视角在整个扫描过程中均匀穿插选取（`verify_indices`），不取最后 N 张：
  扫描按最近邻顺序走，末尾那批位姿集中在位姿空间的一角，拿它验证测到的是外推误差
  （同一台设备三次运行曾因此得到 0.77 / 0.84 / 1.24 px）。固定清单仍按清单里的角色划分
- 深度检查与像素检查分开报告
- 位姿覆盖：既有平移也有旋转激励；板总在同一角度会让某个自由度解不出来
- 开了 `shape` 时，以 held-out 残差是否改善决定要不要保留（见"板面形变"）；
  报告里的 `board_shape.sag_mm` / `angle_deg` 是解出来的物理量，可用来判断量级是否合理
- 像素残差只说明一致性，不是绝对定位精度；绝对精度用下面的触碰测试确认

确认后把 `<时间戳>/calibration.json` 中的外参合并进任务配置 `agent.calibration_paths`
指向的文件（`apply: true` 或手动），再重启 station 生效。

### 可重复性（UR5 实测，2026-12-10）

同一块板、同一台相机，冻结内参，比较单次标定解出的外参：

| 扫描方式 | 一次运行的两半数据之差 | 两次独立运行之差 |
|---|---|---|
| 对准 + 随机游走（`aim_grid: false`） | 0.35 mm / 0.09° | **0.22 mm / 0.05°**（三次之间 ≤1 mm / 0.17°） |
| 对准网格（`aim_grid: true`） | 1.5 mm / 0.47° | 1.8 mm / 0.50°，且两次一致地偏约 1° |
| 网格 + 光轴轮转 `[0, 30, -30]` | 0.6–0.9 mm / 0.3–0.5° | 0.8 mm / 0.46° |

网格只平移和俯仰相机，外参旋转约束弱，**两次网格结果彼此一致但会一起偏**，
单看重复性会误以为可靠。判断外参是否可信，要用不同扫描方式的数据交叉预测，
或者做触碰测试，不能只看同一种扫描的重复次数。弯木板（拱起约 1.7 mm）上用游走
标定两次，彼此差 0.08 mm / 0.05°，与平纸结果差 0.2–0.4 mm / 0.04°，见"板面形变"。

### 触碰测试（绝对精度）

让 TCP 去指相机检测到的点，用尺子量偏差，这是唯一不依赖标定自身的检验：

1. 相机在板上方约 0.4 m 检测标定板，用新标定把若干已知角点（板心附近和四角）
   换算到基座系；从几个不同视角各算一次，各视角预测的差应在 1 mm 左右。
2. TCP 竖直朝下，分段（高位 → 接近 → 悬停）移到每个点正上方，指尖离纸面留
   10–15 mm，不接触。每段从机械臂当前实际关节角求 IK，交给保护层复核路径。
3. 从正上方量指尖中心相对角点的水平偏差，再量指尖到纸面的高度。

UR5 + 2F-85 实测（新标定，相机距板约 0.44 m）：水平 ≤2 mm（各点方向一致，无旋转
型偏差），垂直方向相机把纸面看高约 3 mm（±1 mm）——这是图像数据确定不了焦距造成的
深度偏差，需要外部真值才能消除。同一批图像推算，12-08 的旧标定（零畸变）水平相当、
垂直偏高约 6 mm，重投影 1.14–1.31 px（新标定 0.74–0.83 px）。

注意 2F-85 的指尖随开合沿圆弧移动：张开时在 TCP 外 15.8 mm，闭合时约 28 mm。
读高度前先确认手指状态；`ur5e_agent.json` 的地面保护已同时包含两种状态的指尖点。

### Piper X 实测（2026-12-10，`piper_calibrate_hybrid`，A4 双图案板 v3）

两次独立游走（关节范围约 9° 和 20°）共 70 个视角：单视角 PnP 0.49 px，同一关节目标
从 10 个方向返回时板位姿散布 ≤0.74 mm / 0.1°，但手眼残差 1.8–2.4 px，并且随扫描范围
增大而增大。残差是系统性的，来自机械臂运动学误差，不是检测或板子的问题：只加一个 j4
零位偏置时，几次运行分别解出 +4.6° 到 +5.9° 不等，交叉验证改善有限；放开 j2–j5 偏置时
各值互相抵消且不稳定。原因是 j2、j3、j4 三个俯仰轴平行，零位、连杆长度和受载变形难以
分开。所以纯手眼模型在 Piper 上大范围扫描时约 2 px 是下限，外参平移随扫描范围漂移约
±6 mm。不要期望 Piper 达到 UR5 的 <1 px。

双图案板的 AprilGrid 角点在静止机械臂上仍有 0.3–0.4 px 帧间抖动（ChArUco 约 0.1 px），
所以 Piper 配置把 `board_jitter_px` 设为 0.5。

**零点重设后（2026-12-11）**：用 AgileX 上位机重新设定关节零点，与此前相比 j4 +4.6°、j6 +7.1°，
j2/j3 约 ∓1.3°。j4 这一项与上面从标定数据估计的零位偏差（+4.6° 到 +5.2°）一致。同样的
扫描结果：训练 1.96 px、交叉验证 2.12 px、独立验证 1.69 px（可接受），外参漂移
1.6 mm / 0.34°；重设前分别是 3.02 / 3.51 / 2.45 px 和 9.5 mm / 1.24°。关节零点改动后，
已有的手眼外参不再有效，必须重新标定。

同一天又换到弯木板上（固定内参）标定一次：独立验证 1.56 px。二次曲面模型解出拱起 2.35 mm，
折叠模型解出 4.06°，但交叉验证都比刚性模型差（2.22 / 2.19 vs 2.13 px），外参彼此相差约
1.3 mm 以内。平板和弯板两次单独解出的外参相差 4.7 mm，各自拿去解释另一次的数据都会差
约 0.2 px。共享外参、两次各自估计板位姿的联合解在两组数据上分别为 1.99 / 1.91 px，最差
情况最好，所以生产标定用的是这个联合解。

关节有可用手晃动的间隙，但它不是主要误差：从 10 个方向回到同一关节目标，板位姿散布
≤0.74 mm / 0.13°（约 1 px）。同一扫描打开 `approach_rad: 0.03`（每个位姿都从同一侧
接近）后，交叉验证 3.61 px，关闭时 3.51 px，没有改善，所以 Piper 配置保持关闭。延长
`settle_s` 也不解决间隙：相机抖动门限已经保证采集时板在画面里静止（中位 0.32 px）。

**覆盖位姿（2026-12-11，`coverage_count: 12`，倾斜 20°，关节偏离 ≤40°）**：先采 12 个板心落在
画面边角/边缘、含倾斜视角的位姿，再游走补到 35 个。结果明显变差：独立验证 3.17 px，外参漂移
17 mm / 2.3°，交叉验证 5.3 px（同一流程不加覆盖位姿时分别是 1.69 px、1.6 mm、2.1 px）。用生产
外参看，覆盖视角 7.2 px、游走视角 3.2 px；最差的覆盖视角正是 j1 转了 ±30–46° 的那几个
（10–12 px）。拟合畸变也没有改善交叉验证。所以误差来自随构型变化的运动学误差，不是画面
边缘的畸变；在 Piper 上扩大构型范围只会让固定外参更难拟合，配置保持 `coverage_count: 0`。

### 内参模型怎么选

`solve()` 会同时尝试三种内参，用交叉验证残差（`candidates.*.cv_rms_px`）挑最小的：

| `chosen_source` | 含义 |
|---|---|
| `factory` | 沿用基线内参（`intrinsics_path` 指向的已验证标定，未配置时为相机驱动值），不再优化 |
| `calibrated` | 重新优化 `fx,fy,cx,cy,k1,k2,p1,p2,k3` |
| `calibrated_k2` | 重新优化 `fx,fy,cx,cy,k1,k2`（`p1=p2=k3=0`） |

五参数模型要求角点覆盖到画面四边。腕部相机扫一块小板的位姿大多集中在画面中间，
这时 `k3` 会和焦距互相补偿：实测在该数据上 `fx` 偏了 2%、`k3` 解成 -1.05，手眼平移
被拽走 8 mm，而 held-out 反而更差。`calibrated_k2` 是这种情况下交叉验证胜出的模型。
所以看到 `chosen_source=calibrated` 且 `|k3|` 明显偏大时，应当把它当作内参覆盖不足的
信号，去补一轮覆盖整幅画面的内参标定，而不是直接采用。

`intrinsics_mode` 也可以显式指定 `factory` / `calibrated` / `calibrated_k2` 绕过自动选择。
弯板上应固定为 `factory`：弯曲和畸变会互相冒充，重拟合内参反而更差。

焦距本身靠图像数据定不准：UR5 上把 8 次运行约 270 张图合起来，fx 在 600–611 之间
预测误差完全一样（留一次运行交叉验证差 < 0.005 px）。它表现为约 3 mm 的深度偏差，
只能用外部真值（已知高度、实测距离）约束。

### 自动内参扫描（`kind: "intrinsics"` + `auto: true`）

手眼采集刻意把板保持在画面中间，而畸变只在角点到达画面边缘时才可观测。自动内参扫描
因此采用相反的走法：相机停在板心正上方，镜头**瞄向板心旁边的点**，让板滑向画面四边，
同时手臂只转腕不动肩，姿态始终可达。

```powershell
rtk task ur5e_intrinsics calibrate --yes
```

| 字段 | 说明 |
|---|---|
| `intrinsics_offsets` | 瞄准点相对板心的偏移。给标量列表则展开成方阵，给 `[dx, dy]` 对则逐项使用（画面 4:3，y 方向要更小，否则板会整块出画） |
| `intrinsics_distances` | 相机到板面的距离（m），多个距离有助于约束焦距 |
| `intrinsics_tilt_rad` | 每个站位的固定倾角，默认 0（正视采样对畸变最干净） |

需要一个已有的手眼外参（`aim_hint_path`）把板位换算到基座系，否则无法规划运动；
目前只支持眼在手上。拟合时同时尝试五参数与 `k1,k2` 两种畸变模型，由交叉验证选择；
每次运行写入 `<输出目录>/<时间戳>/`，包含 `intrinsics_views.json`（原始观测）与
`intrinsics.json`：`K`、`dist`、`cv_rms_px`、`corner_bbox`（角点实际覆盖范围）和
`fx_half_spread_pct`（两半数据各自解出的 fx 相对差）。

**看 `corner_bbox` 判断结果能不能用**：只有角点真正覆盖到画面四边，畸变才解得稳；
若 `fx_half_spread_pct` 超过 1–2%，说明覆盖仍然不足，应当加大偏移/距离再跑，不要把
这份内参写进生产标定。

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
- **双图案板的 ChArUco 半边一个角点都检不出**：画面里同时有另一张同字典的板
  （v2 和 v3 都用 `DICT_5X5_100` + `tag36h11`，ID 都从 0 起）。重复 ID 会让 ChArUco
  插值整块放弃，不报错，只是点数变少。标定区只放一张板，看报告时核对 `groups` 两组的点数。
- **在线报告残差偏高、`chosen_source` 是 `factory`**：检查 `intrinsics_path`。未配置时
  基线是相机驱动的内参，RealSense 报零畸变，这时残差会高 0.2–0.3 px。
- **标定前后板子被碰动**：联合多次运行时每次运行给板单独一个位姿即可；但单次运行
  中途板动了无法补救。弯木板放在桌上会跷，先用胶带或重物压稳。

## 目录

| 文件 | 职责 |
|---|---|
| `capture.py` | ChArUco/棋盘格检测、`CalibrationSession` 采集成对观测 |
| `tag_cluster.py` | 末端稀疏 AprilTag/ArUco 检测、联合手眼/标签布局求解、固定板观测 |
| `targets.py` | 按 `calibrate` 配置构建目标检测器与可选固定场景板检测器 |
| `hybrid.py` | 双图案板（ChArUco + AprilGrid）检测与合并 |
| `board_shape.py` | 板面形变模型（`quadratic` / `fold`）与规范固定 |
| `protocol.py` | 新帧聚合、机械臂与板双重停稳、报告保存 |
| `auto.py` | 自动扫描：位姿来源 → 安全筛选 → 运动 → 采集 |
| `intrinsics_auto.py` | 自动内参扫描：瞄向板旁，让板走到画面四边，再交叉验证选畸变模型 |
| `view_plan.py` | 固定 train/verify 位姿清单（FK + 工作空间约束） |
| `handeye.py` | Park-Martin AX=XB 求解 |
| `intrinsics.py` | Zhang 标定（可选 OpenCV 精修） |
| `identity.py` | 相机/板身份，防止换板后误用旧解 |
| `quality.py` | 独立验证、重投影叠图 |
| `store.py` | 标定 JSON 的读写与合并 |
| `options.py` | `CalibrateOptions` 字段定义 |
| `plan_cli.py` / `quality_cli.py` | 位姿规划与质量检查命令行 |

更细的分层与安全假设见 `docs/calibration_architecture.md`。
