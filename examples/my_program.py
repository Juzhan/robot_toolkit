"""写自己的程序：通过工作站（station）读状态、看图、动机械臂、跑自己的控制循环。

先启动工作站（真机加 --execute 才能动；没有硬件用 --mock）：

    rtk serve ur5e_agent --mock --execute          # 或真机：rtk serve ur5e_agent --execute

然后运行本文件（默认只读；加 --yes 才会动）：

    python examples/my_program.py                  # 只读：状态、相机、像素换算世界坐标
    python examples/my_program.py --yes            # 再做：小幅移动、夹爪、30 Hz 摆动末端关节

本文件只用 StationClient，它是单文件（agent/station_client.py），可以复制到任何项目里。
所有运动都由工作站规划并检查（限位、碰撞、地面、工作空间）；被拒绝时抛 StationError，
机械臂不会动。改成你自己的逻辑时，保留这个结构即可。
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from robot_toolkit.agent.station_client import StationClient, StationError


def show_state(station):
    state = station.read()
    xyz = np.asarray(state['T_world_control'])[:3, 3]
    print('关节角 (rad):', np.round(state['q'], 3).tolist())
    print('控制点位置 (m):', np.round(xyz, 3).tolist(), ' 夹爪开口 (m):', state.get('gripper_width'))
    return state


def look(station):
    """拍一张图，并把图像中心的像素换算成世界坐标（需要深度和标定）。"""
    frames = station.capture()
    for name, frame in frames.items():
        rgb = frame['rgb']
        print(f'相机 {name}: 图像 {rgb.shape}, 有深度={frame.get("depth_m") is not None}')
        if frame.get('depth_m') is None or frame.get('T_world_optical') is None:
            continue
        h, w = rgb.shape[:2]
        point = station.pixel_to_world(frame, (w // 2, h // 2))
        print(f'  图像中心对应的世界坐标 (m): {None if point is None else np.round(point, 3).tolist()}')
        # 在这里放你自己的视觉算法：rgb 是 HxWx3 uint8（RGB），depth_m 是米，K 是内参。
    return frames


def move_a_little(station):
    """先检查再动：上抬 2 cm 再回来；做不到时改成关节空间小动作；最后开合夹爪。"""
    start = np.asarray(station.read()['T_world_control'], float)
    up = start.copy()
    up[2, 3] += 0.02
    check = station.reachable([up], line=True)[0]          # 只检查，不动
    print('上抬 2 cm 是否可行:', check['ok'], check.get('why', ''))
    if check['ok']:
        print('move_line ->', station.move_line(up)['outcome'])
        print('move_line ->', station.move_line(start)['outcome'])
    else:
        # 例如 mock 机器人没有运动学模型；关节空间运动不需要逆解。
        q = np.asarray(station.read()['q'], float)
        turned = q.copy()
        turned[-1] += 0.1                                     # 末端关节转 0.1 rad
        print('move_joints ->', station.move_joints(turned)['outcome'])
        print('move_joints ->', station.move_joints(q)['outcome'])
    station.gripper(0.0)                                      # 0 = 闭合
    station.gripper(1.0)                                      # 1 = 全开


def my_control_loop(station, seconds=3.0, rate_hz=30.0, amplitude_rad=0.1):
    """自己的实时循环：每个周期算一个目标，工作站负责平滑、限速和安全检查。

    这里让末端关节做正弦摆动。换成你的算法（策略网络、视觉跟踪……）时，
    只需在循环里算出关节目标交给 servo_target。

    要按位姿控制，就先用 station.solve(T_world_control, seed=q) 换算成关节角再发：
    UR 在伺服流运行时不能求逆解（控制器会卡住），所以 servo_target 只接受关节角。
    """
    center = np.asarray(station.read()['q'], float)
    station.servo_start(rate_hz=100.0)
    try:
        began = time.perf_counter()
        reply = {}
        while (now := time.perf_counter() - began) < seconds:
            target = center.copy()
            target[-1] += amplitude_rad * math.sin(2 * math.pi * now / seconds)
            reply = station.servo_target(joints=target)
            time.sleep(max(0.0, 1.0 / rate_hz - (time.perf_counter() - began - now)))
        print('摆动结束，跟踪误差 (rad):', round(float(reply.get('tracking_rad', 0.0)), 4))
    finally:
        station.servo_stop()                                  # 无论如何都要停流


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', default='http://127.0.0.1:8770')
    parser.add_argument('--yes', action='store_true', help='允许机械臂运动')
    args = parser.parse_args()

    station = StationClient(args.url)
    info = station.describe()
    print('机器人:', info.get('robot'), f"({info.get('robot_id')})", '| 允许运动:', info.get('execute'),
          '| 关节:', info.get('joint_names'))
    show_state(station)
    look(station)
    if not args.yes:
        print('只读模式结束；加 --yes 会做小幅运动和末端关节摆动。')
        return
    try:
        move_a_little(station)
        my_control_loop(station)
    except StationError as exc:                               # 被安全检查拒绝：机械臂没动
        print(f'工作站拒绝了指令（{exc.kind}）：{exc}')
    show_state(station)


if __name__ == '__main__':
    main()
