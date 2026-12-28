"""One URDF of a station as it is installed: arm, gripper, TCP, control point and wrist cameras.

Clients planning, simulating or drawing the robot need the same geometry the station uses.
``build_robot_model`` joins the arm's and the gripper's URDFs (``RobotBackend.description``,
``GripperBackend.description``) and adds the configured frames as empty links. The root link
``world`` is the station's world, so forward kinematics of the ``control`` link at ``read().q``
equals ``read().T_world_control``. Mesh files get flat, unique names (several loaders drop
directories) and are fetched separately.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.collision import UrdfChain
from ..core.mathutils import invert_transform, matrix_to_euler, pose_to_matrix
from ..errors import NotSupported


@dataclass
class RobotModel:
    manifest: dict
    files: dict[str, Path] = field(default_factory=dict)


def _fixed(robot, name, parent, child, T) -> None:
    """Weld link ``child`` to ``parent`` at ``T``."""
    T = np.asarray(T, float)
    joint = ET.SubElement(robot, 'joint', name=name, type='fixed')
    ET.SubElement(joint, 'parent', link=parent)
    ET.SubElement(joint, 'child', link=child)
    ET.SubElement(joint, 'origin', xyz=' '.join(f'{v:.9g}' for v in T[:3, 3]),
                  rpy=' '.join(f'{v:.9g}' for v in matrix_to_euler(T[:3, :3], order='xyz')))


def _part(robot, urdf: Path, prefix: str, files: dict) -> str:
    """Append the links and joints of ``urdf``; returns its root link."""
    source = ET.parse(str(urdf)).getroot()
    for mesh in source.iter('mesh'):
        path = (urdf.parent / mesh.get('filename')).resolve()
        name = f'meshes/{prefix}_{path.parent.name}_{path.name}'
        files[name] = path
        mesh.set('filename', name)
    children = {joint.find('child').get('link') for joint in source.findall('joint')}
    links = [link.get('name') for link in source.findall('link')]
    robot.extend(element for element in source if element.tag in ('link', 'joint', 'material'))
    return next(name for name in links if name not in children)


def build_robot_model(station) -> RobotModel:
    """The station's combined URDF and the mesh files it names. Raises without an arm URDF."""
    arm = getattr(station.robot, 'inner', station.robot).description()
    if arm is None:
        raise NotSupported('no URDF is known for this robot (e.g. robot.options.urdf_path)')
    files: dict[str, Path] = {}
    robot = ET.Element('robot', name=station.options.robot_id or station.robot.spec.name)
    ET.SubElement(robot, 'link', name='world')
    root = _part(robot, Path(arm['urdf']), 'arm', files)
    # The arm's feedback refers to ``base_link``, which need not be the URDF's root.
    base = UrdfChain(arm['urdf'], base_link=root).link_poses(
        np.zeros(len(arm['joint_names'])))[arm['base_link']]
    _fixed(robot, 'world_to_robot', 'world', root, station.T_world_base @ invert_transform(base))

    gripper_joints = arm.get('gripper_joints', [])
    gripper = None if station.gripper is None else station.gripper.description()
    if gripper is not None:
        mounted = _part(robot, Path(gripper['urdf']), 'gripper', files)
        _fixed(robot, 'flange_to_gripper', arm['flange_link'], mounted, np.eye(4))
        gripper_joints = gripper['gripper_joints']

    links = {'tcp': (arm['flange_link'], pose_to_matrix(arm['tcp_offset'])),
             'control': ('tcp', station.T_tcp_control)}
    cameras = {}
    for name, calibration in station.calibrations.items():
        for parent, T in (('tcp', calibration.tcp_camera), (arm['base_link'], calibration.base_camera)):
            if T is not None:
                cameras[name] = f'{name}_optical'
                links[cameras[name]] = (parent, T)
    for link, (parent, T) in links.items():
        ET.SubElement(robot, 'link', name=link)
        _fixed(robot, f'{parent}_to_{link}', parent, link, T)
    ET.indent(robot)
    return RobotModel({
        'urdf': '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding='unicode') + '\n',
        'files': {name: {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                  for name, path in files.items()},
        'joint_names': list(arm['joint_names']),
        'gripper_joints': gripper_joints,
        'gripper_in_model': bool(gripper_joints),
        'frames': {'world': 'world', 'base': arm['base_link'], 'flange': arm['flange_link'], 'tcp': 'tcp',
                   'control': 'control', 'cameras': cameras},
    }, files)
