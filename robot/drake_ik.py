"""Host-side IK on Drake (``pip install drake``, lazy import), the CPU alternative to ``RobokitIK``.

``DrakeIK.solve(pose, seed)`` has ``RobokitIK``'s contract: ``pose`` is the target
link's ``[x, y, z, rx, ry, rz]`` (metres, rotation vector) in the base frame; the
result is the joint vector in ``joint_names`` order, or ``[]`` when no solution
meets the position/rotation tolerances.

Each solve is a small nonlinear program over the URDF's joint limits: the target
link pose within the tolerances, staying as close to the seed as possible, so
consecutive targets keep one IK branch. The seed is tried first; when it fails,
a few deterministic restarts inside the limits are tried and the solution
closest to the seed wins. Collisions are not part of IK: the collision guard
checks every planned path separately.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..core.mathutils import rotvec_to_matrix


class DrakeIK:
    def __init__(self, urdf_path, target_link_name: str = 'link6', joint_names=None,
                 position_tolerance: float = 0.005, rotation_tolerance: float = 0.05,
                 restarts: int = 8, fixed_joints=None, base_link: str = 'base_link', seed: int = 0):
        self.urdf_path = str(Path(urdf_path).expanduser())
        self.target_link_name = target_link_name
        self.joint_names = None if joint_names is None else tuple(joint_names)
        self.position_tolerance = float(position_tolerance)
        self.rotation_tolerance = float(rotation_tolerance)
        self.restarts = int(restarts)
        self.fixed_joints = dict(fixed_joints or {})
        self.base_link = base_link
        self._rng_seed = int(seed)
        self._plant = None
        self._lock = threading.Lock()

    def _load(self):
        if self._plant is not None:
            return
        from pydrake.multibody.parsing import Parser
        from pydrake.multibody.plant import MultibodyPlant

        from ..core.drake_collision import drake_urdf

        plant = MultibodyPlant(0.0)
        model = Parser(plant).AddModels(str(drake_urdf(self.urdf_path)))[0]
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(self.base_link, model))
        plant.Finalize()
        names = [plant.get_joint(j).name() for j in plant.GetJointIndices(model)
                 if plant.get_joint(j).num_positions() == 1]
        actuated = [n for n in names if plant.GetJointByName(n, model).type_name()
                    in ('revolute', 'continuous')]
        chosen = list(self.joint_names or actuated)
        missing = [n for n in chosen if n not in names]
        if missing:
            raise ValueError(f'joint_names not in URDF: {missing}; joints are {names}')
        self._frame = plant.GetFrameByName(self.target_link_name, model)
        self._index = np.array([plant.GetJointByName(n, model).position_start() for n in chosen])
        self._lower = plant.GetPositionLowerLimits()
        self._upper = plant.GetPositionUpperLimits()
        self._default = np.clip(np.zeros(plant.num_positions()), self._lower, self._upper)
        for name, value in self.fixed_joints.items():
            self._default[plant.GetJointByName(name, model).position_start()] = float(value)
        self._context = plant.CreateDefaultContext()
        self._plant = plant
        self.joint_names = tuple(chosen)

    @property
    def actuated_names(self):
        self._load()
        return self.joint_names

    def warmup(self, pose, seed=None) -> bool:
        try:
            self.solve(pose, seed=seed)
            return True
        except Exception:
            return False

    def _solve_from(self, start, position, rotation, anchor):
        from pydrake.math import RotationMatrix
        from pydrake.multibody.inverse_kinematics import InverseKinematics
        from pydrake.solvers import Solve

        ik = InverseKinematics(self._plant, self._context)
        q = ik.q()
        slack = self.position_tolerance / np.sqrt(3) * 0.9
        ik.AddPositionConstraint(self._frame, np.zeros(3), self._plant.world_frame(),
                                 position - slack, position + slack)
        ik.AddOrientationConstraint(self._plant.world_frame(), RotationMatrix(rotation), self._frame,
                                    RotationMatrix(), self.rotation_tolerance * 0.9)
        program = ik.get_mutable_prog()
        fixed = np.setdiff1d(np.arange(len(start)), self._index)
        if len(fixed):
            program.AddBoundingBoxConstraint(self._default[fixed], self._default[fixed], q[fixed])
        weights = np.zeros(len(start))
        weights[self._index] = 1.0
        program.AddQuadraticErrorCost(np.diag(weights), anchor, q)
        program.SetInitialGuess(q, start)
        result = Solve(program)
        return result.GetSolution(q) if result.is_success() else None

    def _error(self, full, position, rotation):
        self._plant.SetPositions(self._context, full)
        pose = self._plant.CalcRelativeTransform(self._context, self._plant.world_frame(), self._frame)
        delta = rotation.T @ pose.rotation().matrix()
        angle = float(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1., 1.)))
        return float(np.linalg.norm(pose.translation() - position)), angle

    def solve(self, pose, seed=None):
        """Joint angles for a target-link pose (nearest the seed), or ``[]`` if IK fails."""
        self._load()
        pose = np.asarray(pose, dtype=float).reshape(6)
        position, rotation = pose[:3], rotvec_to_matrix(pose[3:])
        anchor = self._default.copy()
        if seed is not None:
            seed = np.asarray(seed, dtype=float).reshape(-1)
            if seed.size == len(self._index):
                anchor[self._index] = seed
            elif seed.size == len(anchor):
                anchor = seed.copy()
            else:
                raise ValueError(f'seed has {seed.size} joints, expected {len(self._index)} '
                                 f'or {len(anchor)}')
        anchor = np.clip(anchor, self._lower, self._upper)
        rng = np.random.default_rng(self._rng_seed)
        best = None
        with self._lock:
            starts = [anchor] + [np.where(np.isin(np.arange(len(anchor)), self._index),
                                          rng.uniform(self._lower, self._upper), anchor)
                                 for _ in range(self.restarts)]
            for start in starts:
                full = self._solve_from(start, position, rotation, anchor)
                if full is None:
                    continue
                position_error, rotation_error = self._error(full, position, rotation)
                if position_error > self.position_tolerance or rotation_error > self.rotation_tolerance:
                    continue
                distance = float(np.linalg.norm(full[self._index] - anchor[self._index]))
                if best is None or distance < best[0]:
                    best = (distance, full)
                if start is anchor:
                    break           # the seed's own branch: no restart can be closer in practice
        return [] if best is None else best[1][self._index].astype(float)

    def __repr__(self) -> str:
        return f'DrakeIK(urdf={self.urdf_path!r}, target={self.target_link_name!r})'
