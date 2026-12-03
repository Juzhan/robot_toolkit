"""Joint-space planning with Drake's ``KinematicTrajectoryOptimization`` (lazy import).

``DrakeTrajectoryPlanner.plan(q_start, q_goal)`` has ``RRTConnectPlanner.plan``'s
contract: samples every ``dt`` from ``q_start`` to ``q_goal`` within ``limits``,
or ``PlanningFailed``. It needs a ``DrakeCollisionGuard``.

1. A B-spline from start to goal is optimized for path length subject to the joint
   limits, rest at both ends, and minimum-distance constraints at evenly spaced
   points: links stay ``margin_m + clearance_m`` from obstacles and ``self_margin_m``
   from each other, the same split the guard applies.
2. When that fails from a straight-line start, ``RRTConnectPlanner`` finds a
   collision-free path and the optimization restarts from it.
3. The optimized geometric path is timed by the toolkit's ``retime`` (the same
   velocity/acceleration/jerk limits as before) and every sample pair is checked
   by the guard. If anything fails, the RRT path is used instead, so optimization
   can improve a plan but never replace the guard's final word.

``last`` reports which of the two produced the plan.
"""

from __future__ import annotations

import time

import numpy as np

from .joint_planner import PlanningFailed, RRTConnectPlanner
from .trajectory import TrajectoryLimits, retime
from ..errors import SafetyViolation


class DrakeTrajectoryPlanner:
    def __init__(self, guard, lower, upper, *, clearance_m=0.01, limits=None, dt=0.01,
                 control_points=12, checks=30, seed=0, **rrt_options):
        self.guard = guard
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.clearance_m = float(clearance_m)
        self.limits = limits or TrajectoryLimits(velocity=1.0, acceleration=3.0, jerk=20.0)
        self.dt = float(dt)
        self.control_points, self.checks = int(control_points), int(checks)
        self.rrt = RRTConnectPlanner(guard, lower, upper, clearance_m=clearance_m, limits=self.limits,
                                     dt=dt, seed=seed, **rrt_options)
        self.last = {}
        self._problem = None

    def _setup(self):
        if self._problem is None:
            plant, obstacles, own = self.guard.plant_contexts()
            self._problem = plant, obstacles, own
        return self._problem

    def _optimize(self, path):
        """An optimized geometric path (dense joint rows) through ``path``'s ends, or None."""
        from pydrake.multibody.inverse_kinematics import MinimumDistanceLowerBoundConstraint
        from pydrake.planning import KinematicTrajectoryOptimization
        from pydrake.solvers import Solve
        from pydrake.trajectories import BsplineTrajectory

        plant, (_, obstacle_context), own = self._setup()
        index, base = self.guard.joint_index, self.guard.fixed_positions
        count = plant.num_positions()

        def full(q):
            row = base.copy()
            row[index] = q
            return row

        lower, upper = base.copy(), base.copy()
        lower[index], upper[index] = self.lower, self.upper
        problem = KinematicTrajectoryOptimization(count, self.control_points, 4)
        program = problem.get_mutable_prog()
        # Squared control-point steps: a smooth stand-in for path length. The exact length
        # is not differentiable where rest constraints make neighbouring points coincide.
        points = problem.control_points()
        size = len(index)
        difference = 2. * np.block([[np.eye(size), -np.eye(size)], [-np.eye(size), np.eye(size)]])
        for i in range(self.control_points - 1):
            # |p[i+1] - p[i]|^2 over the guarded joints, as 0.5 x^T Q x with x = [p[i], p[i+1]].
            program.AddQuadraticCost(difference, np.zeros(2 * size),
                                     np.r_[points[index, i], points[index, i + 1]], is_convex=True)
        problem.AddPositionBounds(lower, upper)
        problem.AddDurationConstraint(1., 1.)        # only the geometric path is used
        start, goal = full(path[0]), full(path[-1])
        problem.AddPathPositionConstraint(start, start, 0.)
        problem.AddPathPositionConstraint(goal, goal, 1.)
        zero = np.zeros(count)
        problem.AddPathVelocityConstraint(zero, zero, 0.)
        problem.AddPathVelocityConstraint(zero, zero, 1.)
        constraints = [MinimumDistanceLowerBoundConstraint(
            plant, self.guard.margin_m + self.clearance_m, obstacle_context, None, 0.05)]
        if own is not None:
            constraints.append(MinimumDistanceLowerBoundConstraint(
                plant, self.guard.self_margin_m, own[1], None, 0.02))
        for s in np.linspace(0., 1., self.checks):
            for constraint in constraints:
                problem.AddPathPositionConstraint(constraint, s)
        path = np.asarray(path, float)
        progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        progress = progress / progress[-1] if progress[-1] > 0 else np.linspace(0., 1., len(path))
        knots = np.linspace(0., 1., self.control_points)
        guess = np.tile(base[:, None], (1, self.control_points))
        guess[index] = np.array([np.interp(knots, progress, path[:, j]) for j in range(len(index))])
        problem.SetInitialGuess(BsplineTrajectory(problem.basis(),
                                                  [guess[:, i:i + 1] for i in range(self.control_points)]))
        result = Solve(program)
        if not result.is_success():
            return None
        trajectory = problem.ReconstructTrajectory(result)
        times = np.linspace(trajectory.start_time(), trajectory.end_time(), 200)
        rows = np.array([trajectory.value(t)[index, 0] for t in times])
        rows[0], rows[-1] = path[0], path[-1]
        return rows

    def _timed(self, rows):
        """``rows`` timed at ``dt`` and checked, or None when a sample or limit fails."""
        samples = retime(rows, self.dt, self.limits)
        if np.any(samples < self.lower - 1e-6) or np.any(samples > self.upper + 1e-6):
            return None
        try:
            for a, b in zip(samples[:-1], samples[1:]):
                self.guard.check_path(a, b)
        except SafetyViolation:
            return None
        return samples

    def plan(self, q_start, q_goal, extra_obstacles=(), checks=()):
        started = time.perf_counter()
        q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
        if extra_obstacles:
            raise PlanningFailed('the Drake planner does not take extra obstacles')
        # The same admission as the RRT planner: valid start, goal clear of the band.
        self.guard.check_position(q_start)
        band = self.guard.margin_m + self.clearance_m
        distance, link, obstacle = self.guard.clearance(q_goal, self.clearance_m)
        if distance < band:
            raise PlanningFailed('at the goal ' + self.guard.describe_clearance(
                distance, link, obstacle, self.clearance_m))
        if np.any(q_goal < self.lower) or np.any(q_goal > self.upper):
            raise PlanningFailed('goal outside joint limits')
        attempts, fallback = [np.stack([q_start, q_goal])], None
        for attempt in range(2):
            if attempt == 1:
                fallback = self.rrt.plan(q_start, q_goal, checks=checks)
                attempts.append(fallback[::max(1, len(fallback) // 40)].tolist() + [q_goal])
            rows = self._optimize(attempts[-1])
            samples = None if rows is None else self._timed(rows)
            if samples is not None and all(check(samples) is None for check in checks):
                self.last = {'planner': 'drake', 'initial': 'straight' if attempt == 0 else 'rrt',
                             'samples': len(samples), 'seconds': round(len(samples) * self.dt, 3),
                             'plan_time_s': round(time.perf_counter() - started, 3)}
                return samples
        self.last = {**self.rrt.last, 'planner': 'rrt',
                     'plan_time_s': round(time.perf_counter() - started, 3)}
        return fallback


def make_joint_planner(guard, lower, upper, **options):
    """``DrakeTrajectoryPlanner`` for a guard with Drake contexts, else ``RRTConnectPlanner``."""
    if callable(getattr(guard, 'plant_contexts', None)):
        return DrakeTrajectoryPlanner(guard, lower, upper, **options)
    return RRTConnectPlanner(guard, lower, upper, **options)
