"""Collision checking on the URDF's own meshes with Drake (``pip install drake``, lazy import).

``DrakeCollisionGuard`` has the ``JointPathGuard`` interface of the sphere backend
(``clearances`` / ``clearance`` / ``check_position`` / ``check_path`` /
``safe_fraction``), so the station planner, ``SafeRobot`` and the servo brake use it
unchanged. Each link collides as the convex hull of its URDF collision mesh, so a new
robot needs only its URDF; no sphere model is fitted or maintained.

* Obstacles (``Plane``/``Box``/``Sphere`` of ``core.collision``) become world geometry;
  a plane is a large box whose top face is the plane. Clearance is measured against
  ``margin_m``; ``ignore_links`` (global and per obstacle) skip link/obstacle pairs.
* ``self_collision`` checks link pairs against each other with their own
  ``margin_m``. Pairs that never matter are skipped like a MoveIt SRDF: Drake already
  ignores bodies joined by a joint, and a sampling pass skips pairs that touch at the
  joint-range midpoint or in almost every configuration (e.g. two gripper fingers);
  ``ignore_pairs`` adds explicit ones.
* Joints outside the guarded vector (gripper fingers) stay at ``fixed_joints``.
* ``attached`` boxes ride on a link (a wrist camera, a bracket): ``{link, center, size,
  rpy}`` in the link frame, or ``{link, camera_calibration, camera, size}`` placing a
  camera body from a hand-eye calibration (camera frame in the link frame, ``tcp_camera``)
  so a recalibration moves it too. They collide like the link they are mounted on.

STL meshes, which Drake cannot read, are converted once into an OBJ cache. Depth
obstacles (``set_dynamic``) are not supported by this backend and raise instead of
being ignored.
"""

from __future__ import annotations

import hashlib
import json
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .collision import Box, JointPathGuard, Plane, Sphere, obstacle_from_dict
from ..errors import ConfigurationError, SafetyViolation

_PLANE_BOX_M = 20.0        # a plane obstacle is a box this large below the plane
_CACHE = Path.home() / '.cache' / 'robot_toolkit' / 'drake'


def _read_stl(path: Path) -> np.ndarray:
    """Triangle vertices (N, 3, 3) of a binary or ASCII STL file."""
    data = path.read_bytes()
    if len(data) >= 84:
        count = int(np.frombuffer(data, '<u4', 1, 80)[0])
        if len(data) == 84 + 50 * count:
            record = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attr', '<u2')])
            return np.frombuffer(data, record, count, 84)['vertices'].astype(float)
    words = data.decode('ascii', errors='replace').split()
    points = np.array([[float(words[i + 1]), float(words[i + 2]), float(words[i + 3])]
                       for i in range(len(words) - 3) if words[i] == 'vertex'])
    if not len(points) or len(points) % 3:
        raise ConfigurationError(f'cannot read STL mesh {path}')
    return points.reshape(-1, 3, 3)


def _write_obj(triangles: np.ndarray, path: Path) -> None:
    vertices, faces = np.unique(np.round(triangles.reshape(-1, 3), 7), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3) + 1
    lines = [f'v {x:.7g} {y:.7g} {z:.7g}' for x, y, z in vertices]
    lines += [f'f {a} {b} {c}' for a, b, c in faces]
    path.write_text('\n'.join(lines) + '\n')


def drake_urdf(urdf_path) -> Path:
    """A copy of ``urdf_path`` Drake can parse: absolute mesh paths, STL as OBJ, no visuals.

    The copy and converted meshes live in a cache keyed by the URDF and mesh contents.
    """
    urdf_path = Path(urdf_path).resolve()
    root = ET.parse(str(urdf_path)).getroot()
    meshes = []
    for link in root.findall('link'):
        for visual in link.findall('visual'):
            link.remove(visual)
        for mesh in link.iter('mesh'):
            filename = mesh.get('filename', '')
            if '://' in filename:
                raise ConfigurationError(f'URDF mesh {filename!r}: use a path relative to the URDF')
            meshes.append((mesh, (urdf_path.parent / filename).resolve()))
    digest = hashlib.sha256(urdf_path.read_bytes())
    for _, path in meshes:
        digest.update(str(path).encode()), digest.update(path.read_bytes())
    directory = _CACHE / digest.hexdigest()[:16]
    target = directory / urdf_path.name
    if target.exists():
        return target
    directory.mkdir(parents=True, exist_ok=True)
    for mesh, path in meshes:
        if path.suffix.lower() == '.stl':
            converted = directory / (path.stem + '.obj')
            if not converted.exists():
                _write_obj(_read_stl(path), converted)
            path = converted
        mesh.set('filename', str(path))
    partial = target.with_suffix('.partial')
    partial.write_text(ET.tostring(root, encoding='unicode'))
    partial.replace(target)
    return target


def _find(path, base_dir=None) -> Path:
    """A config path: absolute, under the working directory, ``base_dir`` or the workspace."""
    path = Path(path)
    for candidate in (path, Path(base_dir or '.') / path, Path(__file__).resolve().parents[2] / path):
        if candidate.exists():
            return candidate
    raise ConfigurationError(f'file not found: {path}')


def attached_box(item, base_dir=None):
    """``(link, 4x4 pose in the link frame, size)`` of one ``attached`` entry.

    A camera entry places a box of ``size`` (default a RealSense D435 body, widened
    to cover either mounting direction) just behind the optical centre, oriented with
    the calibrated camera frame.
    """
    from ..core.mathutils import euler_to_matrix

    if not isinstance(item, dict) or 'link' not in item:
        raise ConfigurationError('attached entries need a link')
    if 'camera_calibration' in item:
        if set(item) - {'link', 'camera_calibration', 'camera', 'size', 'note'}:
            raise ConfigurationError('camera attachments take link, camera_calibration, camera, size')
        data = json.loads(_find(item['camera_calibration'], base_dir).read_text())
        camera = data.get('cameras', {}).get(item.get('camera', ''))
        if not camera or camera.get('tcp_camera') is None:
            raise ConfigurationError(f'no hand-eye calibration for camera {item.get("camera")!r}')
        link_camera = np.asarray(camera['tcp_camera'], float)
        pose = link_camera.copy()
        pose[:3, 3] = link_camera[:3, :3] @ [0., 0., -0.0125] + link_camera[:3, 3]
        size = item.get('size', [0.14, 0.035, 0.03])
    else:
        if set(item) - {'link', 'center', 'size', 'rpy', 'note'}:
            raise ConfigurationError('attached boxes take link, center, size, rpy')
        pose = np.eye(4)
        pose[:3, :3] = euler_to_matrix(item.get('rpy', (0., 0., 0.)), order='xyz')
        pose[:3, 3] = item['center']
        size = item['size']
    size = [float(v) for v in size]
    if len(size) != 3 or min(size) <= 0:
        raise ConfigurationError('attached box size must be three positive lengths')
    return item['link'], pose, size


class DrakeCollisionGuard(JointPathGuard):
    """Link meshes (convex hulls) against obstacles and, optionally, against each other."""

    def __init__(self, urdf, obstacles=(), margin_m=0.02, step_rad=0.01,
                 ignore_links=('base_link',), self_collision=None, joint_names=None,
                 fixed_joints=None, joint_limits=None, base_link='base_link',
                 samples=2000, seed=0, attached=()):
        """``self_collision``: ``None`` or ``{'margin_m': m, 'ignore_pairs': [[a, b], ...]}``.

        ``joint_names`` orders the guarded joint vector (default: the URDF's revolute
        and continuous joints); ``joint_limits`` = (lower, upper) bound the sampling
        that classifies self-collision pairs (default: the URDF limits).
        """
        if not np.isfinite(margin_m) or margin_m < 0 or not step_rad > 0:
            raise ValueError('invalid collision margin or sampling step')
        from pydrake.geometry import (Box as DrakeBox, CollisionFilterDeclaration, GeometrySet,
                                      Sphere as DrakeSphere)
        from pydrake.math import RigidTransform, RotationMatrix
        from pydrake.multibody.parsing import Parser
        from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, CoulombFriction
        from pydrake.systems.framework import DiagramBuilder

        self.margin_m, self.step_rad = float(margin_m), float(step_rad)
        self.obstacles = list(obstacles)
        self.ignore_links = set(ignore_links)
        self.dynamic = []
        self.robot = None                  # no sphere model: sphere-only planners need CollisionGuard
        self.urdf_path = Path(urdf)
        self._lock = threading.Lock()

        builder = DiagramBuilder()
        plant, scene = AddMultibodyPlantSceneGraph(builder, 0.0)
        model = Parser(plant).AddModels(str(drake_urdf(urdf)))[0]
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(base_link, model))
        friction = CoulombFriction(0.5, 0.5)
        obstacle_ids = {}
        for index, obstacle in enumerate(self.obstacles):
            if isinstance(obstacle, Plane):
                normal = obstacle.normal
                rotation = RotationMatrix.MakeFromOneVector(normal, 2)
                center = obstacle.point - normal * _PLANE_BOX_M / 2
                shape = DrakeBox(_PLANE_BOX_M, _PLANE_BOX_M, _PLANE_BOX_M)
                pose = RigidTransform(rotation, center)
            elif isinstance(obstacle, Box):
                shape = DrakeBox(*(2 * obstacle.half))
                pose = RigidTransform(RotationMatrix(obstacle.rotation), obstacle.center)
            elif isinstance(obstacle, Sphere):
                shape, pose = DrakeSphere(obstacle.radius), RigidTransform(obstacle.center)
            else:
                raise ConfigurationError(f'the Drake backend does not support {type(obstacle).__name__}')
            gid = plant.RegisterCollisionGeometry(plant.world_body(), pose, shape,
                                                  f'obstacle_{index}_{obstacle.name}', friction)
            obstacle_ids[gid] = obstacle
        attached_ids = {}
        for index, (link, pose, size) in enumerate(attached):
            body = plant.GetBodyByName(link, model)
            gid = plant.RegisterCollisionGeometry(
                body, RigidTransform(RotationMatrix(np.asarray(pose)[:3, :3]), np.asarray(pose)[:3, 3]),
                DrakeBox(*size), f'attached_{index}_{link}', friction)
            attached_ids[gid] = link
        plant.Finalize()
        self._plant, self._diagram = plant, builder.Build()
        self._context = self._diagram.CreateDefaultContext()
        self._plant_context = plant.GetMyMutableContextFromRoot(self._context)
        self._scene_context = scene.GetMyMutableContextFromRoot(self._context)
        self._query = scene.get_query_output_port()
        inspector = scene.model_inspector()

        if joint_names is None:
            joint_names = [plant.get_joint(j).name() for j in plant.GetJointIndices(model)
                           if plant.get_joint(j).type_name() in ('revolute', 'continuous')]
        self.joint_names = list(joint_names)
        self._index = np.array([plant.GetJointByName(name, model).position_start()
                                for name in self.joint_names])
        self._positions = plant.GetPositions(self._plant_context).copy()
        for name, value in (fixed_joints or {}).items():
            self._positions[plant.GetJointByName(name, model).position_start()] = float(value)

        bodies = {}
        for j in plant.GetBodyIndices(model):
            body = plant.get_body(j)
            geometries = plant.GetCollisionGeometriesForBody(body)
            if geometries:
                bodies[body.name()] = geometries
        unknown = (self.ignore_links | {link for o in self.obstacles for link in o.ignore_links}) - set(bodies)
        if unknown - {'base_link'}:
            raise ConfigurationError(f'ignore_links name links without collision geometry: {sorted(unknown)}')
        # Bodies decide which pairs are filtered; labels name an attachment in messages.
        self._body_of = {gid: name for name, geometries in bodies.items() for gid in geometries}
        self._link_of = {**self._body_of,
                         **{gid: f'{link} attachment' for gid, link in attached_ids.items()}}
        self._obstacle_of = obstacle_ids
        manager = scene.collision_filter_manager(self._scene_context)
        world = GeometrySet(list(obstacle_ids))
        if len(obstacle_ids) > 1:
            manager.Apply(CollisionFilterDeclaration().ExcludeWithin(world))
        for gid, obstacle in obstacle_ids.items():
            skipped = [g for link in self.ignore_links | obstacle.ignore_links for g in bodies.get(link, [])]
            if skipped:
                manager.Apply(CollisionFilterDeclaration().ExcludeBetween(GeometrySet([gid]),
                                                                          GeometrySet(skipped)))

        self._self_margin = None
        self.checks_self_collision = self_collision is not None
        self.ignored_pairs = []
        robot_geometries = GeometrySet([g for geometries in bodies.values() for g in geometries])
        if self_collision is None:
            manager.Apply(CollisionFilterDeclaration().ExcludeWithin(robot_geometries))
        else:
            margin = float(self_collision.get('margin_m', 0.))
            if not np.isfinite(margin) or margin < 0:
                raise ValueError('invalid self-collision margin')
            self._self_margin = self.self_margin_m = margin
            # Pairs are classified per geometry group: a link's own meshes, or one of its
            # attachments, so a camera always near a link cannot hide that link's other pairs.
            groups = {}
            for gid, label in self._link_of.items():
                groups.setdefault(label, []).append(gid)
            body = {label: self._body_of[gids[0]] for label, gids in groups.items()}
            named = {tuple(sorted(pair)) for pair in self_collision.get('ignore_pairs', [])}
            if not all(a in bodies and b in bodies for a, b in named):
                raise ConfigurationError('ignore_pairs name links without collision geometry')
            if joint_limits is None:
                joints = [plant.GetJointByName(name, model) for name in self.joint_names]
                joint_limits = ([j.position_lower_limits()[0] for j in joints],
                                [j.position_upper_limits()[0] for j in joints])
            welded = self._welded_neighbours(plant, model, set(bodies))
            pairs = self._always_touching(joint_limits, margin, samples, seed)
            labels = sorted(groups)
            for i, a in enumerate(labels):
                for b in labels[i + 1:]:
                    bodies_ab = tuple(sorted((body[a], body[b])))
                    if body[a] == body[b] or bodies_ab in welded or bodies_ab in named:
                        pairs.add((a, b))
            for a, b in sorted(pairs):
                manager.Apply(CollisionFilterDeclaration().ExcludeBetween(
                    GeometrySet(groups[a]), GeometrySet(groups[b])))
            self.ignored_pairs = sorted(pairs)
        self._inspector = inspector
        self._scene = scene
        self._cap = self.margin_m + 0.25 + max(0., (self._self_margin or 0.) - self.margin_m)

    def plant_contexts(self):
        """``(plant, obstacles_context, self_context)`` for Drake optimization constraints.

        Both are copies of the guard's own context, keeping its collision filters: the
        first checks links against obstacles only, the second links against each other
        only (``None`` without self_collision), so a constraint can bound each kind by
        its own margin. The copies are the caller's; the guard's context is untouched.
        """
        from pydrake.geometry import CollisionFilterDeclaration, GeometrySet

        robot, world = GeometrySet(list(self._link_of)), GeometrySet(list(self._obstacle_of))
        result = []
        for keep in ('obstacles', 'self'):
            if keep == 'self' and self._self_margin is None:
                result.append(None)
                continue
            with self._lock:
                context = self._context.Clone()
            manager = self._scene.collision_filter_manager(self._scene.GetMyMutableContextFromRoot(context))
            manager.Apply(CollisionFilterDeclaration().ExcludeWithin(robot) if keep == 'obstacles'
                          else CollisionFilterDeclaration().ExcludeBetween(robot, world))
            result.append((context, self._plant.GetMyMutableContextFromRoot(context)))
        return self._plant, result[0], result[1]

    @property
    def joint_index(self):
        """Positions of the guarded joints in the plant's position vector."""
        return self._index.copy()

    @property
    def fixed_positions(self):
        """The plant position vector with every unguarded joint at its fixed value."""
        return self._positions.copy()

    @classmethod
    def from_config(cls, config, base_dir=None, joint_limits=None):
        """``backend: drake`` collision settings (see the module docstring for the keys)."""
        allowed = {'backend', 'note', 'urdf', 'obstacles', 'margin_m', 'step_rad', 'ignore_links',
                   'self_collision', 'joint_names', 'fixed_joints', 'base_link', 'attached'}
        extra = set(config) - allowed
        if extra:
            raise ConfigurationError(f'the Drake collision backend does not accept {sorted(extra)}')
        self_collision = config.get('self_collision')
        if self_collision is not None and (not isinstance(self_collision, dict)
                                           or set(self_collision) - {'margin_m', 'ignore_pairs'}):
            raise ConfigurationError('self_collision accepts {"margin_m": m, "ignore_pairs": [[a, b]]}')
        package = Path(__file__).resolve().parents[1]
        urdf = Path(config.get('urdf') or package / 'assets/piperx_assets/assets/piper_x.urdf')
        if not urdf.is_absolute() and not urdf.exists():
            urdf = Path(base_dir or '.') / urdf
        return cls(urdf, [obstacle_from_dict(o) for o in config.get('obstacles', [])],
                   float(config.get('margin_m', 0.02)), float(config.get('step_rad', 0.01)),
                   config.get('ignore_links', ['base_link']), self_collision,
                   config.get('joint_names'), config.get('fixed_joints'), joint_limits,
                   config.get('base_link', 'base_link'),
                   attached=[attached_box(item, base_dir) for item in config.get('attached', [])])

    def set_dynamic(self, obstacles):
        if list(obstacles):
            raise SafetyViolation('the Drake collision backend does not take depth obstacles')
        self.dynamic = []

    # -------------------------------------------------------------- queries
    def _pairs(self, q, max_distance):
        if self.dynamic:
            raise SafetyViolation('the Drake collision backend does not take depth obstacles')
        q = np.asarray(q, float)
        if q.shape != (len(self._index),) or not np.isfinite(q).all():
            raise SafetyViolation('invalid joint vector for collision checking')
        positions = self._positions.copy()
        positions[self._index] = q
        self._plant.SetPositions(self._plant_context, positions)
        query = self._query.Eval(self._scene_context)
        return query.ComputeSignedDistancePairwiseClosestPoints(max_distance)

    def _effective(self, pair, buffer_m=0.):
        """(distance against ``margin_m``, link, obstacle label) of one signed-distance pair."""
        a, b = pair.id_A, pair.id_B
        if a in self._obstacle_of or b in self._obstacle_of:
            obstacle, link = (self._obstacle_of[a], self._link_of[b]) if a in self._obstacle_of \
                else (self._obstacle_of[b], self._link_of[a])
            return float(pair.distance), link, obstacle.name
        # Self pairs keep their own margin; shifting them keeps one threshold for both kinds.
        distance = float(pair.distance) - self._self_margin + self.margin_m + buffer_m
        return distance, self._link_of[a], f'itself ({self._link_of[b]})'

    @staticmethod
    def _welded_neighbours(plant, model, links):
        """Link pairs that are one rigid body or one joint apart once fixed joints are merged.

        Drake skips a body and its direct parent only; a link welded to that parent (a
        gripper base on the last link) still faces the parent's parent, as in an SRDF.
        """
        parent, rigid = {}, {}
        for index in plant.GetJointIndices(model):
            joint = plant.get_joint(index)
            child, above = joint.child_body().name(), joint.parent_body().name()
            parent[child] = above
            if joint.type_name() == 'weld':
                rigid[child] = above

        def body(link):
            while link in rigid:
                link = rigid[link]
            return link

        names = sorted(links)
        pairs = set()
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                group_a, group_b = body(a), body(b)
                up_a = parent.get(group_a)
                up_b = parent.get(group_b)
                if (group_a == group_b or up_a is not None and body(up_a) == group_b
                        or up_b is not None and body(up_b) == group_a):
                    pairs.add((a, b))
        return pairs

    def _always_touching(self, joint_limits, margin, samples, seed):
        """Geometry-group pairs within ``margin`` at the joint-range midpoint or in >= 95 % of samples."""
        lower, upper = (np.asarray(v, float) for v in joint_limits)
        if lower.shape != (len(self._index),) or upper.shape != lower.shape:
            raise ConfigurationError('joint limits must match the guarded joints')
        rng = np.random.default_rng(seed)
        qs = np.vstack([(lower + upper) / 2, rng.uniform(lower, upper, (samples, len(lower)))])
        counts, midpoint = {}, set()
        for i, q in enumerate(qs):
            touching = set()
            for pair in self._pairs(q, margin):
                a, b = pair.id_A, pair.id_B
                if a in self._body_of and b in self._body_of and pair.distance <= margin:
                    touching.add(tuple(sorted((self._link_of[a], self._link_of[b]))))
            if i == 0:
                midpoint = touching
            else:
                for key in touching:
                    counts[key] = counts.get(key, 0) + 1
        return midpoint | {key for key, count in counts.items() if count >= 0.95 * samples}

    def check_path(self, start, target, clearance_m=0.):
        """Test the same samples as clearances(), querying only relevant pairs."""
        if not np.isfinite(clearance_m) or clearance_m < 0:
            raise SafetyViolation('invalid path clearance')
        path, _ = self._path(start, target)
        required = self.margin_m + clearance_m
        # _effective adds the buffer to self distances, so their physical
        # threshold is the self margin, even with a large obstacle buffer.
        radius = max(required, self._self_margin or 0.) + 1e-9
        with self._lock:
            for q in path:
                for pair in self._pairs(q, radius):
                    distance, link, obstacle = self._effective(pair, clearance_m)
                    if distance < required:
                        raise SafetyViolation(self.describe_clearance(
                            distance, link, obstacle, clearance_m))

    def clearances(self, qs, buffer_m=0.):
        """Closest link/obstacle or link/link distance (against ``margin_m``) per joint vector.

        ``buffer_m`` is added to self-collision pairs only (see ``JointPathGuard``).
        """
        qs = np.asarray(qs, float).reshape(-1, len(self._index))
        best = np.full(len(qs), self._cap)
        with self._lock:
            for i, q in enumerate(qs):
                for pair in self._pairs(q, self._cap):
                    best[i] = min(best[i], self._effective(pair, buffer_m)[0])
        return best

    def clearance(self, q, buffer_m=0.):
        """(distance_m, link, obstacle) of the closest pair; ``inf`` when nothing is near."""
        best = (np.inf, None, None)
        with self._lock:
            for pair in self._pairs(q, self._cap):
                candidate = self._effective(pair, buffer_m)
                if candidate[0] < best[0]:
                    best = candidate
        return best
