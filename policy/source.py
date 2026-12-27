"""Deployment sources: an RLinf training checkpoint (primary), a legacy controller, or a bundle cache.

The deployment code adapts to what training produced: the RLinf checkpoint's ``model.net.*`` Linear
weights are used as-is (no key renaming, no column flipping) and the deployment spec is derived by
reading the run's frozen training snapshot (``snapshot/source/_experiment_*/``) with ``ast`` and a
small YAML reader, without importing the training framework. Torch is imported lazily and only when
a checkpoint/controller file is loaded; loading a bundle cache is pure NumPy.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .bundle import FORMAT, PolicyBundle, observation_dim, validate_manifest

PADDLE_CONSTANTS = ("HOME", "BLADE_RADIUS", "BALL_RADIUS", "DECISION_DT")
POLICY_CONSTANTS = ("ACTION_STEP", "MAX_OFFSET", "ACTION_HISTORY", "FD_ALPHA", "INTEGRAL_TAU",
                    "INTEGRAL_FROM_START")
VELOCITY_SCALE = 0.5
JOINT_SCALE = 0.2
JOINT_VELOCITY_SCALE = 0.1
JOINT_VELOCITY_SMOOTHING = 0.3


class SnapshotError(ValueError):
    """A training snapshot is missing a file, a constant, or a feature layout the controller implements."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- snapshot parsing
def _const(node: ast.AST, where: str):
    """Evaluate a literal constant expression (numbers, strings, booleans, tuples/lists, arithmetic)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _const(node.operand, where)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SnapshotError(f"{where}: unary operator on a non-number")
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_const(element, where) for element in node.elts)
    if isinstance(node, ast.BinOp):
        left, right = _const(node.left, where), _const(node.right, where)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Pow):
            return left ** right
    raise SnapshotError(f"{where}: not a literal constant expression")


def _module_constants(path: Path, names: tuple[str, ...]) -> dict:
    if not path.is_file():
        raise SnapshotError(f"training snapshot is missing {path}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as error:
        raise SnapshotError(f"{path}: cannot parse: {error}") from error
    found = {}
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = [target for target in node.targets if isinstance(target, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets, value = [node.target], node.value
        for target in targets:
            if target.id in names:
                found[target.id] = _const(value, f"{path}:{node.lineno} {target.id}")
    missing = [name for name in names if name not in found]
    if missing:
        raise SnapshotError(f"{path}: missing module constant(s) {missing}")
    return found


def _scalar(text: str):
    raw = text.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    if raw in ("null", "~", "Null", "NULL"):
        return None
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_mapping(lines: list[str], index: int, indent: int) -> tuple[dict, int]:
    """Parse the indentation-based mapping subset used by scene.yaml (lists are skipped)."""
    out: dict = {}
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        current = len(line) - len(line.lstrip(" "))
        if current < indent:
            break
        if current > indent:
            index += 1
            continue
        if stripped.startswith("-") and (len(stripped) == 1 or stripped[1] == " "):
            index += 1
            continue
        key, separator, value = stripped.partition(":")
        if not separator:
            index += 1
            continue
        key, value = key.strip(), value.strip()
        if value:
            out[key] = _scalar(value)
            index += 1
            continue
        # Empty value: either a deeper mapping or a list at the same indentation.
        look = index + 1
        while look < len(lines) and (not lines[look].strip() or lines[look].strip().startswith("#")):
            look += 1
        if look >= len(lines):
            out[key] = None
            index = look
            break
        next_line = lines[look]
        next_indent = len(next_line) - len(next_line.lstrip(" "))
        next_stripped = next_line.strip()
        if next_indent > indent:
            child, index = _parse_mapping(lines, look, next_indent)
            out[key] = child
        elif next_indent == indent and next_stripped.startswith("- "):
            while look < len(lines):
                item = lines[look]
                item_stripped = item.strip()
                if not item_stripped or item_stripped.startswith("#"):
                    look += 1
                    continue
                item_indent = len(item) - len(item.lstrip(" "))
                if item_indent < indent:
                    break
                if item_indent == indent and not item_stripped.startswith(("-", "[")):
                    break
                look += 1
            out[key] = None
            index = look
        else:
            out[key] = None
            index = look
    return out, index


def _parse_scene_entities(lines: list[str]) -> list[dict]:
    entities: list[dict] = []
    in_entities = False
    current = None
    for line in lines:
        if line and not line[0].isspace() and not line.startswith("-"):
            in_entities = line.split(":", 1)[0].strip() == "entities"
            current = None
            continue
        if not in_entities:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0 and stripped.startswith("- name:"):
            current = {"name": _scalar(stripped.split(":", 1)[1])}
            entities.append(current)
        elif current is not None and indent == 2 and stripped.startswith("kind:"):
            current["kind"] = _scalar(stripped.split(":", 1)[1])
    return entities


def _parse_scene(path: Path) -> tuple[dict, list[dict]]:
    if not path.is_file():
        raise SnapshotError(f"training snapshot is missing {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    root, _ = _parse_mapping(lines, 0, 0)
    return root, _parse_scene_entities(lines)


# --------------------------------------------------------------------------- training code checks
def _numeric(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _numeric(node.operand)
        if value is not None:
            return value if isinstance(node.op, ast.UAdd) else -value
    return None


def _assignment(function: ast.FunctionDef, name: str):
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == name:
                return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
    return None


def _divisor(expr: ast.AST):
    for node in ast.walk(expr):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            value = _numeric(node.right)
            if value is not None:
                return value
    return None


def _multiplier(expr: ast.AST):
    for node in ast.walk(expr):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                value = _numeric(side)
                if value is not None:
                    return value
    return None


def _obs_attr(node: ast.AST):
    chain = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "obs" and chain:
        return chain[-1]
    return None


def _is_policy_output(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "output"
            and isinstance(node.value, ast.Attribute) and node.value.attr == "policy"
            and isinstance(node.value.value, ast.Name) and node.value.value.id == "obs")


def _identify_arg(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        if node.id in ("position", "velocity", "joints", "integral"):
            return node.id
    if _is_policy_output(node):
        return "policy.output"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.left, ast.Name) \
            and node.left.id == "velocity":
        return "velocity"
    if any(isinstance(child, ast.Attribute) and child.attr == "joint_velocity" for child in ast.walk(node)):
        return "joint_velocity"
    try:
        return "unknown(" + ast.unparse(node) + ")"
    except Exception:  # noqa: BLE001 - diagnostics only
        return "unknown"


def _check_features(policy_path: Path) -> set[str]:
    """Verify features()'s flat(...) order and scales; returns the ``obs.<name>`` attributes it reads."""
    if not policy_path.is_file():
        raise SnapshotError(f"training snapshot is missing {policy_path}")
    try:
        tree = ast.parse(policy_path.read_text(encoding="utf-8"), filename=str(policy_path))
    except SyntaxError as error:
        raise SnapshotError(f"{policy_path}: cannot parse: {error}") from error
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    features = functions.get("features")
    if features is None:
        raise SnapshotError(f"{policy_path}: no features() function")
    flat_call = None
    for node in ast.walk(features):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "flat":
            flat_call = node
            break
    if flat_call is None:
        raise SnapshotError(f"{policy_path}: features() has no flat(...) call")
    expected = ["position", "velocity", "joints", "joint_velocity", "policy.output", "integral"]
    actual = [_identify_arg(argument) for argument in flat_call.args]
    if actual != expected:
        raise SnapshotError(f"{policy_path}: features() flat(...) order is {actual}, expected {expected}")

    velocity_expr = flat_call.args[1]
    if isinstance(velocity_expr, ast.BinOp) and isinstance(velocity_expr.op, ast.Div):
        scale = _numeric(velocity_expr.right)
        if scale != VELOCITY_SCALE:
            raise SnapshotError(f"{policy_path}: features() velocity scale is {scale}, expected {VELOCITY_SCALE}")
    else:
        assigned = _assignment(features, "velocity")
        scale = _divisor(assigned) if assigned is not None else None
        if scale != VELOCITY_SCALE:
            raise SnapshotError(f"{policy_path}: features() velocity scale is {scale}, expected {VELOCITY_SCALE}")

    joints_expr = _assignment(features, "joints")
    scale = _divisor(joints_expr) if joints_expr is not None else None
    if scale != JOINT_SCALE:
        raise SnapshotError(f"{policy_path}: features() joint scale is {scale}, expected {JOINT_SCALE}")

    scale = _multiplier(flat_call.args[3])
    if scale != JOINT_VELOCITY_SCALE:
        raise SnapshotError(f"{policy_path}: features() joint-velocity scale is {scale}, "
                            f"expected {JOINT_VELOCITY_SCALE}")

    obs_attrs = set()
    for name in ("features", "decode_action"):
        function = functions.get(name)
        if function is None:
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Attribute):
                attr = _obs_attr(node)
                if attr:
                    obs_attrs.add(attr)
    return obs_attrs


# --------------------------------------------------------------------------- spec derivation
def find_snapshot(checkpoint: str | Path) -> tuple[Path, Path]:
    """Return ``(run_dir, experiment_dir)`` for a checkpoint inside an RLinf run directory."""
    path = Path(checkpoint).expanduser().resolve()
    start = path if path.is_dir() else path.parent
    for ancestor in (start, *start.parents):
        source = ancestor / "snapshot" / "source"
        if not source.is_dir():
            continue
        experiments = sorted(item for item in source.glob("_experiment_*") if item.is_dir())
        if not experiments:
            raise SnapshotError(f"{source} has no _experiment_* directory")
        if len(experiments) > 1:
            raise SnapshotError(f"{source} has several _experiment_* directories: "
                                f"{[item.name for item in experiments]}")
        return ancestor, experiments[0]
    raise SnapshotError(f"no training snapshot (snapshot/source/_experiment_*) found above {path}; "
                        "pass an RLinf checkpoint inside its run directory")


def resolve_weights(checkpoint: str | Path) -> Path:
    path = Path(checkpoint).expanduser().resolve()
    if path.is_dir():
        weights = path / "actor" / "model_state_dict" / "full_weights.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"checkpoint directory {path} has no actor/model_state_dict/full_weights.pt")
        return weights
    if path.is_file():
        if path.name != "full_weights.pt":
            raise ValueError(f"{path}: expected an RLinf checkpoint directory or a full_weights.pt file")
        return path
    raise FileNotFoundError(f"checkpoint {path} does not exist")


def derive_spec(checkpoint: str | Path) -> tuple[dict, Path, Path]:
    """Derive the deployment manifest (without ``network``/``source``) from the run's training snapshot.

    Returns ``(spec, weights_path, experiment_dir)``. Training constants are read from ``paddle.py`` and
    ``policy.py`` with ``ast``; ``action_ema`` and the robot entity from ``scene.yaml``. Nothing is
    imported from the snapshot.
    """
    weights_path = resolve_weights(checkpoint)
    _, experiment_dir = find_snapshot(weights_path)
    paddle = _module_constants(experiment_dir / "paddle.py", PADDLE_CONSTANTS)
    policy = _module_constants(experiment_dir / "policy.py", POLICY_CONSTANTS)
    scene, entities = _parse_scene(experiment_dir / "scene.yaml")

    home = paddle["HOME"]
    if not isinstance(home, (tuple, list)) or not home:
        raise SnapshotError(f"{experiment_dir / 'paddle.py'}: HOME must be a non-empty tuple of joint angles")
    home = [float(value) for value in home]
    for key in ("BLADE_RADIUS", "BALL_RADIUS", "DECISION_DT"):
        value = paddle[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                or float(value) <= 0:
            raise SnapshotError(f"{experiment_dir / 'paddle.py'}: {key} must be a positive number, got {value!r}")
    for key in ("ACTION_STEP", "MAX_OFFSET"):
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                or float(value) <= 0:
            raise SnapshotError(f"{experiment_dir / 'policy.py'}: {key} must be a positive number, got {value!r}")
    value = policy["FD_ALPHA"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise SnapshotError(f"{experiment_dir / 'policy.py'}: FD_ALPHA must be in [0, 1], got {value!r}")
    if isinstance(policy["INTEGRAL_TAU"], bool) or not isinstance(policy["INTEGRAL_TAU"], (int, float)) \
            or float(policy["INTEGRAL_TAU"]) <= 0:
        raise SnapshotError(f"{experiment_dir / 'policy.py'}: INTEGRAL_TAU must be > 0 because features() "
                            "includes the leaky integral")
    if policy["INTEGRAL_FROM_START"] is not True:
        raise SnapshotError(f"{experiment_dir / 'policy.py'}: INTEGRAL_FROM_START={policy['INTEGRAL_FROM_START']!r} "
                            "is not supported (the controller integrates from the reset)")
    history = policy["ACTION_HISTORY"]
    if isinstance(history, bool) or not isinstance(history, int) or history < 1:
        raise SnapshotError(f"{experiment_dir / 'policy.py'}: ACTION_HISTORY must be a positive integer, "
                            f"got {history!r}")

    policy_scene = scene.get("policy") or {}
    layers = policy_scene.get("layers") or {} if isinstance(policy_scene, dict) else {}
    if not isinstance(layers, dict) or not layers:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: missing policy.layers")
    if "policy" in layers:
        layer = layers["policy"]
    elif len(layers) == 1:
        layer = next(iter(layers.values()))
    else:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: cannot choose the policy layer among {sorted(layers)}")
    if not isinstance(layer, dict):
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy layer must be a mapping")
    action_ema = layer.get("action_ema", 1.0)
    if isinstance(action_ema, bool) or not isinstance(action_ema, (int, float)) \
            or not 0.0 < float(action_ema) <= 1.0:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy.layers.<layer>.action_ema must be in (0, 1], "
                            f"got {action_ema!r}")
    scene_history = layer.get("history")
    if isinstance(scene_history, dict) and "policy" in scene_history:
        if int(scene_history["policy"]) != int(history):
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy history {scene_history['policy']} != "
                                f"policy.py ACTION_HISTORY {history}")
    period = layer.get("period")
    if isinstance(period, (int, float)) and not math.isclose(float(period), float(paddle["DECISION_DT"]),
                                                             rel_tol=1e-9, abs_tol=1e-12):
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy period {period} != "
                            f"paddle.py DECISION_DT {paddle['DECISION_DT']}")

    obs_attrs = _check_features(experiment_dir / "policy.py")
    robots = [entity["name"] for entity in entities if entity.get("kind") == "robot"]
    if len(robots) != 1:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: expected one robot entity, found {robots}")
    robot = robots[0]
    if robot not in obs_attrs:
        raise SnapshotError(f"{experiment_dir / 'policy.py'}: expected obs.{robot} (the scene.yaml robot entity), "
                            f"found obs attributes {sorted(obs_attrs)}")

    n = len(home)
    spec = {
        "format": FORMAT,
        "robot": robot,
        "joint_count": n,
        "home_rad": home,
        "decision_dt_s": float(paddle["DECISION_DT"]),
        "history_order": "oldest_first",
        "observation": {
            "blade_radius_m": float(paddle["BLADE_RADIUS"]),
            "ball_radius_m": float(paddle["BALL_RADIUS"]),
            "velocity_scale": VELOCITY_SCALE,
            "fd_alpha": float(policy["FD_ALPHA"]),
            "joint_scale": JOINT_SCALE,
            "joint_velocity_scale": JOINT_VELOCITY_SCALE,
            "joint_velocity_smoothing": JOINT_VELOCITY_SMOOTHING,
            "action_history": int(history),
            "integral_tau_s": float(policy["INTEGRAL_TAU"]),
        },
        "action": {
            "step_rad": float(policy["ACTION_STEP"]),
            "ema": float(action_ema),
            "max_offset_rad": float(policy["MAX_OFFSET"]),
        },
    }
    return spec, weights_path, experiment_dir


# --------------------------------------------------------------------------- model loading
def _load_state_dict(path: Path):
    import torch  # lazy: only checkpoint/controller loading needs torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - report the path with the failure
        raise ValueError(f"{path}: cannot load with torch: {error}") from error


def _linear_layers(state: dict, prefix: str, source: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Collect ``{prefix}<n>.weight/bias`` in index order (no renaming, no transforms)."""
    indices = []
    for key in state:
        if key.startswith(prefix) and key.endswith(".weight"):
            middle = key[len(prefix):-len(".weight")]
            if not middle.isdigit():
                raise ValueError(f"{source}: unexpected key {key!r} (expected {prefix}<index>.weight)")
            indices.append(int(middle))
    if not indices:
        raise ValueError(f"{source}: no {prefix}<index>.weight keys found")
    indices = sorted(indices)
    expected = list(range(0, 2 * len(indices), 2))
    if indices != expected:
        raise ValueError(f"{source}: {prefix} Linear indices are {indices}, expected {expected} "
                         "(a Sequential Linear/Tanh stack)")
    layers = []
    in_size = None
    for index in indices:
        weight_key, bias_key = f"{prefix}{index}.weight", f"{prefix}{index}.bias"
        if bias_key not in state:
            raise ValueError(f"{source}: {weight_key} has no matching {bias_key}")
        weight = state[weight_key].detach().cpu().numpy().astype(np.float32)
        bias = state[bias_key].detach().cpu().numpy().astype(np.float32)
        if weight.ndim != 2 or bias.shape != (weight.shape[0],):
            raise ValueError(f"{source}: {weight_key} shape {weight.shape}, bias {bias.shape} is not a Linear layer")
        if in_size is not None and weight.shape[1] != in_size:
            raise ValueError(f"{source}: {weight_key} input {weight.shape[1]} != previous output {in_size}")
        if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
            raise ValueError(f"{source}: {weight_key}/{bias_key} contain non-finite values")
        in_size = weight.shape[0]
        layers.append((weight, bias))
    return layers


def _network(layers: list[tuple[np.ndarray, np.ndarray]], spec: dict, source: str) -> list[int]:
    shapes = [int(layers[0][0].shape[1])] + [int(weight.shape[0]) for weight, _ in layers]
    expected = observation_dim(spec)
    if shapes[0] != expected:
        raise ValueError(f"{source}: network input is {shapes[0]} but the derived observation layout has {expected} "
                         "values; the snapshot and the weights do not belong together")
    if shapes[-1] != spec["joint_count"]:
        raise ValueError(f"{source}: network output is {shapes[-1]} but joint_count is {spec['joint_count']}")
    return shapes


def policy_from_checkpoint(checkpoint: str | Path) -> PolicyBundle:
    """Load an RLinf checkpoint directly: weights unchanged, spec derived from the run's snapshot."""
    spec, weights_path, experiment_dir = derive_spec(checkpoint)
    state = _load_state_dict(weights_path)
    if not isinstance(state, dict):
        raise ValueError(f"{weights_path}: expected an RLinf state dict")
    layers = _linear_layers(state, "model.net.", str(weights_path))
    spec = dict(spec)
    spec["network"] = {"activation": "tanh", "layers": _network(layers, spec, str(weights_path))}
    spec["source"] = {
        "kind": "rlinf_checkpoint",
        "checkpoint": str(Path(checkpoint).expanduser().resolve()),
        "weights": str(weights_path),
        "weights_sha256": _sha256(weights_path),
        "experiment": experiment_dir.name,
        "snapshot": str(experiment_dir),
    }
    validate_manifest(spec)
    return PolicyBundle(spec, layers)


def policy_from_bundle(directory: str | Path) -> PolicyBundle:
    """Load a cached bundle directory (``policy.json`` + ``actor.npz``) without torch."""
    return PolicyBundle.load(directory)


def policy_from_legacy(controller: str | Path, template: str | Path) -> PolicyBundle:
    """Load a legacy so101-piper controller (``actor.*`` keys, newest-first history) with a template."""
    from .export import load_template

    path = Path(controller)
    if not path.is_file():
        raise FileNotFoundError(f"controller {path} does not exist")
    template_manifest = load_template(template)
    if template_manifest["history_order"] != "newest_first":
        raise ValueError(f"legacy controller needs a template with history_order 'newest_first', got "
                         f"{template_manifest['history_order']!r}")
    checkpoint = _load_state_dict(path)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"{path}: expected a so101-piper controller checkpoint with a 'model' state dict")
    state = checkpoint["model"]
    layers = _linear_layers(state, "actor.", str(path))
    n = int(template_manifest["joint_count"])
    if "log_std" in state:
        act_dim = int(state["log_std"].reshape(-1).shape[0])
        if act_dim != n:
            raise ValueError(f"{path}: log_std has {act_dim} values but the template joint_count is {n}")
    args = checkpoint.get("args", {}) or {}
    tau = float(template_manifest["observation"]["integral_tau_s"])
    if "integral_tau" in args and (float(args["integral_tau"] or 0.0) > 0) != (tau > 0):
        raise ValueError(f"{path}: trained with integral_tau={args['integral_tau']} but the template has "
                         f"observation.integral_tau_s={tau}")
    history = int(template_manifest["observation"]["action_history"])
    if "act_hist" in args and int(args["act_hist"]) != history:
        raise ValueError(f"{path}: trained with act_hist={args['act_hist']} but the template has "
                         f"observation.action_history={history}")
    manifest = dict(template_manifest)
    manifest["network"] = {"activation": "tanh", "layers": _network(layers, template_manifest, str(path))}
    try:
        plain_args = json.loads(json.dumps(args, default=str))
    except (TypeError, ValueError):
        plain_args = str(args)
    manifest["source"] = {
        "kind": "so101_controller",
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "template": str(template),
        "args": plain_args,
    }
    validate_manifest(manifest)
    return PolicyBundle(manifest, layers)


def load_policy(*, checkpoint=None, bundle=None, legacy_controller=None, template=None) -> PolicyBundle:
    """Load the policy from exactly one source: checkpoint, bundle cache, or legacy controller + template."""
    chosen = [name for name, value in (("--checkpoint", checkpoint), ("--bundle", bundle),
                                       ("--legacy-controller", legacy_controller)) if value]
    if len(chosen) != 1:
        raise ValueError("choose exactly one of --checkpoint, --bundle or --legacy-controller")
    if checkpoint:
        if template:
            raise ValueError("--template only applies to --legacy-controller")
        return policy_from_checkpoint(checkpoint)
    if bundle:
        if template:
            raise ValueError("--template only applies to --legacy-controller")
        return policy_from_bundle(bundle)
    if not template:
        raise ValueError("--legacy-controller requires --template (configs/policy/templates/, e.g. "
                         "piper_joint_delta)")
    return policy_from_legacy(legacy_controller, template)
