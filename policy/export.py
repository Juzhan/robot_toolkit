"""Write a policy bundle cache (``policy.json`` + ``actor.npz``) from a checkpoint or legacy controller.

The cache keeps the deployment spec and the weights the source produced (the RLinf checkpoint's
``model.net.*`` Linear weights unchanged, history oldest-first). It is for machines without torch:
``rtk policy check/run --bundle DIR`` loads it with NumPy only.

A ball-estimator (``joint_delta_ekf_v1``) checkpoint exports a self-contained deploy bundle:
``policy.json`` + ``actor.npz`` (the actor), ``estimator.json`` (estimator settings, feature source
hashes), ``estimation/`` (the training ``shared/estimation`` source), ``snapshot/`` (the frozen run
snapshot), ``checkpoint/full_weights.pt`` + ``full_weights.sha256`` and ``SOURCE.txt``. Running it needs
torch (CPU) for the estimator; the bundle is reloaded and hash-checked after writing.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .bundle import PolicyBundle, is_ekf, resolve_template, validate_manifest
from .source import find_snapshot, policy_from_checkpoint, policy_from_legacy


def load_template(source: str | Path) -> dict:
    """Load a template manifest (everything except network/source) by name or path."""
    path = Path(source)
    if not path.is_file():
        path = resolve_template(source)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON: {error}") from error
    validate_manifest(data, require_network=False, require_source=False)
    return data


def export_checkpoint(checkpoint: str | Path, out: str | Path, estimation_source: str | Path | None = None,
                      allow_estimation_change: bool = False) -> PolicyBundle:
    """Derive the spec from the checkpoint's training snapshot and save spec + weights as a cache
    (an estimator policy: the full deploy bundle described in the module docstring)."""
    bundle = policy_from_checkpoint(checkpoint, estimation_source, allow_estimation_change)
    if not is_ekf(bundle.manifest):
        return PolicyBundle.save(out, bundle.manifest, bundle.weights)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; choose a new bundle directory")
    from .estimator import sha256_file

    estimator = bundle.estimator
    PolicyBundle.save(out, bundle.manifest, bundle.weights, estimator=estimator)
    code_dir = out / estimator["code"]["directory"]
    code_dir.mkdir()
    for name in estimator["code"]["files"]:
        shutil.copy2(bundle.estimation_dir / name, code_dir / name)
    weights = Path(bundle.manifest["source"]["weights"])
    run_dir, _ = find_snapshot(weights)
    shutil.copytree(run_dir / "snapshot", out / "snapshot", ignore=shutil.ignore_patterns("__pycache__"))
    (out / "checkpoint").mkdir()
    shutil.copy2(weights, out / "checkpoint" / "full_weights.pt")
    digest = sha256_file(out / "checkpoint" / "full_weights.pt")
    if digest != bundle.manifest["source"]["weights_sha256"]:
        raise RuntimeError(f"{weights} changed while exporting")
    (out / "checkpoint" / "full_weights.sha256").write_text(f"{digest}  full_weights.pt\n", encoding="utf-8")
    source = bundle.manifest["source"]
    experiment_lines = ""
    if source.get("scene") and source.get("experiment_name"):
        chain = " -> ".join(source.get("parent_chain") or [])
        experiment_lines = (f"scene/experiment: {source['scene']}/{source['experiment_name']}\n"
                            f"parent chain: {chain}\n"
                            f"source project: {source.get('source_project', '')}\n")
    (out / "SOURCE.txt").write_text(
        f"checkpoint: {source['checkpoint']}\nweights sha256: {digest}\n"
        f"run: {run_dir}\n{experiment_lines}estimation source: {estimator['code']['source']}\n"
        f"estimation files modified after the run started: {estimator['code']['modified_after_training_start']}\n",
        encoding="utf-8")
    return PolicyBundle.load(out)  # re-reads estimator.json and checks the estimation source hashes


def export_legacy(controller: str | Path, template: str | Path, out: str | Path) -> PolicyBundle:
    """Save a legacy so101-piper controller loaded through a template (newest-first history) as a cache."""
    bundle = policy_from_legacy(controller, template)
    return PolicyBundle.save(out, bundle.manifest, bundle.weights)
