"""Write a policy bundle cache (``policy.json`` + ``actor.npz``) from a checkpoint or legacy controller.

The cache keeps the deployment spec and the weights the source produced (the RLinf checkpoint's
``model.net.*`` Linear weights unchanged, history oldest-first). It is for machines without torch:
``rtk policy check/run --bundle DIR`` loads it with NumPy only.
"""

from __future__ import annotations

import json
from pathlib import Path

from .bundle import PolicyBundle, resolve_template, validate_manifest
from .source import policy_from_checkpoint, policy_from_legacy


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


def export_checkpoint(checkpoint: str | Path, out: str | Path) -> PolicyBundle:
    """Derive the spec from the checkpoint's training snapshot and save spec + weights as a cache."""
    bundle = policy_from_checkpoint(checkpoint)
    return PolicyBundle.save(out, bundle.manifest, bundle.weights)


def export_legacy(controller: str | Path, template: str | Path, out: str | Path) -> PolicyBundle:
    """Save a legacy so101-piper controller loaded through a template (newest-first history) as a cache."""
    bundle = policy_from_legacy(controller, template)
    return PolicyBundle.save(out, bundle.manifest, bundle.weights)
