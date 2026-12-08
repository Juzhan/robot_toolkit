"""Generate ``ur5_spheres.json`` (collision spheres per link) from the UR5 collision meshes.

Offline tool (needs trimesh); the runtime guard only reads the JSON. Same algorithm as
``assets/piperx_assets/make_spheres.py``: each link's collision surface is sampled and
clustered with k-means; every cluster becomes the smallest centroid sphere containing its
samples, so all samples are covered.

    PYTHONPATH=<dir containing robot_toolkit> python robot_toolkit/assets/ur5_assets/make_spheres.py
"""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.cluster.vq import kmeans2

HERE = Path(__file__).resolve().parent
URDF = HERE / 'generated' / 'ur5.urdf'
OUT = HERE / 'ur5_spheres.json'
MAX_RADIUS = 0.02
SAMPLES = 4000
MAX_SPHERES = 200


def cover_spheres(points, max_radius):
    """Smallest-radius k-means cover of ``points`` with every radius <= max_radius."""
    k = max(4, int(np.ceil(len(points) / 250)))
    centroid = label = None
    radii = np.zeros(0)
    for _ in range(8):
        centroid, label = kmeans2(points, min(k, len(points)), minit='++', seed=0, iter=25)
        k = len(centroid)
        radii = np.array([np.linalg.norm(points[label == i] - centroid[i], axis=1).max()
                          if np.any(label == i) else 0.0 for i in range(k)])
        if radii.max() <= max_radius or k >= MAX_SPHERES:
            break
        k = min(MAX_SPHERES, int(k * 1.5))
    return [(centroid[i], radii[i]) for i in range(len(centroid)) if radii[i] > 0]


def main():
    root = ET.parse(URDF).getroot()
    spheres = {}
    for link in root.findall('link'):
        mesh = link.find('collision/geometry/mesh')
        if mesh is None:
            continue
        surface = trimesh.load(URDF.parent / mesh.get('filename'), force='mesh')
        samples, _ = trimesh.sample.sample_surface(surface, SAMPLES, seed=0)
        samples = np.vstack([samples, surface.vertices[::3]])
        items = cover_spheres(samples, MAX_RADIUS)
        spheres[link.get('name')] = [{'center': [float(v) for v in center], 'radius': float(radius)}
                                     for center, radius in items]
        print(f"{link.get('name'):18s} {len(items):2d} spheres, max r {max(r for _, r in items):.3f}")
    OUT.write_text(json.dumps({
        # The controller's base frame has x pointing backwards; ur_description's
        # ``base_link`` is REP-103 (x forward) and differs by 180 deg around z.
        # Root the chain at ``base_link_inertia`` so RTDE joint values line up.
        'base_link': 'base_link_inertia',
        'joints': ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                   'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'],
        'spheres': spheres}, indent=1), encoding='utf-8')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
