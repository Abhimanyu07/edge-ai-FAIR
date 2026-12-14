"""Shared camera and dataset for the Edge AI exercises. Distances are metres."""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
MODEL_FILE = OUTPUT / "edge_model.npz"
SIZE = 32


class Aisle:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / "aisle.xml"))
        self.data = mujoco.MjData(self.model)
        self.pallet = self.model.geom("pallet").id
        self.robot = self.model.body("robot").id
        # A pinhole camera with 60 degree vertical field of view.
        axis = ((np.arange(SIZE) + 0.5) / SIZE * 2 - 1) * np.tan(np.pi / 6)
        x, y = np.meshgrid(axis, -axis)
        directions = np.column_stack((x.ravel(), y.ravel(), -np.ones(SIZE**2)))
        self.rays = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        self.reset(2.0, 0.0)

    def reset(self, pallet_x, lateral_offset):
        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_pos[self.pallet, :2] = [pallet_x, -1 + lateral_offset]
        # Refresh the static collision/ray acceleration structures after moving the pallet.
        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def frame(self):
        camera = self.data.camera("front_camera")
        rays = np.ascontiguousarray(self.rays @ camera.xmat.reshape(3, 3).T)
        hits = np.empty(SIZE**2, dtype=np.int32)
        distances = np.empty(SIZE**2)
        mujoco.mj_multiRay(self.model, self.data, camera.xpos, rays.ravel(),
                           None, True, self.robot, hits, distances, None, SIZE**2, 8)
        # Render flat material shades, including a bright sky for missed rays.
        pixels = np.full(SIZE**2, 220, dtype=np.uint8)
        pixels[hits >= 0] = 170
        pixels[hits == self.pallet] = 36
        return pixels.reshape(SIZE, SIZE)


def features(frame):
    """Average each 4 by 4 block to get 64 integer brightness features."""
    return frame.reshape(8, 4, 8, 4).sum(axis=(1, 3)).reshape(64) // 16


def dataset(seed, count=240):
    """Generate independent scenes; labels use geometry, inputs use pixels."""
    rng = np.random.default_rng(seed)
    sim = Aisle()
    frames, labels = [], []
    for _ in range(count):
        gap = rng.uniform(.25, 1.65)
        offset = rng.choice([0, -.68, .68]) if rng.random() < .35 else rng.uniform(-.18, .18)
        sim.reset(.20 + gap + .15, offset)
        frame = sim.frame().astype(float) + rng.uniform(-9, 9)
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))
        labels.append(abs(offset) < .22 + .168 and gap <= .85)
    return np.array(frames), np.array(labels)
