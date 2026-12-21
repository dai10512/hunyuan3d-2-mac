# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
# Makes simple test images (a mug and a box) from meshes built here, so no photos are needed.
# usage: bench/make_test_objects.py out_dir
#   out_dir/<name>/one.png   : 3/4 view, for single-image runs
#   out_dir/<name>/{front,left,back,right}.png : views for multi-view runs
import os
import sys

import numpy as np
import torch
import trimesh
from PIL import Image

from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender

RES = 512
LIGHT = np.array([-0.4, 0.55, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def y_up(m):
    # trimesh primitives are Z-up; GLB / MeshRender input is Y-up
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return m


def mug():
    wall = trimesh.creation.annulus(r_min=0.34, r_max=0.40, height=0.9, sections=96)
    bottom = trimesh.creation.cylinder(radius=0.40, height=0.06, sections=96)
    bottom.apply_translation([0, 0, -0.42])
    handle = trimesh.creation.torus(major_radius=0.22, minor_radius=0.05,
                                    major_sections=64, minor_sections=24)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))  # ring in the YZ plane
    handle.apply_translation([0, 0.42, 0])  # handle at the back, so left/right views mirror each other
    return y_up(trimesh.util.concatenate([wall, bottom, handle])), (0.80, 0.22, 0.20)


def box():
    b = trimesh.creation.box(extents=[1.0, 0.7, 0.75])
    return y_up(b), (0.74, 0.57, 0.36)


def render(r, color, elev, azim):
    v = r.render_normal(elev, azim, resolution=RES, bg_color=[0, 0, 0], normalize_rgb=False,
                        return_type='np')
    v = np.asarray(v).reshape(RES, RES, -1)[..., :3]
    mask = np.linalg.norm(v, axis=-1) > 0.5
    shade = 0.35 + 0.65 * np.clip(np.abs((v * LIGHT).sum(-1)), 0, 1)
    rgb = np.clip(shade[..., None] * np.array(color)[None, None], 0, 1)
    rgba = np.zeros((RES, RES, 4), np.uint8)
    rgba[..., :3] = (rgb * 255).astype(np.uint8)
    rgba[..., 3] = mask * 255
    return Image.fromarray(rgba)


def main():
    out = sys.argv[1]
    for name, (mesh, color) in {"mug": mug(), "box": box()}.items():
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        r = MeshRender(default_resolution=RES, device="cpu")
        mesh.unmerge_vertices()  # flat faces: one normal per face
        r.load_mesh(mesh)
        render(r, color, 20, 45).save(os.path.join(d, "one.png"))
        for view, azim in {"front": 0, "left": 90, "back": 180, "right": 270}.items():
            render(r, color, 0, azim).save(os.path.join(d, f"{view}.png"))
        print("made", d)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
