# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
# Renders one 3/4 view of a GLB to a PNG (texture if it has one, else plain gray), without opening a window.
# usage: bench/render_preview.py mesh.glb out.png [size]
import sys

import numpy as np
import torch
import trimesh
from PIL import Image

from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender

LIGHT = np.array([-0.4, 0.55, 0.75])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def main():
    src, out = sys.argv[1], sys.argv[2]
    res = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    mesh = trimesh.load(src, force="mesh")
    r = MeshRender(default_resolution=res, device="cpu")
    r.load_mesh(mesh)
    elev, azim = 20, 45

    v = r.render_normal(elev, azim, resolution=res, bg_color=[0, 0, 0], normalize_rgb=False,
                        return_type='np')
    v = np.asarray(v).reshape(res, res, -1)[..., :3]
    mask = np.linalg.norm(v, axis=-1) > 0.5
    shade = 0.45 + 0.55 * np.clip(np.abs((v * LIGHT).sum(-1)), 0, 1)

    tex = getattr(getattr(mesh.visual, "material", None), "baseColorTexture", None)
    if tex is None:
        tex = getattr(getattr(mesh.visual, "material", None), "image", None)
    if tex is not None and getattr(mesh.visual, "uv", None) is not None:
        r.set_texture(np.array(tex.convert("RGB")) / 255.0)
        # MeshRender.render() does not run as-is upstream, so rasterize directly
        _, pos_clip = r.get_pos_from_mvp(elev, azim, None, None)
        rast, _ = r.raster_rasterize(pos_clip, r.pos_idx, resolution=[res, res])
        texc, _ = r.raster_interpolate(r.vtx_uv[None, ...], rast, r.uv_idx)
        tex_t = r.tex.float().permute(2, 0, 1)[None]  # texture lookup is not built for the CPU rasterizer
        grid = texc[..., :2].float() * 2 - 1
        rgb = torch.nn.functional.grid_sample(tex_t, grid, mode='bilinear', align_corners=False)
        rgb = rgb[0].permute(1, 2, 0)[..., :3].cpu().numpy().reshape(res, res, 3)
        rgb = rgb * (0.6 + 0.4 * shade[..., None])
    else:
        rgb = shade[..., None] * np.array([0.75, 0.75, 0.75])[None, None]

    img = np.full((res, res, 3), 245, np.uint8)
    img[mask] = (np.clip(rgb, 0, 1)[mask] * 255).astype(np.uint8)
    Image.fromarray(img).save(out)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
