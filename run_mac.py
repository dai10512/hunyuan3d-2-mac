# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
import os
import sys
import time

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline

# (float64 -> float32 for MPS is handled in hy3dgen/texgen/__init__.py)

src, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"

image = Image.open(src)
if image.mode != "RGBA":
    image = BackgroundRemover()(image.convert("RGB"))

t = time.time()
shape_path = os.path.join(out_dir, "shape.glb")
if os.path.exists(shape_path):
    import trimesh
    mesh = trimesh.load(shape_path, force="mesh")
    print("shape loaded from cache", flush=True)
else:
    shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2", subfolder="hunyuan3d-dit-v2-0-turbo", device=device
    )
    shape.enable_flashvdm()
    mesh = shape(image=image, num_inference_steps=5, octree_resolution=380,
                 generator=torch.manual_seed(0))[0]
    mesh.export(shape_path)
    print(f"shape done {time.time() - t:.0f}s", flush=True)
    del shape
    if device == "mps":
        torch.mps.empty_cache()

t = time.time()
paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
mesh = paint(mesh, image=image)
mesh.export(os.path.join(out_dir, "textured.glb"))
print(f"texture done {time.time() - t:.0f}s", flush=True)
