# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
import os
import sys
import time

import torch
from PIL import Image

from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

# usage: run_mv.py out_dir front=path left=path [back=path] [right=path]
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
images = {}
for arg in sys.argv[2:]:
    k, p = arg.split("=", 1)
    images[k] = Image.open(p).convert("RGBA")

device = "mps" if torch.backends.mps.is_available() else "cpu"
t = time.time()
hq = os.environ.get("HQ") == "1"
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2mv",
    subfolder="hunyuan3d-dit-v2-mv" if hq else "hunyuan3d-dit-v2-mv-turbo",
    device=device,
)
pipe.enable_flashvdm()
mesh = pipe(image=images, num_inference_steps=50 if hq else 5,
            octree_resolution=int(os.environ.get("OCTREE", 512)) if hq else 380,
            num_chunks=20000, generator=torch.manual_seed(0), output_type="trimesh")[0]
mesh.export(os.path.join(out_dir, "shape.glb"))
print(f"shape done {time.time() - t:.0f}s", flush=True)
