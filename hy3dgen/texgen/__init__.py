# Modified by dai10512 (2026) to run on Apple Silicon (MPS). See README.md.
# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.


import torch as _torch

# Apple Silicon: MPS has no float64. The texture code moves many float64 numpy arrays to the
# device; downcast only those (float64 -> float32, only when the target is mps). No effect on CUDA/CPU.
if _torch.backends.mps.is_available() and not getattr(_torch.Tensor.to, "_mps_f64_safe", False):
    _orig_to = _torch.Tensor.to

    def _to_mps_safe(self, *args, **kwargs):
        if self.dtype == _torch.float64:
            target = kwargs.get("device", args[0] if args else None)
            if (isinstance(target, str) and target.startswith("mps")) or (
                    isinstance(target, _torch.device) and target.type == "mps"):
                self = _orig_to(self, _torch.float32)
        return _orig_to(self, *args, **kwargs)

    _to_mps_safe._mps_f64_safe = True
    _torch.Tensor.to = _to_mps_safe

from .pipelines import Hunyuan3DPaintPipeline, Hunyuan3DTexGenConfig
