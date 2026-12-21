// Added by dai10512 (2026) for the macOS CPU-only build.
// Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
#include "rasterizer.h"
// Mac (no CUDA): GPU path is unavailable. Callers must pass CPU tensors.
std::vector<torch::Tensor> rasterize_image_gpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior) {
    TORCH_CHECK(false, "custom_rasterizer: built without CUDA, pass CPU tensors");
}
