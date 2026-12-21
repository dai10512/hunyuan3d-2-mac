# Unofficial Apple Silicon (MPS) port of Hunyuan3D-2

An unofficial fork of [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)
patched to run shape **and texture** generation on Apple Silicon Macs (Metal / MPS), without CUDA.
Maintained by dai10512 (an individual), not by Tencent. CUDA machines still pick CUDA first,
but the CUDA path is untested here — for CUDA, upstream is the safer choice.

> **Not affiliated with, sponsored or endorsed by Tencent.**
> Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement,
> Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate.
>
> **License territory:** the license does **not** apply in the European Union, the United Kingdom and South Korea.
> You may not use this code, the models or their outputs there. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
>
> **Use restrictions pass on to you:** the Acceptable Use Policy and Sections 5(a)–(c) of the license apply to anyone who
> receives this code, including 5(b): do not use the works or their outputs to improve any other AI model.

The original README is kept as [README_upstream.md](README_upstream.md).

日本語の説明は[下](#日本語)にあります。

## What changed

| Area | Change |
|---|---|
| `custom_rasterizer` | CUDA-only kernel → builds CPU-only on macOS (`setup_mac.py`, `rasterizer_cpu_stub.cpp`, `CR_CPU_ONLY` macro in `rasterizer.h`, set only by `setup_mac.py`). `render.py` rasterizes on CPU and moves results back to the original device. |
| `differentiable_renderer/setup.py` | Removed `-dynamiclib` from the macOS link flags so the extension links. |
| Device | Hard-coded `cuda` → auto-select (CUDA, then MPS, then CPU) in `texgen/pipelines.py`, `hunyuanpaint/pipeline.py`, `mesh_render.py`. |
| float64 | MPS has no float64; added `.float()` in `hunyuanpaint/pipeline.py` and `dehighlight_utils.py`. |
| `gradio_app.py` | Calls `torch.cuda.empty_cache()` only when CUDA is available, so the web UI runs on a Mac. |
| New scripts | `run_mac.py`, `run_mv.py`, `export_print.py` (see below). |

Every modified or added source file carries a "Modified by / Added by dai10512" notice at the top.

Tested on an M4 Max (128 GB unified memory), macOS, Python 3.11, PyTorch 2.16.
Smaller Macs may run out of memory during texture generation.

## Setup

```bash
git clone https://github.com/dai10512/hunyuan3d-2-mac.git
cd hunyuan3d-2-mac
python3.11 -m venv .venv
.venv/bin/pip install torch torchvision
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/pip install fast_simplification   # used by export_print.py

# texture-stage native extensions
cd hy3dgen/texgen/custom_rasterizer
../../../.venv/bin/python setup_mac.py install
cd ../differentiable_renderer
../../../.venv/bin/python setup.py install
cd ../../..
```

Model weights are **not** included. They are downloaded from Hugging Face
(`tencent/Hunyuan3D-2`, `tencent/Hunyuan3D-2mv`) on first run, under the same license.

Always run with the MPS fallback enabled:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

## Usage

```bash
# one image -> shape + texture (out/shape.glb, out/textured.glb)
# note: if out/shape.glb already exists it is reused, so use a new folder per image
.venv/bin/python run_mac.py input.png out/

# multi-view images -> shape (Hunyuan3D-2mv). HQ=1: 50 steps, octree 512 (OCTREE= to override)
.venv/bin/python run_mv.py out/ front=front.png left=left.png back=back.png

# shape -> 3D-print STL (longest side 150 mm) + light game GLB
.venv/bin/python export_print.py out/shape.glb out/

# web UI (http://127.0.0.1:8080)
.venv/bin/python gradio_app.py \
  --model_path tencent/Hunyuan3D-2 --subfolder hunyuan3d-dit-v2-0-turbo \
  --texgen_model_path tencent/Hunyuan3D-2 --device mps --enable_flashvdm \
  --host 127.0.0.1 --port 8080
```

## License

Same as upstream: [Tencent Hunyuan 3D 2.0 Community License Agreement](LICENSE)
(including its Acceptable Use Policy and territory restriction). See [NOTICE](NOTICE) for third-party notices.

---

## 日本語

[Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) を、Apple Silicon の Mac（MPS）で
形と色（テクスチャ）の両方を作れるように直した非公式版です。Tencent とは関係ありません。

- 変えたところ：上の「What changed」の表のとおり（CUDA 専用部分を CPU／MPS に置き換え、float64 を float32 に）
- 動かし方：上の「Setup」「Usage」のとおり。実行時は `PYTORCH_ENABLE_MPS_FALLBACK=1` を付けます
- モデルの重みは含みません。初回に Hugging Face から取得されます
- ライセンスは元と同じ Tencent Hunyuan 3D 2.0 Community License です。**EU・英国・韓国では使えません**
