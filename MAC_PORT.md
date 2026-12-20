# Hunyuan3D-2 Mac 版（手元だけの改変）

元：https://github.com/Tencent-Hunyuan/Hunyuan3D-2 （Tencent Hunyuan Community License）
Apple Silicon（M4 Max・MPS）で動かすための改変。ブランチ `mac-port`。push しない。

## 変えたところ
- `custom_rasterizer`：CUDA 専用のため、CPU だけでビルドできるようにした（`setup_mac.py`、`rasterizer_cpu_stub.cpp`、`rasterizer.h` の `#ifdef WITH_CUDA`、`render.py` は CPU で計算してデバイスに戻す）
- `differentiable_renderer/setup.py`：macOS のリンクで `-dynamiclib` を外した
- `cuda` の指定を `mps` に変えた（`texgen/pipelines.py`、`hunyuanpaint/pipeline.py`、`mesh_render.py`）
- MPS は float64 を扱えないので `.float()` を足した（`hunyuanpaint/pipeline.py`、`dehighlight_utils.py`）

## 追加した道具
- `run_mac.py <画像> <出力先>`：1枚の画像から形と色（textured.glb）
- `run_mv.py <出力先> front=… left=… [back=…]`：複数の画像から形。`HQ=1` で丁寧な設定（50ステップ・512）
- `export_print.py <shape.glb> <出力先>`：3D プリンター用 STL（長辺150mm）とゲーム用の軽い GLB

実行は `PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python …`
