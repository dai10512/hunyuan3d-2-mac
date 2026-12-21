# Unofficial Apple Silicon (MPS) port of Hunyuan3D-2

An unofficial fork of [Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)
patched to run shape **and texture** generation on **Apple Silicon Macs** (Metal / MPS), without CUDA.
Maintained by dai10512 (an individual), not by Tencent.

**This port is for Macs only.** It has been tested on Apple Silicon (MPS / CPU) only.
**If you have an NVIDIA GPU, use the official [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) instead.**
(The code still picks CUDA first if it is present, only so that it does not break CUDA machines. That path is not tested here.)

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
| Device | Hard-coded `cuda` → auto-select (CUDA if present, else MPS, else CPU) in `texgen/pipelines.py`, `hunyuanpaint/pipeline.py`, `mesh_render.py`. |
| float64 | MPS has no float64; added `.float()` in `hunyuanpaint/pipeline.py` and `dehighlight_utils.py`; `texgen/__init__.py` turns float64 tensors into float32 only when they are moved to MPS (the web UI's texture step needed this). |
| `gradio_app.py` | Calls `torch.cuda.empty_cache()` only when CUDA is available, so the web UI runs on a Mac. |
| New scripts | `run_mac.py`, `run_mv.py`, `export_print.py` (see below). |
| Mac app | `mac_app/`: a small native window (`Hunyuan3D.app`) around the local web UI (see below). |

Every modified or added source file carries a "Modified by / Added by dai10512" notice at the top.

## Tested environment

Only one machine has been tested. Items marked "unverified" were not measured or recorded.

| Item | Value |
|---|---|
| Machine | MacBook Pro (Mac16,6) |
| Chip | Apple M4 Max (14-core CPU: 10 performance + 4 efficiency, 32-core GPU) |
| Memory | 36 GB unified memory |
| OS | macOS 27.0.1 |
| Python / PyTorch | 3.11.15 / 2.16.0 |

### What was generated

All tests used photos of one object: a toy off-road RC car.

| Run | Input | Result | Time |
|---|---|---|---|
| Web UI (`gradio_app.py`, turbo), "Gen Shape" | 1 photo | Shape only. Overall form is right; tires come out as smooth blobs, small parts are lumpy. | Unverified |
| Web UI (`gradio_app.py`, turbo), "Gen Textured Shape" (default settings: 5 steps, octree 256) | 1 photo | **Shape + texture** (908k faces before reduction). Called through the web UI's API, not by clicking. | 106 s after the models were loaded: background removal 6 s, shape 17 s, face reduction 9 s, texture 73 s |
| `run_mv.py` (turbo, 5 steps, octree 380) | Several photos (exact views unverified) | Shape + print STL + light GLB. | About 3.5 min or less, including model loading (estimated from file timestamps) |
| `run_mv.py` (`HQ=1`, 50 steps, octree 512) | 4 photos (front / left / back / right) | Shape + print STL + light GLB. Clearly more detail: tire tread, grille, roof rack. | Unverified |
| `run_mac.py` texture stage, on the light GLB above | 1 photo | **Textured GLB** (body color, tires, lights). | About 1 min 10 s, including model loading (estimated from file timestamps) |

What it was weak at (seen in the outputs):

- Windows / glass: textured as smeared black patches.
- Single-photo input: hidden sides and small parts (tires, underside) are guessed and come out vague. Multi-view input was much better.
- Some HQ runs (`HQ=1` with octree 768, and one other HQ run) left no output. The cause (memory or something else) is unverified.

Peak memory for the simple-object runs is below (17–24 GB). Whether a Mac with less memory can run the texture stage is unverified.

Renders of the results (3D output only; the input photos are not included):

| 1 photo, shape (turbo) | 4 photos, shape (`HQ=1`) | 4-photo shape + texture |
|---|---|---|
| ![shape from 1 photo](assets/mac/shape_1photo.jpg) | ![shape from 4 photos](assets/mac/shape_4photos_hq.jpg) | ![textured](assets/mac/textured.jpg) |

### Simple objects: 1 image vs 4 views, turbo vs HQ

A second test used made-up objects instead of photos: a mug and a box, built as meshes and rendered by `bench/make_test_objects.py` (no photos, nothing copyrighted). `bench/run_bench.py` ran all 8 cases in one go (2026-12-22, about 45 min including 5.5 min of model downloads). Every case finished with shape + texture.

- 1 image: `run_mac.py` with a 3/4 view.
- 4 views: `run_mv.py` with front / left / back / right, then `run_mac.py` for the texture (color taken from the 3/4 view).
- turbo: 5 steps, octree 380. HQ (`HQ=1`): non-turbo model, 50 steps, octree 512.
- The shape is reduced to 40k faces before texturing.
- Time includes model loading. Memory is the "peak memory footprint" from `/usr/bin/time -l` (largest step). Whether it counts all GPU memory is unverified.

| Case | Mug: time / memory | Box: time / memory |
|---|---|---|
| 1 image, turbo | 132 s / 20.1 GB | 124 s / 19.4 GB |
| 4 views, turbo | 150 s / 18.5 GB | 125 s / 18.6 GB |
| 1 image, HQ | 314 s / 21.9 GB | 311 s / 17.7 GB |
| 4 views, HQ | 601 s / 23.6 GB | 583 s / 17.4 GB |

Texture took 49–69 s in every case. HQ mostly adds shape time (about 215 s for 1 image, about 500 s for 4 views).

Left to right: input (3/4 view), 1 image turbo, 4 views turbo, 1 image HQ, 4 views HQ.

![mug results](assets/mac/bench_mug.jpg)
![box results](assets/mac/bench_box.jpg)

What happened:

- Mug, 1 image turbo: the handle came out broken and bent, with a pale smear inside the cup.
- Mug, 4 views turbo: the round body became a square box, and fake text was painted on the front. Straight-on views of a cylinder look like rectangles, which may be why (guess).
- Mug, 1 image HQ: the best mug; round body and a clean handle.
- Mug, 4 views HQ: handle is right, but the body is a rounded square.
- Box: all 4 cases gave a correct box. 1 image turbo painted a greenish stain on the front face.
- For these simple objects, 1 image HQ was the best. 4 views did not help, unlike the RC car photos above.

### Simple objects from free photos: turbo vs HQ

The same test with real photos from Wikimedia Commons (2026-12-22), 1 photo each with `run_mac.py`. Free photos of the same object from 4 sides were not found, so there is no 4-view run here.

- Mug: [Coffee Mug (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Coffee_Mug_(Unsplash).jpg), CC0. A white enamel mug with a dark rim and a printed design, side view on a wooden background.
- Box: [Large Cardboard Moving Box Taped Closed (32067345357).jpg](https://commons.wikimedia.org/wiki/File:Large_Cardboard_Moving_Box_Taped_Closed_(32067345357).jpg), CC BY 2.0. A taped cardboard box, 3/4 view on a blue background.

| Case | Mug: time / memory | Box: time / memory |
|---|---|---|
| 1 photo, turbo | 132 s / 19.8 GB | 127 s / 18.6 GB |
| 1 photo, HQ | 305 s / 23.7 GB | 304 s / 21.0 GB |

Left: turbo. Right: HQ (3D output only; the photos are at the links above).

![mug from a photo](assets/mac/photo_mug.jpg)
![box from a photo](assets/mac/photo_box.jpg)

- All 4 runs gave shape + texture.
- Mug: both have a round body and a clean handle. The dark rim and the printed design were painted on, but the small text in the design is garbled.
- Box: both are correct boxes. Only HQ shows the tape line on top.
- These came out better than the made-up images above. The background was removed automatically in both photos.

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
# HQ=1: non-turbo model, 50 steps, octree 512. The shape is reduced to 40k faces before texturing.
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

### Mac app (optional)

```bash
mac_app/build.sh        # builds ~/Applications/Hunyuan3D.app (needs Xcode command line tools)
```

- Opening the app starts the web UI in the background and shows it in its own window (no browser bar).
- It listens on 127.0.0.1:8080 only. No Gradio share link.
- Closing the window quits the app and stops the server it started. Log: `~/Library/Logs/Hunyuan3D.log`.
- The app remembers where the repository is. Run `mac_app/build.sh` again after moving the repository.
- Downloads from the UI go to `~/Downloads`.

## License

Same as upstream: [Tencent Hunyuan 3D 2.0 Community License Agreement](LICENSE)
(including its Acceptable Use Policy and territory restriction). See [NOTICE](NOTICE) for third-party notices.

---

## 日本語

[Tencent-Hunyuan/Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) を、Apple Silicon の Mac（MPS）で
形と色（テクスチャ）の両方を作れるように直した非公式版です。Tencent とは関係ありません。

- **Mac 専用です。** 動作を確かめたのは Apple Silicon の Mac（MPS／CPU）だけです
- **NVIDIA の GPU をお使いの方は、公式の [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) を使ってください**
  - CUDA があれば CUDA を選ぶ処理は残していますが、CUDA の環境を壊さないためのもので、動作は確かめていません
- 変えたところ：上の「What changed」の表のとおり（CUDA 専用部分を CPU／MPS に置き換え、float64 を float32 に）
- 動かし方：上の「Setup」「Usage」のとおり。実行時は `PYTORCH_ENABLE_MPS_FALLBACK=1` を付けます
- モデルの重みは含みません。初回に Hugging Face から取得されます
- ライセンスは元と同じ Tencent Hunyuan 3D 2.0 Community License です。**EU・英国・韓国では使えません**

### 動作確認した環境

確かめたのは1台だけです。記録のない項目は「未確認」としています。

- 機種：MacBook Pro（Mac16,6）
- チップ：Apple M4 Max（CPU 14コア［高性能10・高効率4］、GPU 32コア）
- メモリ：36 GB（ユニファイドメモリ）
- OS：macOS 27.0.1
- Python 3.11.15、PyTorch 2.16.0

作ったもの（どれも、おもちゃのオフロードのラジコンカー1台の写真から）：

- Web 画面（turbo）・写真1枚・「Gen Shape」：形のみ。全体の形は合うが、タイヤはなめらかな塊になり、細かい部品はでこぼこ。時間は未確認
- Web 画面（turbo）・写真1枚・「Gen Textured Shape」（既定の設定：5ステップ、octree 256）：**形と色の両方**ができた。クリックではなく Web 画面の API から呼んだ。モデルの読み込み後に106秒（背景の切り抜き6秒・形17秒・面の削減9秒・色付け73秒）
- `run_mv.py`（turbo、5ステップ、octree 380）・写真複数枚（どの向きかは未確認）：形・印刷用 STL・軽い GLB。時間はモデルの読み込みを含めて約3.5分以内（ファイルの時刻からの目安）
- `run_mv.py`（`HQ=1`、50ステップ、octree 512）・写真4枚（前・左・後ろ・右）：タイヤの溝・グリル・ルーフラックまで、はっきり細かくなった。時間は未確認
- 上の軽い GLB に `run_mac.py` で色付け：**テクスチャ付きの GLB** ができた（車体の色・タイヤ・ライト）。時間はモデルの読み込みを含めて約1分10秒（ファイルの時刻からの目安）

苦手だったもの（出力で見えたこと）：

- 窓・ガラス：黒くにじんだ色になる
- 写真1枚から：見えない面や細かい部品（タイヤ・車の底）があいまいになる。写真を複数にすると大きく良くなった
- 一部の高品質の実行（`HQ=1` で octree 768 など）は出力が残っていない。原因（メモリなど）は未確認

メモリの最大使用量は、下のコップ・箱の比べで測った（17〜24 GB）。メモリの少ない Mac で色付けまで動くかは、未確認です。

結果の画像は、上の英語の節の3枚です（3D の出力だけで、元の写真は載せていません）。

単純な形（コップ・箱）で、画像1枚と4方向、turbo と高品質を比べました（2026-12-22）。

- 画像は写真ではなく、`bench/make_test_objects.py` で形を作って描いたもの
- `bench/run_bench.py` で8通りをまとめて実行。約45分（モデルのダウンロード5.5分を含む）。8通りすべて、形と色の両方ができた
- 時間はモデルの読み込みを含む。メモリは `/usr/bin/time -l` の「peak memory footprint」（一番大きい段）。GPU のメモリを全部含むかは未確認
- 色付けの前に、面を4万に減らしている

時間とメモリ（コップ／箱）：

- 画像1枚・turbo：132秒・20.1 GB／124秒・19.4 GB
- 4方向・turbo：150秒・18.5 GB／125秒・18.6 GB
- 画像1枚・高品質：314秒・21.9 GB／311秒・17.7 GB
- 4方向・高品質：601秒・23.6 GB／583秒・17.4 GB

できばえ（画像は上の英語の節の2枚）：

- コップ・画像1枚・turbo：取っ手が折れて曲がり、内側に白っぽいしみ
- コップ・4方向・turbo：丸い胴が四角い箱になり、前面に文字のような模様が付いた。真横から見た円柱が長方形に見えるためかもしれない（推測）
- コップ・画像1枚・高品質：一番よい。丸い胴ときれいな取っ手
- コップ・4方向・高品質：取っ手は合うが、胴が角の丸い四角になった
- 箱：4通りとも正しい箱。画像1枚・turbo だけ、前面に緑がかったしみ
- 単純な形では、画像1枚・高品質が一番よかった。ラジコンカーの写真と違い、4方向にしても良くならなかった

無料の写真（Wikimedia Commons）でも、コップと箱を試しました（2026-12-22）。写真は各1枚で、出典とライセンスは上の英語の節に書いています。同じ物を4方向から撮った無料の写真は見つからず、4方向は試していません。

- 画像1枚・turbo：132秒・19.8 GB／127秒・18.6 GB（コップ／箱）
- 画像1枚・高品質：305秒・23.7 GB／304秒・21.0 GB（コップ／箱）
- 4通りとも、形と色の両方ができた
- コップ：どちらも丸い胴ときれいな取っ手。縁の黒い線と柄も塗られたが、柄の中の小さな文字は崩れた
- 箱：どちらも正しい箱。高品質だけ、上のテープの線が出た
- 上の自作の絵より、よい出来だった。背景は、どちらの写真も自動で消えた

### Mac アプリ（任意）

- `mac_app/build.sh` で `~/Applications/Hunyuan3D.app` を作ります（Xcode のコマンドラインツールが要ります）
- 開くと裏で Web 画面を起動し、専用の窓（ブラウザのバーなし）で表示します
- 127.0.0.1:8080 だけで待ち受けます。Gradio の公開リンクは使いません
- 窓を閉じるとアプリが終わり、起動したサーバーも止まります。ログは `~/Library/Logs/Hunyuan3D.log`
- リポジトリの場所を覚えるので、リポジトリを移したら `mac_app/build.sh` を作り直してください
