# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
# Runs the simple-object test set (bench/make_test_objects.py) through run_mac.py / run_mv.py and records
# wall time and memory (from /usr/bin/time -l) for each step. Nothing is opened on screen.
# usage: bench/run_bench.py out_dir      (out_dir/inputs is made if missing)
import json
import os
import re
import subprocess
import sys
import time

from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(REPO, ".venv", "bin", "python")
OUT = os.path.abspath(sys.argv[1])
INPUTS = os.path.join(OUT, "inputs")
OBJECTS = ["mug", "box"]
VIEWS = ["front", "left", "back", "right"]
GB = 1024 ** 3


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(step_name, argv, env_extra, log_path, timeout=3600):
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", **env_extra)
    t = time.time()
    with open(log_path, "w") as f:
        try:
            p = subprocess.run(["/usr/bin/time", "-l", PY] + argv, cwd=REPO, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    wall = time.time() - t
    text = open(log_path, errors="replace").read()

    def num(pat):
        m = re.findall(pat, text)
        return float(m[-1]) if m else None

    rss = num(r"(\d+)\s+maximum resident set size")
    peak = num(r"(\d+)\s+peak memory footprint")
    res = {
        "step": step_name, "exit": code, "wall_s": round(wall),
        "shape_s": num(r"shape done (\d+)s"), "texture_s": num(r"texture done (\d+)s"),
        "faces_for_texture": num(r"faces for texture: (\d+)"),
        "max_rss_gb": round(rss / GB, 1) if rss else None,
        "peak_footprint_gb": round(peak / GB, 1) if peak else None,
        "log": os.path.relpath(log_path, OUT),
    }
    if code != 0:
        tail = [l for l in text.splitlines() if l.strip()][-3:]
        res["error_tail"] = tail
    log(f"{step_name}: {res}")
    return res


def preview(d):
    for name in ["textured.glb", "shape.glb"]:
        p = os.path.join(d, name)
        if os.path.exists(p):
            out = os.path.join(d, "preview.png")
            subprocess.run([PY, "bench/render_preview.py", p, out, "384"], cwd=REPO,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return out if os.path.exists(out) else None
    return None


def strip(obj, case_dirs):
    tiles = []
    src = Image.open(os.path.join(INPUTS, obj, "one.png")).convert("RGBA")
    bg = Image.new("RGBA", src.size, (245, 245, 245, 255))
    tiles.append(Image.alpha_composite(bg, src).convert("RGB").resize((384, 384)))
    for d in case_dirs:
        p = os.path.join(d, "preview.png")
        tiles.append(Image.open(p).convert("RGB") if os.path.exists(p)
                     else Image.new("RGB", (384, 384), (230, 230, 230)))
    w = Image.new("RGB", (384 * len(tiles), 384), (245, 245, 245))
    for i, t in enumerate(tiles):
        w.paste(t, (384 * i, 0))
    w.save(os.path.join(OUT, f"{obj}_strip.png"))


def predownload():
    from huggingface_hub import snapshot_download
    t = time.time()
    for repo, sub in [("tencent/Hunyuan3D-2", "hunyuan3d-dit-v2-0"),
                      ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"),
                      ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv")]:
        snapshot_download(repo_id=repo, allow_patterns=[f"{sub}/*"])
        log(f"downloaded {repo}/{sub}")
    return round(time.time() - t)


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(INPUTS, "box", "one.png")):
        subprocess.run([PY, "bench/make_test_objects.py", INPUTS], cwd=REPO, check=True)
    results = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": []}
    rpath = os.path.join(OUT, "results.json")

    def save():
        json.dump(results, open(rpath, "w"), indent=1, ensure_ascii=False)

    results["download_s"] = predownload()
    save()

    cases = []
    for hq in [False, True]:
        for multi in [False, True]:
            for obj in OBJECTS:
                cases.append((obj, multi, hq))

    for obj, multi, hq in cases:
        name = f"{obj}_{'4views' if multi else '1image'}_{'hq' if hq else 'turbo'}"
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        env = {"HQ": "1"} if hq else {}
        one = os.path.join(INPUTS, obj, "one.png")
        entry = {"case": name, "object": obj, "images": 4 if multi else 1, "hq": hq, "steps": []}
        if multi:
            views = [f"{v}={os.path.join(INPUTS, obj, v + '.png')}" for v in VIEWS]
            entry["steps"].append(run("shape (run_mv.py)", ["run_mv.py", d] + views, env,
                                      os.path.join(d, "shape.log")))
            if os.path.exists(os.path.join(d, "shape.glb")):
                # texture the multi-view shape, using the 3/4 image as the color reference
                entry["steps"].append(run("texture (run_mac.py)", ["run_mac.py", one, d], {},
                                          os.path.join(d, "texture.log")))
        else:
            entry["steps"].append(run("shape + texture (run_mac.py)", ["run_mac.py", one, d], env,
                                      os.path.join(d, "run.log")))
        entry["textured"] = os.path.exists(os.path.join(d, "textured.glb"))
        entry["preview"] = bool(preview(d))
        results["runs"].append(entry)
        save()

    for obj in OBJECTS:
        strip(obj, [os.path.join(OUT, f"{obj}_{m}_{q}") for q in ["turbo", "hq"] for m in ["1image", "4views"]])
    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    log("all done")


if __name__ == "__main__":
    main()
