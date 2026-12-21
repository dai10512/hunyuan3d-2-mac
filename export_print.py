# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
"""Make 3D-print (STL) and game (low-poly GLB) versions of a shape.

usage: export_print.py shape.glb out_dir [game_faces]
"""
import os
import sys

import trimesh

src, out_dir = sys.argv[1], sys.argv[2]
game_faces = int(sys.argv[3]) if len(sys.argv) > 3 else 50000
os.makedirs(out_dir, exist_ok=True)

mesh = trimesh.load(src, force="mesh")
parts = mesh.split(only_watertight=False)
mesh = max(parts, key=lambda m: len(m.faces))  # drop floating bits
mesh.merge_vertices()
mesh.update_faces(mesh.nondegenerate_faces())
mesh.remove_unreferenced_vertices()
trimesh.repair.fix_normals(mesh)
trimesh.repair.fill_holes(mesh)
mesh.apply_translation(-mesh.bounds.mean(axis=0))
mesh.apply_scale(150.0 / mesh.extents.max())  # longest side = 150 mm
print(f"parts={len(parts)} faces={len(mesh.faces)} watertight={mesh.is_watertight} "
      f"size_mm={mesh.extents.round(1).tolist()}", flush=True)
mesh.export(os.path.join(out_dir, "print.stl"))

game = mesh.simplify_quadric_decimation(face_count=game_faces)
print(f"game faces={len(game.faces)}", flush=True)
game.export(os.path.join(out_dir, "game.glb"))
