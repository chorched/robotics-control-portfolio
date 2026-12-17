"""GIF: admittance force control on the calibrated SO-101, below and above the derived delay stability limit.
usage (from the project folder): python -m figures.make_demo_gif <SO101>/so101_new_calib.xml figures/demo_admittance.gif"""
import os, sys; os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from servo_compliance import press as P
xml, out = sys.argv[1], sys.argv[2]
rig = P.PressRig(xml, 300.0); keff = rig.measure_keff(); s = rig.sim
m = s.m; m.vis.headlight.ambient[:] = 0.45; m.vis.headlight.diffuse[:] = 0.6
for i in range(m.ngeom):
    if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX: m.geom_rgba[i] = [0.2, 0.5, 0.9, 1]
    if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE: m.geom_rgba[i] = [0.9, 0.3, 0.1, 1]
opt = mujoco.MjvOption(); opt.geomgroup[:] = 1
R = mujoco.Renderer(m, 300, 400); cam = mujoco.MjvCamera(); cam.lookat[:] = [0.12, 0, 0.27]; cam.distance = 0.62; cam.elevation = -8; cam.azimuth = 100
frames = []; st = {"k": 0, "F": [], "label": ""}
orig = s.step
fig = plt.figure(figsize=(4.0 + 3.2, 3.0), dpi=100)
def step(q_cmd):
    orig(q_cmd); st["k"] += 1; st["F"].append(s.f_true())
    if st["k"] % 3: return
    R.update_scene(s.d, cam, opt); img = R.render()
    fig.clf(); a0 = fig.add_axes([0, 0, 0.55, 1]); a0.imshow(img); a0.axis("off")
    a0.text(8, 18, st["label"], fontsize=8.5, color="white", bbox=dict(facecolor="black", alpha=0.55, lw=0))
    a1 = fig.add_axes([0.62, 0.17, 0.35, 0.7]); F = np.array(st["F"]); t = np.arange(len(F)) * P.DT
    a1.plot(t, F, color="#257de0", lw=1.2); a1.axhline(P.F_D, color="#e0662a", ls="--", lw=1)
    a1.set_xlim(0, 10); a1.set_ylim(-0.5, 6); a1.set_xlabel("time (s)", fontsize=7); a1.set_ylabel("contact force (N)", fontsize=7)
    a1.set_title("force vs. 2 N target", fontsize=8); a1.tick_params(labelsize=6); a1.spines[["top", "right"]].set_visible(False)
    fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
s.step = step
for g, lab in ((0.5, "g = 0.5 < limit 1 (1-sample delay): settles"), (1.2, "g = 1.2 > limit 1: sustained oscillation")):
    st.update(F=[], label=lab, k=0)
    r = rig.run(keff * P.DT / g, 1, "E1", seed=1)
    print(g, {k: v for k, v in r.items() if k != "trace"})
    frames += [frames[-1]] * 15
imageio.mimsave(out, frames, duration=0.06, loop=0); print(len(frames))
