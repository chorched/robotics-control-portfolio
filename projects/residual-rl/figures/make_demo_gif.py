"""GIF: impedance controller alone vs. residual PPO on top of it, tracking a 0.1 m circle on the torque-level Fetch arm.
usage (from the project folder, after training): python -m figures.make_demo_gif runs/residual_s0 figures/demo_tracking.gif"""
import os, sys; os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from residual_rl.residual import build_env
run, out = sys.argv[1], sys.argv[2]
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
model = PPO.load(os.path.join(run, "model.zip"), device="cpu")
vn = VecNormalize.load(os.path.join(run, "vecnormalize.pkl"), DummyVecEnv([lambda: build_env("residual")])); vn.training = False
frames = []
fig = plt.figure(figsize=(7.2, 3.2), dpi=100)
def add_sphere(scn, p, rgba, r=0.006):
    if scn.ngeom >= scn.maxgeom: return
    g = scn.geoms[scn.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [r, 0, 0], np.asarray(p, float), np.eye(3).ravel(), np.asarray(rgba, np.float32)); scn.ngeom += 1
for use_rl, lab, col in ((False, "Impedance controller alone", "#9aa5b1"), (True, "Impedance + residual PPO", "#257de0")):
    env = build_env("residual", "C0", "T1"); core = env.unwrapped
    obs, _ = env.reset(seed=3)
    R = mujoco.Renderer(core.model, 300, 380); cam = mujoco.MjvCamera(); cam.lookat[:] = core.x0; cam.distance = 0.75; cam.elevation = -30; cam.azimuth = 160
    ref = np.array([core.reference(t)[0] for t in np.linspace(0, 8, 120)])
    trail, errs, done, k = [], [], False, 0
    while not done:
        a = model.predict(vn.normalize_obs(obs), deterministic=True)[0] if use_rl else np.zeros(7)
        obs, _, term, trunc, info = env.step(a); done = term or trunc; k += 1
        trail.append(core.ee_pos()); errs.append(info["e_norm"] * 1000)
        if k % 4: continue
        R.update_scene(core.data, cam)
        for p in ref[::2]: add_sphere(R.scene, p, [0.95, 0.45, 0.1, 0.6], 0.004)
        for p in trail[-60::3]: add_sphere(R.scene, p, [0.1, 0.4, 0.9, 1.0], 0.005)
        img = R.render()
        fig.clf(); a0 = fig.add_axes([0, 0, 0.53, 1]); a0.imshow(img); a0.axis("off")
        a0.text(6, 16, lab, fontsize=8.5, color="white", bbox=dict(facecolor="black", alpha=0.55, lw=0))
        a1 = fig.add_axes([0.62, 0.18, 0.35, 0.68]); t = np.arange(len(errs)) / 50
        a1.plot(t, errs, color=col, lw=1.4); a1.set_xlim(0, 8); a1.set_ylim(0, 60)
        a1.set_xlabel("time (s)", fontsize=7); a1.set_ylabel("tracking error (mm)", fontsize=7)
        ss = np.sqrt(np.mean(np.square(errs[50:]))) if len(errs) > 50 else float("nan")
        a1.set_title(f"steady-state RMS {ss:.1f} mm" if len(errs) > 50 else "tracking error", fontsize=8)
        a1.tick_params(labelsize=6); a1.spines[["top", "right"]].set_visible(False)
        fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    print(lab, "e_rms_ss", np.sqrt(np.mean(np.square(errs[50:]))))
    frames += [frames[-1]] * 20
imageio.mimsave(out, frames, duration=0.08, loop=0); print(len(frames))
