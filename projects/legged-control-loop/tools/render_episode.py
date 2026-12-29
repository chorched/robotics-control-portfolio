"""Animation of an episode written by record_episode: contact forces of the simulator, centre of mass predicted by the
MPC, and the estimated against the true sideways speed. Needs mujoco, numpy, Pillow and ffmpeg.

python tools/render_episode.py SCENE.xml EPISODE.csv OUT.gif FONT.ttf
"""
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE, CSV, OUT, FONT = sys.argv[1:5]
W, H, SS, FPS = 720, 480, 2, 20
START, END, SLOW = 2.0, 9.4, 4  # [s], slow motion factor
ORANGE, CYAN, WHITE, GREY = (255, 170, 60), (70, 215, 255), (240, 244, 248), (150, 165, 180)
TEXT = {
    "title": "Trot on estimated states: MPC + whole-body control", "sub": "Simulation, flat floor. Sensor errors are assumed values.",
    "force": "contact force on each foot", "path": "centre of mass, next 0.5 s, predicted by the MPC", "push": "sideways push: 1.5 m/s added in 0.1 s",
    "slow": "slow motion 1/4", "plot": "sideways speed [m/s]", "true": "true", "est": "estimated",
}
font = lambda s: ImageFont.truetype(FONT, s * SS)

a = np.loadtxt(CSV, delimiter=",")
t, qpos, qvel, tau, push = a[:, 0], a[:, 1:20], a[:, 20:38], a[:, 38:50], a[:, 50]
est_p, est_q, est_v, com = a[:, 51:54], a[:, 54:58], a[:, 58:61], a[:, 61:91].reshape(-1, 10, 3)
pushed = t[push != 0]

m = mujoco.MjModel.from_xml_path(SCENE)
m.vis.global_.offwidth, m.vis.global_.offheight = W * SS, H * SS
m.opt.timestep = 0.002
m.mat_reflectance[:] = 0
m.mat_texrepeat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")] = 2  # larger tiles: a smaller file
m.actuator_gainprm[:] = 0  # the torque goes in through qfrc_applied
m.actuator_biasprm[:] = 0
m.dof_damping[6:] = 0
m.dof_frictionloss[6:] = 0
m.dof_armature[6:] = 0.05
feet = [g for g in range(m.ngeom) if m.geom_priority[g] == 1]
for g in feet:
    m.geom_friction[g, 0] = 0.6
assert len(feet) == 4
d = mujoco.MjData(m)
cam = mujoco.MjvCamera()
cam.azimuth, cam.elevation, cam.distance = 128, -14, 2.8
renderer = mujoco.Renderer(m, H * SS, W * SS)


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def projector(scene):
    """World points to pixels, for the camera of the rendered scene."""
    c = scene.camera[0], scene.camera[1]
    pos = (np.array(c[0].pos) + np.array(c[1].pos)) / 2
    fwd, up = np.array(c[0].forward), np.array(c[0].up)
    right = np.cross(fwd, up)
    f = H * SS / 2 * c[0].frustum_near / c[0].frustum_top

    def project(p):
        r = np.asarray(p) - pos
        z = r @ fwd
        return np.stack([W * SS / 2 + f * (r @ right) / z, H * SS / 2 - f * (r @ up) / z], -1)
    return project


def arrow(draw, a, b, color, width):
    a, b = np.asarray(a), np.asarray(b)
    n = np.linalg.norm(b - a)
    if n < 4 * SS:
        return
    u = (b - a) / n
    s = np.array([-u[1], u[0]])
    head = min(9 * SS, n)
    draw.line([tuple(a), tuple(b - u * head * 0.8)], fill=color, width=width)
    draw.polygon([tuple(b), tuple(b - u * head + s * head * 0.45), tuple(b - u * head - s * head * 0.45)], fill=color)


def contact_forces(i):
    d.qpos[:], d.qvel[:], d.qfrc_applied[6:] = qpos[i], qvel[i], tau[i]
    d.xfrc_applied[:, 1] = m.body_mass * push[i]
    mujoco.mj_forward(m, d)
    out = np.zeros((4, 3))
    for k in range(d.ncon):
        c = d.contact[k]
        for f, g in enumerate(feet):
            if g in (c.geom1, c.geom2):
                w = np.zeros(6)
                mujoco.mj_contactForce(m, d, k, w)
                out[f] += c.frame.reshape(3, 3).T @ w[:3] * (1 if c.geom2 == g else -1)
    return out


def frame(i, slow):
    force = contact_forces(i)
    cam.lookat[:] = [np.interp(t[i], t, qpos[:, 0]), look_y[i], 0.34]
    renderer.update_scene(d, cam)
    project = projector(renderer.scene)
    img = Image.fromarray(renderer.render()).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    for f, g in enumerate(feet):
        if force[f, 2] > 5:
            p = d.geom_xpos[g] - [0, 0, 0.02]
            q = project(np.stack([p, p + force[f] / 900]))
            arrow(draw, q[0], q[1], ORANGE, 4 * SS)
    # The estimator has drifted a little from the true position and heading: draw relative to the base.
    e = yaw(qpos[i, 3:7]) - yaw(est_q[i])
    R = np.array([[np.cos(e), -np.sin(e), 0], [np.sin(e), np.cos(e), 0], [0, 0, 1]])
    path = project(np.vstack([d.subtree_com[1], (com[i] - est_p[i]) @ R.T + qpos[i, :3]]))
    draw.line([tuple(p) for p in path], fill=CYAN, width=3 * SS, joint="curve")
    for p in path[1:]:
        r = 3 * SS
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=CYAN)

    draw.rectangle([0, 0, W * SS, 52 * SS], fill=(12, 20, 30, 205))
    draw.text((14 * SS, 7 * SS), TEXT["title"], font=font(17), fill=WHITE)
    draw.text((14 * SS, 30 * SS), TEXT["sub"], font=font(12), fill=GREY)
    draw.text(((W - 14) * SS, 9 * SS), f"t = {t[i]:.2f} s", font=font(14), fill=WHITE, anchor="ra")
    if slow:
        draw.text(((W - 14) * SS, 30 * SS), TEXT["slow"], font=font(12), fill=ORANGE, anchor="ra")
    if pushed[0] <= t[i] <= pushed[-1] + 0.25:
        draw.text((W * SS / 2, 72 * SS), TEXT["push"], font=font(16), fill=(255, 110, 110), anchor="ma")
    # legend and plot
    top = H - 104
    draw.rectangle([0, top * SS, W * SS, H * SS], fill=(12, 20, 30, 205))
    arrow(draw, (24 * SS, (top + 40) * SS), (24 * SS, (top + 14) * SS), ORANGE, 4 * SS)
    draw.text((42 * SS, (top + 18) * SS), TEXT["force"], font=font(13), fill=WHITE)
    draw.line([(12 * SS, (top + 68) * SS), (36 * SS, (top + 68) * SS)], fill=CYAN, width=3 * SS)
    for x in (14, 24, 34):
        draw.ellipse([(x - 3) * SS, (top + 65) * SS, (x + 3) * SS, (top + 71) * SS], fill=CYAN)
    draw.text((42 * SS, (top + 59) * SS), TEXT["path"], font=font(13), fill=WHITE)
    x0, x1, y0, y1 = 430, W - 16, top + 26, H - 12
    lim = 1.6
    X = lambda s: (x0 + (s - START) / (END - START) * (x1 - x0)) * SS
    Y = lambda v: ((y0 + y1) / 2 - v / lim * (y1 - y0) / 2) * SS
    draw.line([(x0 * SS, Y(0)), (x1 * SS, Y(0))], fill=GREY + (110,), width=SS)
    for v in (-1, 1):
        draw.text(((x0 - 6) * SS, Y(v)), f"{v:+d}", font=font(11), fill=GREY, anchor="rm")
    draw.text(((x0 - 6) * SS, Y(0)), "0", font=font(11), fill=GREY, anchor="rm")
    draw.text((x0 * SS, (top + 6) * SS), TEXT["plot"], font=font(12), fill=GREY)
    draw.text((x1 * SS, (top + 6) * SS), TEXT["est"], font=font(12), fill=CYAN, anchor="ra")
    draw.text(((x1 - 72) * SS, (top + 6) * SS), TEXT["true"], font=font(12), fill=WHITE, anchor="ra")
    shown = (t >= START) & (t <= t[i])
    for v, color, width in ((lateral_true, WHITE, 6 * SS), (lateral_est, CYAN, 2 * SS)):
        pts = [(X(s), Y(y)) for s, y in zip(t[shown], v[shown])]
        if len(pts) > 1:
            draw.line(pts, fill=color, width=width, joint="curve")
    return img.resize((W, H), Image.LANCZOS)


def lateral(v, q):
    y = np.array([yaw(k) for k in q])
    return -np.sin(y) * v[:, 0] + np.cos(y) * v[:, 1]


lateral_true, lateral_est = lateral(qvel[:, :3], qpos[:, 3:7]), lateral(est_v, est_q)
kernel = np.ones(61) / 61
look_y = np.convolve(np.pad(qpos[:, 1], 30, mode="edge"), kernel, mode="valid")
slow_from, slow_to = pushed[0] - 0.1, pushed[0] + 1.0
index, s = [], START
while s < END:
    slow = slow_from <= s < slow_to
    index.append((min(int(round(s / 0.01)), len(t) - 1), slow))
    s += 1 / FPS / (SLOW if slow else 1)
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-vf", "scale=600:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", OUT]
pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for i, slow in index:
    pipe.stdin.write(frame(i, slow).tobytes())
pipe.stdin.close()
if pipe.wait():
    sys.exit("ffmpeg failed")
print(f"{len(index)} frames, {len(index) / FPS:.1f} s")
