r"""第 21.2 步 | Franka 单环境 GPU 回放与 CPU 对照。

在 C:\Robotic 中运行  .\.venv\Scripts\python.exe .\franka_warp_21_2.py --seed 42
先看 replay_gpu() 和 step_gpu()。控制器来自原有的 pickplace.py。
这里只把初始状态和每步的 8 个控制目标交给 GPU，运动过程中不回写物体位置。
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import warp as wp
import mujoco_warp as mjw
import pickplace as pp


class Recorder(pp.PickPlaceEnv):
    """记录原版 IK 在 CPU 上实际发送的控制量，并保存对照轨迹。"""
    def step(self, action):
        # 只重算抬升阶段的关节目标，保持原有的抓取点和终点。其余阶段不变。
        t = self.state["time"]
        if self.lift_seconds != 1.5 and 5.5 <= t < 7.5:
            if t == 5.5:
                self.grasp_q = action[:7].copy()
            s = pp.smooth(t, 5.5, self.lift_seconds)
            action = action.copy()
            action[:7] = self.grasp_q + s * (self.pre_q - self.grasp_q)
        result = super().step(action)
        self.actions.append(action.copy())
        self.reference.append(np.r_[self.state["tcp"], self.state["cube"]])
        return result


def record_cpu(env):
    env.actions, env.reference = [], []
    target = env.state["cube"].copy()
    target[2] = env.hover_z
    q = pp.solve_ik(env.model, env.data, target)
    if q is None:
        raise pp.EpisodeFailure("Approach IK failed")
    env.pre_q = q
    error = pp.run_motion(env, env.state, q, target, verbose=False)
    print(f"CPU | {len(env.actions)} steps | final max XY {error:.4f} mm", flush=True)
    return np.asarray(env.actions, dtype=np.float32), np.asarray(env.reference)


def step_gpu(model, data, gravity):
    """GPU 的一个物理步。临时状态 gravity 的关节速度始终为零。"""
    wp.copy(gravity.qpos, data.qpos)
    mjw.kinematics(model, gravity)
    mjw.com_pos(model, gravity)
    mjw.com_vel(model, gravity)
    mjw.rne(model, gravity)  # 速度为零时，偏置力只包含重力项
    # 单环境专用。只复制前 7 个手臂关节，不给夹爪或方块施力。
    wp.copy(data.qfrc_applied, gravity.qfrc_bias, count=7)
    mjw.step(model, data)
    mjw.forward(model, data)  # 对齐当前帧的 TCP、方块和接触状态


def replay_gpu(env, actions):
    """复制 reset 后的模型和状态，回放控制序列，保存每一帧用于检查。"""
    m = env.model
    size = dict(nworld=1, nconmax=64, njmax=256)
    model = mjw.put_model(m)
    data = mjw.put_data(m, env.data, **size)
    gravity = mjw.make_data(m, **size)
    gravity.qvel.zero_()
    if not data.qpos.device.is_cuda:
        raise RuntimeError("CUDA device required")
    print("GPU |", data.qpos.device, "| qpos", data.qpos.shape,
          "qvel", data.qvel.shape, "ctrl", data.ctrl.shape, flush=True)
    print("Loading simulation kernels. The first run can take several minutes.", flush=True)
    mjw.forward(model, data)
    for gpu, cpu in [(data.qpos, env.data.qpos), (data.qvel, env.data.qvel),
                     (data.ctrl, env.data.ctrl), (data.site_xpos, env.data.site_xpos),
                     (data.xpos, env.data.xpos)]:
        np.testing.assert_allclose(gpu.numpy()[0], cpu, rtol=0, atol=1e-6)

    # 单独预热一次。捕获后，实际场景仍从第 0 步开始。
    warm = mjw.put_data(m, env.data, **size)
    step_gpu(model, warm, gravity)
    wp.synchronize_device()
    np.testing.assert_allclose(warm.qfrc_applied.numpy()[0, :7],
                               env.data.qfrc_bias[:7], atol=2e-5)
    np.testing.assert_array_equal(warm.qfrc_applied.numpy()[0, 7:], 0.0)
    with wp.ScopedCapture() as capture:
        step_gpu(model, data, gravity)

    # CUDA Graph 只记录一个物理步。循环时每帧传入新的控制量。
    ctrl = wp.array(actions, dtype=wp.float32)
    arrays = (data.qpos, data.qvel, data.site_xpos, data.nacon, data.nefc,
              data.contact.geom, data.contact.dist)
    log = [wp.empty((len(actions), a.size), dtype=a.dtype) for a in arrays]
    for i in range(len(actions)):
        wp.copy(data.ctrl, ctrl, src_offset=i * m.nu, count=m.nu)
        wp.capture_launch(capture.graph)
        for a, buf in zip(arrays, log):
            wp.copy(buf, a, dest_offset=i * a.size, count=a.size)

    wp.synchronize_device()
    if log[3].numpy().max() > data.naconmax or log[4].numpy().max() > data.njmax:
        raise RuntimeError("Contact or constraint buffer overflow")
    return [a.numpy() for a in log]


def check_replay(env, log, ref):
    """按物理步逐帧检查接触，避免 float32 的时间累计误差改变阶段边界。"""
    m = env.model
    q, v, sites, ncon, _, pairs, dist = log
    if any(not np.isfinite(a).all() for a in (q, v, sites)):
        raise RuntimeError("Non-finite GPU state")
    t = np.round(np.arange(1, len(q) + 1) * env.dt, 8)
    tcp = sites[:, m.site("tcp").id]
    goal = sites[:, m.site("goal").id, :2]
    cube = q[:, 9:12]  # 7 个机械臂关节、2 个手指关节之后是方块自由关节
    xy = np.linalg.norm(cube[:, :2] - goal, axis=1)
    z = cube[:, 2]
    np.testing.assert_allclose(goal, np.broadcast_to(env.hover_pos[:2], goal.shape), atol=1e-6)

    # 只检查有效的接触对。与原 cube_contacts 一样，要求距离 <= 0。
    mask = (np.arange(pairs.shape[1])[None, :] < ncon) & (dist <= 0)
    frames = np.nonzero(mask)[0]
    a, b = m.geom_bodyid[pairs[mask]].T
    cid = m.body("cube").id
    other = np.where(a == cid, b, np.where(b == cid, a, -1))

    def touching(body_id):
        flags = np.zeros(len(t), dtype=bool)
        flags[frames[other == body_id]] = True
        return flags

    floor = touching(0)
    left = touching(m.body("left_finger").id)
    right = touching(m.body("right_finger").id)
    both, free = left & right, ~(left | right)
    z0 = z[t == 2.5].item()
    final = t >= 16.5
    peak_xy = xy[final].max() * 1000
    tcp_error = np.linalg.norm(tcp - ref[:, :3], axis=1).max() * 1000
    cube_error = np.linalg.norm(cube - ref[:, 3:], axis=1).max() * 1000
    print(f"GPU | {len(t)} steps | final max XY {peak_xy:.4f} mm")
    print(f"Peak CPU-GPU difference | TCP {tcp_error:.4f} mm | cube {cube_error:.4f} mm")

    settled = (np.linalg.norm(v[:, 9:12], axis=1) < .005) & (np.linalg.norm(v[:, 12:15], axis=1) < .05)
    clear = (np.linalg.norm(tcp - env.hover_pos, axis=1) < .003) & (q[:, 7:9].sum(axis=1) > .075)
    checks = [
        ("ready", t == 2.5, floor & (np.linalg.norm(tcp - np.r_[cube[0, :2], env.hover_z], axis=1) <= .003)),
        ("grip", (t >= 5.5) & (t < 13.5), both),
        ("carry", (t >= 7.5) & (t < 11.5), ~floor & (z - z0 >= .08)),
        ("touchdown", t == 13.5, both & floor & (xy < .005)),
        ("release", t >= 14.5, free & floor),
        ("final", final, free & floor & (xy < .005) & settled & clear & (abs(z - z0) < .001)),
    ]
    for phase, window, ok in checks:
        if not window.any():
            raise RuntimeError(f"Missing phase {phase}")
        bad = np.flatnonzero(window & ~ok)
        if len(bad):
            i = bad[0]
            raise pp.EpisodeFailure(
                f"{phase} failed at {t[i]:.3f}s ({len(bad)} samples), "
                f"left={left[i]} right={right[i]} floor={floor[i]}"
            )
    print("PASS | grip, carry, release and final placement")


def run(seed, lift_seconds=1.8):
    env = Recorder()
    env.lift_seconds = lift_seconds
    env.reset(seed)
    print(f"Seed {seed} | lift {lift_seconds:.1f} s | {wp.get_device('cuda:0').name}", flush=True)
    actions, reference = record_cpu(env)
    env.reset(seed)  # 先重置，再上传。目标位置在 model 中，方块状态在 data 中。
    with wp.ScopedDevice("cuda:0"):
        results = replay_gpu(env, actions)
    check_replay(env, results, reference)


def main():
    parser = argparse.ArgumentParser(description="Compare Franka IK on CPU with a single-world GPU replay.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lift-seconds", type=float, choices=[1.5, 1.8], default=1.8,
                        help="1.5 for the original timing, 1.8 for a gentler lift.")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    os.environ.setdefault("WARP_CACHE_PATH", str(Path(sys.prefix) / "warp-cache"))
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    if not wp.is_cuda_available():
        raise RuntimeError("CUDA is unavailable. No CPU fallback.")
    run(args.seed, args.lift_seconds)


if __name__ == "__main__":
    try:
        main()
    except pp.EpisodeFailure as error:
        raise SystemExit(f"FAIL | {error}") from error
