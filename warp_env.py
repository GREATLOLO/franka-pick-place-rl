"""第 23 步：MuJoCo-Warp 并行环境。

一次 step 同时推进 nworld 个机器人。物理由 MuJoCo-Warp 计算（backend="cpu" 时用 CPU MuJoCo），
IK、阶段判定、奖励和最终验收是 pickplace.py 中单环境逻辑的批量版本，标准完全相同。
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

import pickplace as pp

SUBSTEPS = 10           # 每次策略决策对应的物理步数
LEFT, RIGHT, GROUND = 1, 2, 4


# ===== GPU 物理 =====
class WarpBatchPhysics:
    """每次调用推进 10 个物理步，并返回沿途每一步的状态。"""

    def __init__(self, model, nworld, device=None):
        os.environ.setdefault("WARP_CACHE_PATH", str(Path(sys.prefix) / "warp-cache"))
        import mujoco_warp as mjw
        import warp as wp

        wp.init()
        if device is None:
            if not wp.is_cuda_available():
                raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver.")
            device = "cuda:0"
        self.wp, self.device, self.nworld = wp, wp.get_device(device), nworld
        tcp = model.site("tcp").id
        cube = model.body("cube").id
        # 每个 geom 对应的接触标记：左指 1，右指 2，地面 4，方块自身 8
        code = np.zeros(model.ngeom, dtype=np.int32)
        for name, value in (("left_finger", LEFT), ("right_finger", RIGHT), ("world", GROUND)):
            code[model.geom_bodyid == model.body(name).id] = value
        code[model.geom_bodyid == cube] = 8

        @wp.kernel
        def set_control(step: int, start: wp.array2d(dtype=float), target: wp.array2d(dtype=float),
                        ctrl: wp.array2d(dtype=float)):
            w, i = wp.tid()
            s = float(step + 1) / float(SUBSTEPS)
            ctrl[w, i] = start[w, i] + s * (target[w, i] - start[w, i])

        @wp.kernel
        def compensate(bias: wp.array2d(dtype=float), force: wp.array2d(dtype=float)):
            w, i = wp.tid()
            force[w, i] = bias[w, i]

        @wp.kernel
        def record(step: int, tcp_id: int, qpos: wp.array2d(dtype=float),
                   site: wp.array2d(dtype=wp.vec3), nefc: wp.array(dtype=int),
                   qpos_log: wp.array3d(dtype=float), tcp_log: wp.array2d(dtype=wp.vec3),
                   touch_log: wp.array2d(dtype=int), nefc_log: wp.array2d(dtype=int)):
            w = wp.tid()
            for i in range(16):
                qpos_log[step, w, i] = qpos[w, i]
            tcp_log[step, w] = site[w, tcp_id]
            touch_log[step, w] = 0
            nefc_log[step, w] = nefc[w]

        @wp.kernel
        def record_velocity(step: int, qvel: wp.array2d(dtype=float),
                            qvel_log: wp.array3d(dtype=float)):
            w, i = wp.tid()
            qvel_log[step, w, i] = qvel[w, i]

        @wp.kernel
        def record_contacts(step: int, ncon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i),
                            dist: wp.array(dtype=float), world: wp.array(dtype=int),
                            codes: wp.array(dtype=int), ncon_log: wp.array(dtype=int),
                            touch_log: wp.array2d(dtype=int)):
            c = wp.tid()
            if c == 0:
                ncon_log[step] = ncon[0]
            if c >= ncon[0] or dist[c] > 0.0 or geom[c][0] < 0 or geom[c][1] < 0:
                return
            a = codes[geom[c][0]]
            b = codes[geom[c][1]]
            if a == 8 and b != 8:
                wp.atomic_or(touch_log, step, world[c], b)
            elif b == 8 and a != 8:
                wp.atomic_or(touch_log, step, world[c], a)

        @wp.kernel
        def write_state(mask: wp.array(dtype=int), new_qpos: wp.array2d(dtype=float),
                        new_qvel: wp.array2d(dtype=float), qpos: wp.array2d(dtype=float),
                        qvel: wp.array2d(dtype=float), warmstart: wp.array2d(dtype=float)):
            w = wp.tid()
            if mask[w] == 0:
                return
            for i in range(16):
                qpos[w, i] = new_qpos[w, i]
            for i in range(15):
                qvel[w, i] = new_qvel[w, i]
                warmstart[w, i] = 0.0

        self.write_state = write_state
        with wp.ScopedDevice(self.device), wp.ScopedLogLevel(wp.LOG_WARNING):
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
            mujoco.mj_forward(model, data)
            size = dict(nworld=nworld, nconmax=48, njmax=256)
            m = mjw.put_model(model)
            self.d = d = mjw.put_data(model, data, **size)
            gravity = mjw.make_data(model, **size)
            gravity.qvel.zero_()
            self.njmax, self.naconmax = d.njmax, d.naconmax

            self.start = wp.zeros((nworld, 8), dtype=float)
            self.target = wp.zeros((nworld, 8), dtype=float)
            codes = wp.array(code, dtype=int)
            logs = [wp.zeros((SUBSTEPS, nworld, 16), dtype=float),
                    wp.zeros((SUBSTEPS, nworld, 15), dtype=float),
                    wp.zeros((SUBSTEPS, nworld), dtype=wp.vec3),
                    wp.zeros((SUBSTEPS, nworld), dtype=int),
                    wp.zeros((SUBSTEPS, nworld), dtype=int),
                    wp.zeros(SUBSTEPS, dtype=int)]
            self.logs = logs

            def substep(k):
                wp.launch(set_control, dim=(nworld, 8), inputs=[k, self.start, self.target, d.ctrl])
                # 只对机械臂的 7 个关节补偿重力，方块只受重力与接触力影响
                wp.copy(gravity.qpos, d.qpos)
                mjw.kinematics(m, gravity)
                mjw.com_pos(m, gravity)
                mjw.com_vel(m, gravity)
                mjw.rne(m, gravity)
                wp.launch(compensate, dim=(nworld, 7), inputs=[gravity.qfrc_bias, d.qfrc_applied])
                mjw.step(m, d)
                nefc = d.nefc
                wp.launch(record_velocity, dim=(nworld, 15), inputs=[k, d.qvel, logs[1]])
                # 更新到新位置，取得 TCP 和接触
                mjw.kinematics(m, d)
                mjw.com_pos(m, d)
                mjw.collision(m, d)
                wp.launch(record, dim=nworld, inputs=[k, tcp, d.qpos, d.site_xpos, nefc,
                                                      logs[0], logs[2], logs[3], logs[4]])
                wp.launch(record_contacts, dim=d.naconmax,
                          inputs=[k, d.nacon, d.contact.geom, d.contact.dist, d.contact.worldid,
                                  codes, logs[5], logs[3]])

            def advance():
                for k in range(SUBSTEPS):
                    substep(k)

            self.advance, self.graph = advance, None
            if self.device.is_cuda:
                substep(0)      # 预热，编译 kernel。之后的 reset 会覆盖状态
                with wp.ScopedCapture() as capture:
                    advance()
                self.graph = capture.graph

    def write(self, mask, qpos, qvel):
        wp = self.wp
        with wp.ScopedDevice(self.device):
            wp.launch(self.write_state, dim=self.nworld, inputs=[
                wp.array(mask.astype(np.int32), dtype=int),
                wp.array(qpos.astype(np.float32), dtype=float),
                wp.array(qvel.astype(np.float32), dtype=float),
                self.d.qpos, self.d.qvel, self.d.qacc_warmstart])

    def run(self, start, target):
        wp = self.wp
        with wp.ScopedDevice(self.device):
            self.start.assign(start.astype(np.float32))
            self.target.assign(target.astype(np.float32))
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.advance()
            qpos, qvel, tcp, touch, nefc, ncon = [log.numpy() for log in self.logs]
        if ncon.max() > self.naconmax or nefc.max() > self.njmax:
            raise RuntimeError("Warp contact or constraint buffer overflow")
        if not (np.isfinite(qpos).all() and np.isfinite(qvel).all()):
            raise RuntimeError("Non-finite Warp state")
        return qpos.astype(np.float64), qvel.astype(np.float64), tcp.astype(np.float64), touch


# ===== CPU 物理：没有 GPU 时使用，或用来和 Warp 对照 =====
class MujocoBatchPhysics:
    def __init__(self, model, nworld, threads=None):
        self.model, self.nworld = model, nworld
        self.data = [mujoco.MjData(model) for _ in range(nworld)]
        self.gravity = [mujoco.MjData(model) for _ in range(nworld)]
        self.tcp = model.site("tcp").id
        self.code = np.zeros(model.ngeom, dtype=np.int64)
        for name, value in (("left_finger", LEFT), ("right_finger", RIGHT),
                            ("world", GROUND), ("cube", 8)):
            self.code[model.geom_bodyid == model.body(name).id] = value
        self.threads = threads or min(8, os.cpu_count() or 1)
        self.pool = ThreadPoolExecutor(self.threads)

    def write(self, mask, qpos, qvel):
        for i in np.flatnonzero(mask):
            d = self.data[i]
            mujoco.mj_resetData(self.model, d)
            d.qpos[:], d.qvel[:] = qpos[i], qvel[i]

    def _run_worlds(self, worlds, start, target, qpos, qvel, tcp, touch):
        m = self.model
        for i in worlds:
            d, g = self.data[i], self.gravity[i]
            step = (target[i] - start[i]) / SUBSTEPS
            for k in range(SUBSTEPS):
                d.ctrl[:] = start[i] + (k + 1) * step
                g.qpos[:] = d.qpos
                mujoco.mj_kinematics(m, g)
                mujoco.mj_comPos(m, g)
                mujoco.mj_comVel(m, g)
                mujoco.mj_rne(m, g, 0, g.qfrc_bias)
                d.qfrc_applied[:7] = g.qfrc_bias[:7]
                mujoco.mj_step(m, d)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_collision(m, d)
                qpos[k, i], qvel[k, i], tcp[k, i] = d.qpos, d.qvel, d.site_xpos[self.tcp]
                if d.ncon:
                    pair = self.code[d.contact.geom[d.contact.dist <= 0]]
                    bits = pair[(pair == 8).any(axis=1)].sum(axis=1) - 8
                    touch[k, i] = np.bitwise_or.reduce(bits, initial=0)

    def run(self, start, target):
        n = self.nworld
        logs = (np.zeros((SUBSTEPS, n, 16)), np.zeros((SUBSTEPS, n, 15)),
                np.zeros((SUBSTEPS, n, 3)), np.zeros((SUBSTEPS, n), dtype=np.int64))
        jobs = [self.pool.submit(self._run_worlds, range(t, n, self.threads), start, target, *logs)
                for t in range(self.threads)]
        for job in jobs:
            job.result()
        return logs


# ===== 批量 IK =====
class BatchIK:
    """solve_ik() 的批量版本：同样的误差、同样的更新公式和收敛条件。"""

    def __init__(self, model):
        chain, body = [], model.site("tcp").bodyid[0]
        while body:
            chain.insert(0, body)
            body = model.body_parentid[body]
        self.links = []
        for body in chain:
            joint = model.body_jntadr[body]
            self.links.append((
                model.body_pos[body].copy(), self._matrix(model.body_quat[body]),
                None if joint < 0 else (joint, model.jnt_pos[joint].copy(), model.jnt_axis[joint].copy()),
            ))
        self.site_pos = model.site("tcp").pos.copy()
        self.site_R = self._matrix(model.site("tcp").quat)
        self.low, self.high = model.jnt_range[:7].T.copy()

    @staticmethod
    def _matrix(quat):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=np.float64))
        return R.reshape(3, 3)

    def forward(self, q, jacobian=False):
        n = len(q)
        R, p = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
        axes, anchors = np.zeros((n, 7, 3)), np.zeros((n, 7, 3))
        for pos, rot, joint in self.links:
            p = p + R @ pos
            R = R @ rot
            if joint is not None:
                j, offset, axis = joint
                anchor = p + R @ offset
                axes[:, j], anchors[:, j] = R @ axis, anchor
                K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                s, c = np.sin(q[:, j])[:, None, None], np.cos(q[:, j])[:, None, None]
                R = R @ (np.eye(3) + s * K + (1 - c) * (K @ K))
                p = anchor - R @ offset
        tcp = p + R @ self.site_pos
        R = R @ self.site_R
        if not jacobian:
            return tcp, R
        linear = np.cross(axes, tcp[:, None] - anchors)
        return tcp, R, np.concatenate([linear, axes], axis=2).transpose(0, 2, 1)

    def solve(self, q0, target, target_R, pos_tol=5e-5):
        """返回 (关节角, 是否收敛)。"""
        q, ok = q0.copy(), np.zeros(len(q0), dtype=bool)
        active = np.arange(len(q0))
        for i in range(101):
            tcp, R, J = self.forward(q[active], jacobian=True)
            pos_error = target[active] - tcp
            D = target_R @ R.transpose(0, 2, 1)
            # 旋转误差：轴角向量
            v = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1)
            sine = np.linalg.norm(v, axis=1)
            angle = np.arctan2(sine, np.trace(D, axis1=1, axis2=2) - 1.0)
            rot_error = v * np.where(sine > 1e-9, angle / np.maximum(sine, 1e-9), 0.5)[:, None]
            done = (np.linalg.norm(pos_error, axis=1) < pos_tol) & (angle < 0.001)
            ok[active[done]] = True
            if done.all() or i == 100:
                break
            active, J = active[~done], J[~done]
            error = np.concatenate([pos_error, rot_error], axis=1)[~done]
            dq = np.einsum("nij,nj->ni", np.linalg.pinv(J), error)
            q[active] = np.clip(q[active] + 0.5 * dq, self.low, self.high)
        return q, ok


# ===== 并行环境 =====
class WarpPickPlaceVecEnv(VecEnv):
    """nworld 个 PickPlaceGymEnv 的并行版本，可直接交给 Stable-Baselines3。

    max_decisions：只用于训练，提前截断 Episode，把更多数据用在拾放动作上。
    staged_starts：只用于训练，以这个概率从任务中途开始，同时练习每个阶段。
    auto_reset=False 用于评估：Episode 结束后停住，不再重新开始。
    """

    PROGRESS = ("steps", "grasp_steps", "grasp_rewarded", "lift_rewarded", "lifted", "placed",
                "place_pending", "place_steps", "place_rewarded", "stable", "max_error_mm", "rest_z")
    STATE = ("qpos", "qvel", "ctrl", "tcp", "touch", "goal_xy")

    def __init__(self, nworld, *, seed=0, max_decisions=None, staged_starts=0.0,
                 auto_reset=True, backend="warp", device=None, physics=None):
        self.model = model = pp.build_model()
        super().__init__(
            nworld,
            gym.spaces.Box(-np.inf, np.inf, shape=(46,), dtype=np.float32),
            gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
        )
        self.physics = physics or (
            WarpBatchPhysics(model, nworld, device) if backend == "warp"
            else MujocoBatchPhysics(model, nworld))
        self.ik = BatchIK(model)
        self.rng = np.random.default_rng(seed)
        self.max_decisions, self.staged_starts = max_decisions, staged_starts
        self.auto_reset = auto_reset
        self.dt = float(model.opt.timestep)
        self.horizon = round(17.5 / self.dt)
        self.required_grasp_steps = int(np.ceil(0.1 / self.dt))
        half = model.geom("cube_geom").size
        self.cube_width, self.cube_half, self.hover_z = 2 * half[0], half[2], 2 * half[2] + 0.10
        self.ctrl_low, self.ctrl_high = model.actuator_ctrlrange.T.copy()
        key = model.key("home")
        self.home_qpos, self.home_ctrl = key.qpos.copy(), key.ctrl.copy()
        tcp, R = self.ik.forward(self.home_qpos[None, :7])
        self.home_tcp, self.home_R = tcp[0], R[0]

        n = nworld
        self.qpos, self.qvel, self.ctrl = np.zeros((n, 16)), np.zeros((n, 15)), np.zeros((n, 8))
        self.tcp, self.goal_xy, self.touch = np.zeros((n, 3)), np.zeros((n, 2)), np.zeros(n, dtype=int)
        for name in ("steps", "grasp_steps", "place_steps", "decisions", "limit"):
            setattr(self, name, np.zeros(n, dtype=int))
        for name in ("grasp_rewarded", "lift_rewarded", "lifted", "placed", "place_pending",
                     "place_rewarded", "stable", "from_start", "success", "finished"):
            setattr(self, name, np.zeros(n, dtype=bool))
        for name in ("max_error_mm", "rest_z", "score", "episode_reward"):
            setattr(self, name, np.zeros(n))
        self.scene_seeds = np.zeros(n, dtype=np.int64)
        self.snapshots = None
        self.start_time = time.time()

    # ----- 重置 -----
    def _reset_worlds(self, ids, seeds):
        """与 reset_scene() 相同：同一个种子得到同一个场景。"""
        for i, seed in zip(ids, seeds):
            self.qpos[i] = self.home_qpos
            self.qpos[i, 9:11], self.goal_xy[i] = pp.sample_scene(seed, wide=True)
        self.scene_seeds[ids] = seeds
        self.qvel[ids], self.ctrl[ids], self.tcp[ids], self.touch[ids] = 0, self.home_ctrl, self.home_tcp, 0
        for name in self.PROGRESS:
            getattr(self, name)[ids] = 0
        self.stable[ids], self.rest_z[ids] = True, self.cube_half
        self.from_start[ids], self.finished[ids] = True, False
        self.decisions[ids], self.episode_reward[ids] = 0, 0
        self.limit[ids] = self.max_decisions or self.horizon

    def _begin(self, ids, seeds=None):
        if seeds is None:
            # 0~9999 留给最终评估
            seeds = self.rng.integers(10_000, 2**31, len(ids))
        self._reset_worlds(ids, seeds)
        if self.staged_starts:
            staged = ids[self.rng.random(len(ids)) < self.staged_starts]
            if len(staged):
                # 起点一半取自任意时刻，其余各四分之一：已落地待松爪、已放好待撤离
                pick = self.rng.integers(len(self.snapshots["steps"]), size=len(staged))
                group = self.rng.integers(4, size=len(staged))
                released = self.snapshots["place_rewarded"]
                landed = self.snapshots["place_pending"] & ~released
                for number, chosen in ((1, landed), (2, released)):
                    pool = np.flatnonzero(chosen)
                    if len(pool):
                        pick[group == number] = self.rng.choice(pool, (group == number).sum())
                for name in self.PROGRESS + self.STATE:
                    getattr(self, name)[staged] = self.snapshots[name][pick]
                self.from_start[staged] = False
                self.limit[staged] = min(self.max_decisions or 200, 200)
        mask = np.zeros(self.num_envs, dtype=bool)
        mask[ids] = True
        self.physics.write(mask, self.qpos, self.qvel)
        self.score[ids] = self._score()[ids]

    def _build_snapshots(self):
        """反馈脚本在物理仿真中完成拾放，沿途保存状态作为训练起点。"""
        n, saved = self.num_envs, {name: [] for name in self.PROGRESS + self.STATE}
        ids = np.arange(n)
        self._reset_worlds(ids, self.rng.integers(10_000, 2**31, n))
        self.physics.write(np.ones(n, dtype=bool), self.qpos, self.qvel)
        for step in range(650):
            action = self.scripted_actions()
            noise = np.where(self.placed, 0.03, 0.15)[:, None]
            action[:, :3] += self.rng.normal(size=(n, 3)) * noise
            self._advance(action)
            if step % 5 == 4:
                for name, values in saved.items():
                    values.append(getattr(self, name).copy())
        self.snapshots = {name: np.concatenate(values) for name, values in saved.items()}

    def reset(self, seeds=None):
        if self.staged_starts and self.snapshots is None:
            self._build_snapshots()
        self._begin(np.arange(self.num_envs), None if seeds is None else np.asarray(seeds))
        return self._observe()

    # ----- 推进一次决策 -----
    def _advance(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # 4 维 Cartesian 动作 -> 关节控制目标，与 cartesian_to_joint_action() 相同
        command_tcp, _ = self.ik.forward(self.ctrl[:, :7])
        target_pos = np.clip(command_tcp + action[:, :3] * pp.TCP_MAX_SPEED / 50,
                             pp.TCP_LOW, pp.TCP_HIGH)
        target_q, ok = self.ik.solve(self.ctrl[:, :7], target_pos, self.home_R)
        dq = (target_q - self.ctrl[:, :7]) * 50 / pp.JOINT_MAX_SPEED
        dq /= np.maximum(1.0, np.abs(dq).max(axis=1, keepdims=True))
        delta = np.concatenate([np.where(ok[:, None], dq, 0.0) * 0.02, action[:, 3:] * 510.0 / 50], 1)
        start = self.ctrl
        target = np.clip(start + delta, self.ctrl_low, self.ctrl_high)

        qpos, qvel, tcp, touch = self.physics.run(start, target)
        for k in range(SUBSTEPS):
            self.qpos, self.qvel, self.tcp, self.touch = qpos[k], qvel[k], tcp[k], touch[k]
            self.ctrl = start + (k + 1) / SUBSTEPS * (target - start)
            self.steps += 1
            self._update_task()

    @property
    def contacts(self):
        return (self.touch & LEFT) > 0, (self.touch & RIGHT) > 0, (self.touch & GROUND) > 0

    @property
    def error_xy(self):
        return np.linalg.norm(self.qpos[:, 9:11] - self.goal_xy, axis=1)

    @property
    def hover_pos(self):
        return np.column_stack([self.goal_xy, np.full(self.num_envs, self.hover_z)])

    def _update_task(self):
        """PickPlaceEnv.update_grasp() 与 _check_task() 的批量版本。"""
        left, right, grounded = self.contacts
        both, touching = left & right, left | right
        width, z = self.qpos[:, 7:9].sum(axis=1), self.qpos[:, 11]
        grasping = (both & (np.abs(width - self.cube_width) < 0.003)
                    & (self.ctrl[:, 7] / 255.0 * 0.08 < width - 0.002))
        self.grasp_steps = np.where(grasping, self.grasp_steps + 1, 0)
        self.grasp_rewarded = self.grasp_rewarded | (self.grasp_steps >= self.required_grasp_steps)

        error = self.error_xy
        at_goal = error < 0.005
        settled = ((np.linalg.norm(self.qvel[:, 9:12], axis=1) < 0.005)
                   & (np.linalg.norm(self.qvel[:, 12:15], axis=1) < 0.05))
        # 只在方块静止时记录高度，避免记下被碰歪瞬间的高度
        self.rest_z = np.where(grounded & ~touching & settled & ~self.lifted, z, self.rest_z)
        high = both & ~grounded & (z - self.rest_z >= 0.08)
        self.lifted = self.lifted | high
        self.lift_rewarded = self.lift_rewarded | (high & (self.grasp_steps >= self.required_grasp_steps))

        landed = self.lifted & both & grounded & at_goal
        self.placed = self.placed | landed
        self.place_pending = np.where(landed, self.lift_rewarded,
                                      self.place_pending & grounded & at_goal)
        level = np.abs(z - self.rest_z) < 0.001
        released = self.place_pending & ~touching & (width > 0.075) & level & settled
        self.place_steps = np.where(released, self.place_steps + 1, 0)
        self.place_rewarded = self.place_rewarded | (self.place_steps * self.dt >= 0.1)

        # 原有最终验收：最后 1 秒的每个物理步都要满足
        final = np.round(self.steps * self.dt, 8) >= 16.5
        clear = (np.linalg.norm(self.tcp - self.hover_pos, axis=1) < 0.003) & (width > 0.075)
        good = self.placed & grounded & ~touching & at_goal & settled & clear & level
        self.stable = self.stable & ~(final & ~good)
        self.max_error_mm = np.where(final, np.maximum(self.max_error_mm, error * 1000), self.max_error_mm)

    def _score(self):
        left, right, _ = self.contacts
        return pp.stage_score(
            qpos=self.qpos, tcp=self.tcp, goal_xy=self.goal_xy, left=left, right=right,
            grip=self.ctrl[:, 7], rest_z=self.rest_z, hover_z=self.hover_z,
            lift_rewarded=self.lift_rewarded, place_pending=self.place_pending,
            place_rewarded=self.place_rewarded,
        )

    def _observe(self):
        command_tcp, _ = self.ik.forward(self.ctrl[:, :7])
        return pp.policy_observation(
            qpos=self.qpos, qvel=self.qvel, tcp=self.tcp, command_tcp=command_tcp,
            goal_xy=self.goal_xy, touch=np.column_stack(self.contacts), grip=self.ctrl[:, 7],
            rest_z=self.rest_z, hover_z=self.hover_z,
            progress=np.column_stack([self.grasp_rewarded, self.lift_rewarded,
                                      self.place_pending, self.place_rewarded]),
        )

    def scripted_actions(self):
        """只用于生成训练起点的反馈脚本，不参与 Policy 的决策和评估。"""
        left, right, _ = self.contacts
        tcp, cube = self.tcp, self.qpos[:, 9:12]
        height, up = cube[:, 2] - self.rest_z, np.array([0.0, 0.0, 1.0])
        to_goal = np.column_stack([self.goal_xy - cube[:, :2], np.zeros(self.num_envs)])
        climb = (0.12 - height)[:, None] * up
        lower = (self.error_xy < 0.003) & self.lift_rewarded
        carry = np.where(lower[:, None], tcp + to_goal - 0.03 * up,
                         np.where((height < 0.09)[:, None], tcp + climb, tcp + to_goal + climb))
        offset = cube - tcp
        side = np.linalg.norm(offset[:, :2], axis=1)
        reach = cube + np.where(side < 0.004, 0.0, 0.06)[:, None] * up
        held = left & right & (self.ctrl[:, 7] < 30)
        stages = [self.place_rewarded, self.place_pending, held]
        target = np.select([s[:, None] for s in stages], [self.hover_pos, tcp, carry], reach)
        close = (side < 0.006) & (np.abs(offset[:, 2]) < 0.005)
        grip = np.select(stages, [1.0, 1.0, -1.0], np.where(close, -1.0, 1.0))
        return np.column_stack([np.clip((target - tcp) / 0.06, -1.0, 1.0), grip])

    # ----- Stable-Baselines3 接口 -----
    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        left, right, _ = self.contacts
        penalty = pp.gripper_penalty(
            self.actions, qpos=self.qpos, tcp=self.tcp, left=left, right=right,
            grip=self.ctrl[:, 7], place_pending=self.place_pending,
            place_rewarded=self.place_rewarded,
        )
        self._advance(self.actions)
        self.decisions += 1
        score = self._score()
        reward = score - self.score + penalty
        self.score = score
        self.episode_reward += reward
        ended = self.steps >= self.horizon
        self.success = ended & self.placed & self.stable
        dones = ended | (self.decisions >= self.limit)
        obs = self._observe()
        infos = [{} for _ in range(self.num_envs)]
        ids = np.flatnonzero(dones)
        for i in ids:
            infos[i] = {
                "TimeLimit.truncated": bool(not self.success[i]), "terminal_observation": obs[i].copy(),
                "is_success": bool(self.success[i]),
                "episode": {"r": float(self.episode_reward[i]), "l": int(self.decisions[i]),
                            "t": time.time() - self.start_time,
                            "from_start": bool(self.from_start[i]),
                            **{name: bool(getattr(self, name)[i]) for name in
                               ("grasp_rewarded", "lift_rewarded", "placed", "place_rewarded")}},
            }
        if len(ids) and self.auto_reset:
            self._begin(ids)
            obs[ids] = self._observe()[ids]
        return obs, reward.astype(np.float32), dones, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(list(self._get_indices(indices)))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))
