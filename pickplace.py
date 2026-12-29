"""Franka Panda 拾放实验。单次运行可观察轨迹，批量运行可复现每一个种子。"""
import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path
import gymnasium as gym

import mujoco
import numpy as np


class EpisodeFailure(RuntimeError):
    """预期的任务失败。代码错误、文件错误等仍应报告给开发者。"""



# ===== 场景构建 =====
def build_model():
    """场景只编译一次，每回合重置动态状态。"""
    relative_scene = Path("mujoco_menagerie/franka_emika_panda/scene.xml")
    scene = Path(__file__).resolve().parent / relative_scene
    if not scene.is_file():
        scene = Path(r"C:\Robotic") / relative_scene

    # 加载原始场景
    spec = mujoco.MjSpec.from_file(str(scene))

    # 创建方块刚体
    cube = spec.worldbody.add_body(
        name="cube",
        pos=[0.45, 0.0, 0.10]
    )

    # 添加自由关节
    cube.add_freejoint(name="cube_joint")

    # 设置方块的几何与物理属性
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.02, 0.02, 0.02],
        mass=0.05,
        rgba=[1, 0.4, 0, 1]
    )

    # 创建抓取中心 TCP
    spec.body("hand").add_site(
        name="tcp",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0, 0, 0.1029],
        size=[0.006, 0.006, 0.006],
        rgba=[0, 1, 0, 1]
    )

    spec.worldbody.add_site(
        name="goal",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.45, 0.18, 0.0006],
        size=[0.04, 0.04, 0.0005],
        rgba=[0.12, 0.88, 0.38, 0.72],
    )

    model = spec.compile()
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.impratio = 10
    return model


# 机械臂前方夹爪朝下时可到达的桌面范围，米
WIDE_LOW, WIDE_HIGH = np.array([0.30, -0.45]), np.array([0.60, 0.45])


def sample_scene(seed, wide=False):
    """返回 (方块 XY, 目标 XY)。同一个种子总是得到同一个场景。

    wide=False：原来的小范围，供手写 IK Baseline 使用。
    wide=True：整个可操作桌面，方块与目标至少相隔 10 cm，供强化学习使用。
    """
    rng = np.random.default_rng(int(seed))
    if not wide:
        cube_xy = rng.uniform([0.42, -0.04], [0.48, 0.04])
        return cube_xy, rng.uniform([0.42, 0.14], [0.48, 0.22])
    while True:
        cube_xy, goal_xy = rng.uniform(WIDE_LOW, WIDE_HIGH, size=(2, 2))
        if np.linalg.norm(cube_xy - goal_xy) >= 0.10:
            return cube_xy, goal_xy


def reset_scene(model, data, seed=None, wide=False):

    # 重置机械臂和环境
    mujoco.mj_resetDataKeyframe(
        model, data, model.key("home").id
    )

    if seed is None:
        cube_xy = [0.45, 0.0]
        goal_xy = [0.45, 0.18]

    else:
        cube_xy, goal_xy = sample_scene(seed, wide)

    # 更新方块位置
    data.joint("cube_joint").qpos[:2] = cube_xy

    # 更新目标位置
    model.site("goal").pos[:2] = goal_xy

    # 重新计算物理状态
    mujoco.mj_forward(model, data)


def smooth(t, start, duration):

    s = np.clip((t - start) / duration, 0.0, 1.0)

    return s * s * (3 - 2 * s)

# ===== 接触检测 =====
def cube_contacts(model, data):

    cube_id = model.body("cube").id

    # 一次取出全部接触，避免逐个访问的 Python 开销
    bodies = model.geom_bodyid[data.contact.geom[data.contact.dist <= 0]]

    return {
        model.body(b if a == cube_id else a).name
        for a, b in bodies if cube_id in (a, b)
    }


# ===== 逆运动学 =====
def solve_ik(model, data, target_pos, target_R=None, ik_data=None,
             pos_tol=0.0005):

    # 获取 TCP 的 ID
    tcp_id = model.site("tcp").id

    # 未指定目标朝向时，沿用当前朝向
    if target_R is None:
        target_R = data.site("tcp").xmat.reshape(3, 3).copy()

    # 独立的 IK 计算环境。频繁调用时传入已有的 ik_data，避免重复创建
    if ik_data is None:
        ik_data = mujoco.MjData(model)
    ik_data.qpos[:] = data.qpos

    # 初始化两个 Jacobian
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    # 初始化旋转误差计算所需的变量
    quat = np.zeros(4)
    rot_error = np.zeros(3)

    for i in range(101):

        # IK 只需要运动学和 Jacobian
        mujoco.mj_kinematics(model, ik_data)
        mujoco.mj_comPos(model, ik_data)

        tcp = ik_data.site("tcp")

        # 计算位置误差
        pos_error = target_pos - tcp.xpos

        # 获取当前旋转矩阵
        R = tcp.xmat.reshape(3, 3)

        # 计算旋转误差
        diff_R = target_R @ R.T

        mujoco.mju_mat2Quat(quat, diff_R.ravel())

        mujoco.mju_quat2Vel(rot_error, quat, 1.0)

        # 同时检查位置和旋转误差
        if (
            np.linalg.norm(pos_error) < pos_tol
            and np.linalg.norm(rot_error) < 0.001
        ):
            return ik_data.qpos[:7].copy()

        if i == 100:
            break

        # 计算 TCP 的 Jacobian
        mujoco.mj_jacSite(
            model,
            ik_data,
            jacp,
            jacr,
            tcp_id
        )

        # 构建六维 Jacobian
        J = np.vstack((
            jacp[:, :7],
            jacr[:, :7]
        ))

        # 构建六维误差向量
        error = np.concatenate((
            pos_error,
            rot_error
        ))

        # 计算关节调整量
        delta_q = np.linalg.pinv(J) @ error

        # 更新关节角度
        ik_data.qpos[:7] = np.clip(
            ik_data.qpos[:7] + 0.5 * delta_q,
            model.jnt_range[:7, 0],
            model.jnt_range[:7, 1]
        )

    return None


# ===== 第 19 步：47 维观察和 8 维动作 =====
def _task_snapshot(model, d, *, contacts=None):
    """返回快照。复制数组，避免下一帧改写已保存的观测。"""
    if contacts is None:
        contacts = cube_contacts(model, d)
    cube = d.body("cube").xpos.copy()
    goal_xy = d.site("goal").xpos[:2].copy()
    return {
        "time": round(d.time, 8),
        "qpos": d.qpos.copy(),
        "qvel": d.qvel.copy(),
        "ctrl": d.ctrl.copy(),
        "tcp": d.site("tcp").xpos.copy(),
        "cube": cube,
        "goal_xy": goal_xy,
        "left": "left_finger" in contacts,
        "right": "right_finger" in contacts,
        "grounded": "world" in contacts,
        "error_xy": float(np.linalg.norm(cube[:2] - goal_xy)),
    }


def get_observation(model, data, *, state=None):
    """策略与 IK 共用同一帧的接触检测，只有策略输入转换为 float32。"""
    if state is None:
        state = _task_snapshot(model, data)
    return np.concatenate([
        state["qpos"],       # 16维：位置和姿态
        state["qvel"],       # 15维：速度
        state["tcp"],        # 3维：TCP位置
        state["goal_xy"],    # 2维：目标位置
        [state["left"], state["right"], state["grounded"]],  # 3维：接触信息
        state["ctrl"],       # 8维：当前控制指令
    ]).astype(np.float32)


def action_to_ctrl(model, action):

    # 转换为 NumPy 数组
    action = np.asarray(action, dtype=np.float64)

    # 检查动作维度
    if action.shape != (model.nu,):
        raise ValueError("Invalid action shape")

    # 检查是否存在 NaN 或 Inf
    if not np.isfinite(action).all():
        raise ValueError("Invalid action values")

    # 限制动作范围
    action = np.clip(action, -1.0, 1.0)

    # 获取所有执行器的控制范围
    ctrl_min = model.actuator_ctrlrange[:, 0]
    ctrl_max = model.actuator_ctrlrange[:, 1]

    # 将 [-1, 1] 映射到实际控制范围
    ctrl = ctrl_min + (action + 1.0) / 2.0 * (
        ctrl_max - ctrl_min
    )

    return np.clip(ctrl, ctrl_min, ctrl_max)

def delta_action_to_ctrl(
    model,
    current_ctrl,
    action,
    control_freq=50
):

    # 将输入转换为 NumPy 数组
    action = np.asarray(action, dtype=np.float64)

    current_ctrl = np.asarray(
        current_ctrl, dtype=np.float64
    )

    # 检查动作维度
    if action.shape != (model.nu,):
        raise ValueError("Invalid action shape")

    if current_ctrl.shape != (model.nu,):
        raise ValueError("Invalid control shape")

    if not np.isfinite(action).all():
        raise ValueError("Invalid action values")

    if not np.isfinite(current_ctrl).all():
        raise ValueError("Invalid control values")
    if not np.isfinite(control_freq) or control_freq <= 0:
        raise ValueError("Invalid control frequency")

    # 将动作限制在 [-1, 1]
    action = np.clip(action, -1.0, 1.0)

    # 计算控制时间间隔
    control_dt = 1.0 / control_freq

    # 设置最大目标变化速度
    max_speed = np.array([
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        510.0
    ])

    # 计算每次控制允许的最大变化量
    max_delta = max_speed * control_dt

    # 计算新的控制目标
    target_ctrl = current_ctrl + action * max_delta

    # 获取执行器控制范围
    ctrl_min = model.actuator_ctrlrange[:, 0]
    ctrl_max = model.actuator_ctrlrange[:, 1]

    # 防止目标超出执行器范围
    target_ctrl = np.clip(
        target_ctrl,
        ctrl_min,
        ctrl_max
    )

    return target_ctrl

def get_control_sequence(
    model,
    current_ctrl,
    action,
    control_freq=50
):

    # 计算新的目标控制指令
    target_ctrl = delta_action_to_ctrl(
        model,
        current_ctrl,
        action,
        control_freq
    )

    # 物理仿真时间步长
    physics_dt = model.opt.timestep

    # 神经网络控制时间步长
    control_dt = 1.0 / control_freq

    # 每次决策对应的物理步数
    n_steps = round(control_dt / physics_dt)

    if n_steps < 1 or not np.isclose(
        n_steps * physics_dt,
        control_dt
    ):
        raise ValueError("Incompatible control frequency")

    # 在当前目标和新目标之间进行线性插值
    control_sequence = np.linspace(
        current_ctrl,
        target_ctrl,
        n_steps + 1
    )[1:]

    return control_sequence

# ===== 第 22.1 步：4 维 Cartesian 动作 =====
TCP_MAX_SPEED = 0.25                            # 每个轴的最大速度，m/s
# 指尖比 TCP 低 10.3 mm。下限 15 mm 不会碰到桌面，方块夹得偏低时也能放到底
TCP_LOW = np.array([0.25, -0.50, 0.015])        # 工作空间下界，m
TCP_HIGH = np.array([0.66, 0.50, 0.60])         # 工作空间上界，m


def cartesian_action_to_target(tcp_pos, action, control_freq=50):
    """[dx, dy, dz, gripper] 的前三维 -> 新的 TCP 目标位置（米）。"""
    action = np.asarray(action, dtype=np.float64)

    if action.shape != (4,):
        raise ValueError("Expected 4D Cartesian action")
    if not np.isfinite(action).all():
        raise ValueError("Invalid action values")

    action = np.clip(action, -1.0, 1.0)

    # 每次决策允许的最大位移：0.25 / 50 = 0.005 m
    max_delta = TCP_MAX_SPEED / control_freq

    target_pos = np.asarray(tcp_pos) + action[:3] * max_delta

    return np.clip(target_pos, TCP_LOW, TCP_HIGH)


JOINT_MAX_SPEED = 1.0       # rad/s，必须与 delta_action_to_ctrl 中的 max_speed 一致


def cartesian_to_joint_action(model, data, action, target_R, control_freq=50,
                              scratch=None):
    """4 维 Cartesian 动作 -> policy_step() 使用的 8 维归一化动作。"""
    # 以控制目标对应的 TCP 为起点，而不是实际 TCP
    cmd, ik_data = scratch or (mujoco.MjData(model), None)
    cmd.qpos[:] = data.qpos
    cmd.qpos[:7] = data.ctrl[:7]
    mujoco.mj_kinematics(model, cmd)

    target_pos = cartesian_action_to_target(
        cmd.site("tcp").xpos, action, control_freq
    )
    # 每次最多只移动 5 mm，精度取 0.05 mm，避免小动作被 IK 误差吞掉
    target_q = solve_ik(model, cmd, target_pos, target_R, ik_data, pos_tol=5e-5)

    # 默认关节不动，IK 失败时仍可控制夹爪
    joint_action = np.zeros(8)
    joint_action[7] = np.clip(action[3], -1.0, 1.0)

    if target_q is not None:
        # 归一化：1 表示一次决策允许的最大关节变化 0.02 rad
        dq = (target_q - data.ctrl[:7]) * control_freq / JOINT_MAX_SPEED
        # 超速时整体等比例缩小
        joint_action[:7] = dq / max(1.0, np.abs(dq).max())

    return joint_action

# ===== 第 20.1 步：每次策略决策的接近奖励 =====
def compute_reach_reward(previous_observation, current_observation):
    """TCP 和方块的距离以米计，靠近 10 cm 得 1 分。"""
    def distance(obs):
        return float(np.linalg.norm(obs[31:34] - obs[9:12]))

    return 10.0 * (distance(previous_observation) - distance(current_observation))


# ===== 第 21.2 步：单环境 GPU 物理后端 =====
class _WarpPhysics:
    """只推进一个物理步。下一条控制指令仍由外层 IK 或 policy_step 决定。"""

    def __init__(self, model, data):
        import os
        import sys
        try:
            import warp as wp
            import mujoco_warp as mjw
        except ImportError as exc:
            raise RuntimeError("Warp requires mujoco-warp and warp-lang in this Python environment") from exc

        os.environ.setdefault("WARP_CACHE_PATH", str(Path(sys.prefix) / "warp-cache"))
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("CUDA is unavailable. Use --backend cpu or check the NVIDIA driver.")
        self.wp = wp
        self.device = wp.get_device("cuda:0")
        with wp.ScopedDevice(self.device), wp.ScopedLogLevel(wp.LOG_WARNING):
            # reset_scene 已写入新的目标位置和初始状态，二者都要上传。
            size = dict(nworld=1, nconmax=64, njmax=256)
            m = mjw.put_model(model)
            d = mjw.put_data(model, data, **size)
            gravity = mjw.make_data(model, **size)
            gravity.qvel.zero_()

            def advance(state):
                # 只对机械臂的 7 个关节补偿重力。方块只受重力与接触力影响。
                wp.copy(gravity.qpos, state.qpos)
                mjw.kinematics(m, gravity)
                mjw.com_pos(m, gravity)
                mjw.com_vel(m, gravity)
                mjw.rne(m, gravity)
                wp.copy(state.qfrc_applied, gravity.qfrc_bias, count=7)
                mjw.step(m, state)
                mjw.forward(m, state)

            # 只在临时状态上预热，避免 reset 后多走一步。
            advance(mjw.put_data(model, data, **size))
            wp.synchronize_device()
            # 固定内存地址，CUDA Graph 每次读取新的控制量，无需录制轨迹。
            self.control = wp.empty_like(d.ctrl, device="cpu", pinned=True)
            self.ctrl_view = self.control.numpy()[0]
            outputs = (d.qpos, d.qvel, d.qfrc_applied, d.nacon, d.nefc,
                       d.contact.geom, d.contact.dist)
            self.host = [wp.empty_like(a, device="cpu", pinned=True) for a in outputs]
            self.values = [a.numpy() for a in self.host]
            self.model, self.data, self.gravity = m, d, gravity
            with wp.ScopedCapture() as capture:
                wp.copy(d.ctrl, self.control)
                advance(d)
                for dst, src in zip(self.host, outputs):
                    wp.copy(dst, src)
            self.graph = capture.graph

    def step(self, model, data, tick):
        """同步当前帧以复用原有的 IK、奖励与 viewer。接触判定取自 GPU。"""
        self.ctrl_view[:] = data.ctrl
        with self.wp.ScopedDevice(self.device):
            self.wp.capture_launch(self.graph)
            self.wp.synchronize_stream()
        qpos, qvel, forces, ncon, nefc, pairs, dist = self.values
        count = int(ncon[0])
        if count > self.data.naconmax or nefc[0] > self.data.njmax:
            raise RuntimeError("Warp contact or constraint buffer overflow")
        if not (np.isfinite(qpos).all() and np.isfinite(qvel).all()):
            raise RuntimeError(f"Non-finite Warp state at step {tick}")
        data.qpos[:] = qpos[0]
        data.qvel[:] = qvel[0]
        data.qfrc_applied[:] = forces[0]
        # 用步数计时，避免 GPU float32 时间累加漂移影响阶段边界。
        data.time = tick * model.opt.timestep
        mujoco.mj_forward(model, data)  # 更新 CPU 显示和 IK 所需的派生量，不推进时间
        cube = model.body("cube").id
        bodies = model.geom_bodyid[pairs[:count][dist[:count] <= 0]]
        return {model.body(b if a == cube else a).name for a, b in bodies if cube in (a, b)}


# ===== 第 18 步：单个物理步和完整任务验收 =====
class PickPlaceEnv:
    """第 18 步。环境负责物理和验收，控制器负责决定下一条指令。

    PickPlaceEnv(backend="warp") 在 GPU 上推进物理，默认用 CPU。
    reset(seed) 返回 (obs, info)。
    step(action) 返回 (obs, reward, terminated, truncated, info)。
    每个环境独占一个可修改的模型，因为目标位置保存在 model 中。
    """

    def __init__(self, model=None, data=None, *, backend="cpu"):
        if backend not in ("cpu", "warp"):
            raise ValueError("backend must be 'cpu' or 'warp'")
        self.backend = backend
        self._warp = None
        self.model = build_model() if model is None else model
        self.data = mujoco.MjData(self.model) if data is None else data
        self.gravity_data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        # 方块实际宽度
        self.cube_width = 2 * self.model.geom("cube_geom").size[0]

        # 稳定抓取所需要的物理步数
        self.required_grasp_steps = int(
            np.ceil(0.1 / self.dt)
        )
        self.horizon = round(17.5 / self.dt)
        self.action_low, self.action_high = self.model.actuator_ctrlrange.T.copy()
        self.hover_z = 2 * self.model.geom("cube_geom").size[2] + 0.10
        self.done = True

    def reset(self, seed=None, wide=False):
        """每回合重新初始化物理状态，也清空上一个回合的验收记录。"""
        if seed is not None and seed < 0:
            raise ValueError("seed must be nonnegative")
        self.done = True
        reset_scene(self.model, self.data, seed, wide)
        if self.backend == "warp":
            self._warp = _WarpPhysics(self.model, self.data)
        self.seed = seed
        self.steps = 0
        self.done = False
        # 连续稳定抓取的物理步数
        self.grasp_steps = 0

        # 本回合是否已经获得抓取奖励
        self.grasp_rewarded = False
        # 本回合是否已经获得抬升奖励
        self.lift_rewarded = False
        self.lifted = False
        self.placed = False
        # 是否已在目标位置落地，等待松爪
        self.place_pending = False

        # 连续稳定放置的物理步数
        self.place_steps = 0

        # 是否已经获得放置奖励
        self.place_rewarded = False
        self.stable = True
        self.max_error_mm = 0.0
        self.rest_z = float(self.model.geom("cube_geom").size[2])
        self.hover_pos = self.data.site("goal").xpos.copy()
        self.hover_pos[2] = self.hover_z
        obs = _task_snapshot(self.model, self.data)
        self.state = obs

        self.best_xy_error = obs["error_xy"]

        # 累计有效搬运距离
        self.transport_m = 0.0
        return self._observe(), self._info(obs)

    def _observe(self):
        return get_observation(self.model, self.data, state=self.state)

    def _info(self, obs, success=False):
        return {
            "backend": self.backend,
            "seed": self.seed, "step": self.steps, "is_success": success,
            "lifted": self.lifted, "placed": self.placed,
            "xy_mm": 1000 * obs["error_xy"],
            "max_xy_mm": self.max_error_mm if obs["time"] >= 16.5 else None,
            "grasp_steps": self.grasp_steps,
            "grasp_rewarded": self.grasp_rewarded,
            "lift_rewarded": self.lift_rewarded,
            "place_steps": self.place_steps,
            "place_rewarded": self.place_rewarded,
        }

    def step(self, action):
        """推进一个物理步。前七项是关节目标角（弧度），最后一项为夹爪指令（0 到 255）。"""
        if self.done:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (self.model.nu,) or not np.isfinite(action).all():
            raise ValueError(f"Expected {self.model.nu} finite control values")
        if np.any(action < self.action_low) or np.any(action > self.action_high):
            raise ValueError("Action outside model.actuator_ctrlrange")

        model, data = self.model, self.data
        data.ctrl[:] = action
        contacts = None
        if self._warp is not None:
            contacts = self._warp.step(model, data, self.steps + 1)
        else:
            # 用零速度计算重力补偿。只给机械臂施力，方块由接触和摩擦带动。
            gravity = self.gravity_data
            gravity.qpos[:] = data.qpos
            gravity.qvel[:] = 0
            mujoco.mj_kinematics(model, gravity)
            mujoco.mj_comPos(model, gravity)
            mujoco.mj_comVel(model, gravity)
            mujoco.mj_rne(model, gravity, 0, gravity.qfrc_bias)
            data.qfrc_applied[:7] = gravity.qfrc_bias[:7]
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        self.steps += 1
        obs = _task_snapshot(model, data, contacts=contacts)
        self.state = obs
        self.update_grasp(obs)

        self._check_task(obs)

        # 沿用 17.5 秒验收时刻。成功得 1 分，超时或尚未完成得 0 分。
        self.done = self.steps >= self.horizon
        terminated = bool(self.done and self.placed and self.stable)
        truncated = self.done and not terminated
        return self._observe(), float(terminated), terminated, truncated, self._info(obs, terminated)

    def _check_task(self, obs):
        """先夹起、再放到目标上，最后一秒每个物理步都要保持稳定。"""
        both = obs["left"] and obs["right"]
        touching = obs["left"] or obs["right"]
        z = obs["cube"][2]
        on_floor = obs["grounded"]
        at_goal = obs["error_xy"] < 0.005
        # 计算本次创造的距离进步
        progress = max(
            0.0,
            self.best_xy_error - obs["error_xy"]
        )

        # 更新历史最小距离
        self.best_xy_error = min(
            self.best_xy_error,
            obs["error_xy"]
        )
        # 获取方块速度
        v = self.data.joint("cube_joint").qvel

        # 判断方块是否静止
        settled = (
            np.linalg.norm(v[:3]) < 0.005
            and np.linalg.norm(v[3:]) < 0.05
        )

        # 只在方块静止时记录高度。被手指碰歪的瞬间高度偏高，会让之后的水平检查永远失败
        if on_floor and not touching and settled and not self.lifted:
            self.rest_z = float(z)
        if both and not on_floor and z - self.rest_z >= 0.08:
            self.lifted = True

            # 检查当前是否稳定抓取
            if self.grasp_steps >= self.required_grasp_steps:
                self.lift_rewarded = True

                # 稳定抓取并达到抬升高度时才累计
                self.transport_m += progress

        # 方块在目标位置落地
        if self.lifted and both and on_floor and at_goal:
            self.placed = True
            self.place_pending = self.lift_rewarded

        # 离开地面或目标区域，取消等待状态
        elif not on_floor or not at_goal:
            self.place_pending = False

        # 判断是否成功松爪
        released = (
            self.place_pending
            and not touching
            and obs["qpos"][7:9].sum() > 0.075
            and abs(z - self.rest_z) < 0.001
            and settled
        )

        # 累计稳定放置步数
        if released:
            self.place_steps += 1
        else:
            self.place_steps = 0

        # 连续稳定0.1秒
        if self.place_steps * self.dt >= 0.1:
            self.place_rewarded = True

        # 原有最终验收
        if obs["time"] < 16.5:
            return

        clear = np.linalg.norm(obs["tcp"] - self.hover_pos) < 0.003 and obs["qpos"][7:9].sum() > 0.075
        if not (self.placed and on_floor and not touching and at_goal and settled
                and clear and abs(z - self.rest_z) < 0.001):
            self.stable = False
        self.max_error_mm = max(self.max_error_mm, obs["error_xy"] * 1000)

    def update_grasp(self, obs):

        # 双指是否同时接触方块
        both = obs["left"] and obs["right"]

        # 当前夹爪实际宽度
        width = obs["qpos"][7:9].sum()

        # 夹爪控制指令对应的目标宽度
        target_width = obs["ctrl"][7] / 255.0 * 0.08

        # 宽度是否接近方块宽度
        correct_width = abs(
            width - self.cube_width
        ) < 0.003

        # 是否仍在主动夹紧
        squeezing = target_width < width - 0.002

        # 判断是否满足抓取条件
        grasping = both and correct_width and squeezing

        if grasping:
            self.grasp_steps += 1
        else:
            self.grasp_steps = 0

        # 达到稳定抓取时间
        if self.grasp_steps >= self.required_grasp_steps:
            self.grasp_rewarded = True

# ===== 策略控制：50 Hz =====
def simple_policy(observation):

    # 创建8维动作
    action = np.zeros(8, dtype=np.float32)

    # 获取第一个关节当前的目标角度
    current_target = observation[39]

    # 希望到达的目标角度
    desired_target = 0.1

    # 计算误差
    error = desired_target - current_target

    # 决定动作
    action[0] = np.clip(
        error / 0.02,
        -0.5,
        0.5
    )

    return action


def policy_step(env, action):

    model = env.model
    data = env.data

    # 获取当前控制目标
    current_ctrl = data.ctrl.copy()

    # 将一个Action转换为10个物理控制指令
    control_sequence = get_control_sequence(
        model,
        current_ctrl,
        action,
        control_freq=50
    )

    previous_observation = env._observe()

    already_rewarded = env.grasp_rewarded

    already_lifted = env.lift_rewarded

    already_placed = env.place_rewarded

    previous_transport_m = env.transport_m
    
    task_reward = 0.0

    # 执行10次物理仿真
    for ctrl in control_sequence:

        observation, reward, terminated, truncated, info = (
            env.step(ctrl)
        )

        task_reward += reward

        if terminated or truncated:
            break

    # 只比较整段控制序列的首尾，即使提前结束也只计算一次。
    # 接近奖励
    reach_reward = 0.0

    if not already_rewarded:
        reach_reward = compute_reach_reward(
            previous_observation,
            observation
        )

    # 搬运奖励
    transport_reward = 2.5 * (
        env.transport_m - previous_transport_m
    )

    # 抓取奖励
    grasp_reward = 0.0

    if env.grasp_rewarded and not already_rewarded:
        grasp_reward = 0.5

    # 抬升奖励
    lift_reward = 0.0

    if env.lift_rewarded and not already_lifted:
        lift_reward = 0.5

    # 放置奖励
    place_reward = 0.0

    if env.place_rewarded and not already_placed:
        place_reward = 0.5

    # 记录各项奖励
    info.update(
        task_reward=task_reward,
        reach_reward=reach_reward,
        grasp_reward=grasp_reward,
        lift_reward=lift_reward,
        transport_reward=transport_reward,
        place_reward=place_reward
    )

    # 总奖励
    total_reward = (
        task_reward
        + reach_reward
        + grasp_reward
        + lift_reward
        + transport_reward
        + place_reward
    )

    return (
        observation,
        total_reward,
        terminated,
        truncated,
        info
    )

# ===== 第 22.2 步：Gymnasium 封装 =====
def stage_score(*, qpos, tcp, goal_xy, left, right, grip, rest_z, hover_z,
                lift_rewarded, place_pending, place_rewarded):
    """训练用的任务进度分，单环境和并行环境共用。所有参数的第一维都是环境编号。

    训练奖励是相邻两次决策的分数差：前进加分，后退或掉落扣分，停着不动为 0，
    来回移动互相抵消，刷不了分。只读取状态，不影响物理，也不影响最终验收。
    各阶段都是每移动 1 cm 约 0.2 分，避免某个阶段的信号被其他阶段淹没。
    """
    def near(distance, scale):
        return np.maximum(0.0, 1.0 - distance / scale)

    cube = qpos[:, 9:12]
    touching = left | right
    width = qpos[:, 7:9].sum(axis=1)
    opened = np.minimum(1.0, width / 0.08)
    # 双指都接触，而且夹爪宽度等于方块宽度（4 cm）才算夹住。
    # 只看接触会被“闭着夹爪压在方块顶上”骗过
    held = left & right & (np.abs(width - 0.04) < 0.005)
    error = np.linalg.norm(cube[:, :2] - goal_xy, axis=1)
    height = cube[:, 2] - rest_z

    # 1~2. 靠近并夹住：先到方块上方，水平对准后再下降，对准后闭合
    offset = tcp - cube
    side = np.linalg.norm(offset[:, :2], axis=1)
    path = side + np.abs(offset[:, 2] - 0.06 * np.clip((side - 0.005) / 0.02, 0.0, 1.0))
    aligned = np.clip((0.03 - path) / 0.015, 0.0, 1.0)
    reach = (20.0 * near(error, 1.0) + 24.0 * near(path, 1.2) - 24.0 + 3.0 * near(path, 0.05)
             + 2.0 * ((1 - aligned) * opened + aligned * (2.0 - opened)))

    # 3. 搬运：远处保持 10~14 cm 高度，距目标 4 cm 内逐渐降低，4 mm 内直接落地
    far = np.where(lift_rewarded, np.clip((error - 0.004) / 0.036, 0.0, 1.0), 1.0)
    path = error + np.maximum(np.maximum(0.10 * far - height, height - 0.14 * far), 0.0)
    carry = 11.0 + 20.0 * near(path, 1.0) + 2.0 * near(path, 0.03) + 2.0 * near(path, 0.01)

    # 4. 松开：抬升过的方块已在目标处落地
    #    夹爪指令要先放松一段才会真正松开，所以指令和实际宽度都计分
    release = 38.0 + 6.0 * grip / 255.0 + 3.0 * opened + ~touching + 2.0 * near(error, 0.005)

    # 5. 撤离：方块已稳定放好，张开夹爪回到目标上方的验收位置
    hover = np.linalg.norm(tcp - np.column_stack([goal_xy, np.full(len(tcp), hover_z)]), axis=1)
    retreat = (39.0 + 2.0 * near(error, 0.005) + opened + 20.0 * near(hover, 1.0)
               + 4.0 * near(hover, 0.03) + 4.0 * near(hover, 0.006))

    return np.select([place_rewarded & (error < 0.005) & ~touching, place_pending, held],
                     [retreat, release, carry], reach)


def gripper_penalty(action, *, qpos, tcp, left, right, grip, place_pending, place_rewarded):
    """夹爪动作明显不对时直接扣分。只会扣分，不能用来刷分，也不会替 Policy 做决定。

    夹爪已到极限时继续输出同方向动作没有任何后果，单靠进度分学不会反向动作，需要直接的信号：
    1. 还没对准方块（相差 3 cm 以上）就闭合，或闭合着不张开。
    2. 方块已在目标处落地，却不张开。
    3. 夹爪已对准方块（相差 1 cm 以内），却张着不闭合。缺少这一项时，从零训练学不会抓取。
    """
    move = np.clip(action[:, 3], -1.0, 1.0)
    not_open = np.where(grip < 250, 1.0, 0.0)
    width = qpos[:, 7:9].sum(axis=1)
    held = left & right & (np.abs(width - 0.04) < 0.005)
    distance = np.linalg.norm(tcp - qpos[:, 9:12], axis=1)
    away = distance > 0.03
    early = away & ~held & ~place_pending & ~place_rewarded
    waiting = place_pending & ~place_rewarded & (grip < 250)
    hesitating = (distance < 0.01) & (width > 0.045) & ~held & ~place_pending & ~place_rewarded
    return (np.where(early, -0.2 * np.maximum(0.0, not_open - move), 0.0)
            + np.where(waiting, -0.5 * (1.0 - move), 0.0)
            + np.where(hesitating, -0.2 * (1.0 + move), 0.0))


def policy_observation(*, qpos, qvel, tcp, command_tcp, goal_xy, touch, grip, rest_z,
                       hover_z, progress):
    """Policy 的 46 维输入，单环境和并行环境共用。所有参数的第一维都是环境编号。

    只使用相对位置，不包含绝对 XY 坐标，因此在桌面任何位置都是同一个任务。
    """
    cube = qpos[:, 9:12]
    hover = np.column_stack([goal_xy, np.full(len(qpos), hover_z)])
    relative = np.concatenate([
        cube - tcp,                         # 3维：TCP 到方块
        goal_xy - cube[:, :2],              # 2维：方块到目标
        hover - tcp,                        # 3维：TCP 到悬停点
    ], axis=1)
    height = cube[:, 2:] - rest_z[:, None]
    return np.concatenate([
        relative, np.tanh(relative / 0.1), np.tanh(relative / 0.02),    # 24维：粗、中、细三种尺度
        height, np.tanh(height / 0.02), tcp[:, 2:],                     # 3维：高度
        command_tcp - tcp,                                              # 3维：控制目标的领先量
        qpos[:, 7:9].sum(axis=1, keepdims=True), grip[:, None] / 255.0,  # 2维：夹爪宽度和指令
        qpos[:, 12:16], qvel[:, 9:12],                                  # 7维：方块姿态和速度
        touch, progress,                                                # 3+4维：接触和任务进度
    ], axis=1).astype(np.float32)


class PickPlaceGymEnv(gym.Env):
    """单环境版本，用于观看和逐个评估。4 维 Cartesian Action，每次 step 为一次 50 Hz 决策。

    方块和目标在整个可操作桌面上随机。训练使用 warp_env.py 中的并行版本。
    """

    def __init__(self, backend="cpu"):
        self.sim = PickPlaceEnv(backend=backend)
        # 供 IK 重复使用的计算空间
        self.scratch = (mujoco.MjData(self.sim.model), mujoco.MjData(self.sim.model))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(46,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def _score(self):
        sim, state = self.sim, self.sim.state
        return float(stage_score(
            qpos=state["qpos"][None], tcp=state["tcp"][None], goal_xy=state["goal_xy"][None],
            left=np.array([state["left"]]), right=np.array([state["right"]]),
            grip=state["ctrl"][7:8], rest_z=np.array([sim.rest_z]), hover_z=sim.hover_z,
            lift_rewarded=np.array([sim.lift_rewarded]),
            place_pending=np.array([sim.place_pending]),
            place_rewarded=np.array([sim.place_rewarded]),
        )[0])

    def _policy_obs(self):
        sim, state, cmd = self.sim, self.sim.state, self.scratch[0]
        cmd.qpos[:] = state["qpos"]
        cmd.qpos[:7] = state["ctrl"][:7]
        mujoco.mj_kinematics(sim.model, cmd)
        return policy_observation(
            qpos=state["qpos"][None], qvel=state["qvel"][None], tcp=state["tcp"][None],
            command_tcp=cmd.site("tcp").xpos[None], goal_xy=state["goal_xy"][None],
            touch=np.array([[state["left"], state["right"], state["grounded"]]]),
            grip=state["ctrl"][7:8], rest_z=np.array([sim.rest_z]), hover_z=sim.hover_z,
            progress=np.array([[sim.grasp_rewarded, sim.lift_rewarded,
                                sim.place_pending, sim.place_rewarded]]),
        )[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)            # 设置 self.np_random
        # 每回合抽取新的场景种子，0~9999 留给最终评估
        scene_seed = int(self.np_random.integers(10_000, 2**31))
        if options and "scene_seed" in options:
            scene_seed = options["scene_seed"]
        _, info = self.sim.reset(seed=scene_seed, wide=True)
        # 保存初始姿态，整个 Episode 都用它作为 target_R
        self.home_R = self.sim.data.site("tcp").xmat.reshape(3, 3).copy()
        self.score = self._score()
        return self._policy_obs(), info

    def step(self, action):
        joint_action = cartesian_to_joint_action(
            self.sim.model, self.sim.data, action, self.home_R, scratch=self.scratch
        )
        state = self.sim.state
        penalty = gripper_penalty(
            np.asarray(action)[None], qpos=state["qpos"][None], tcp=state["tcp"][None],
            left=np.array([state["left"]]), right=np.array([state["right"]]),
            grip=state["ctrl"][7:8],
            place_pending=np.array([self.sim.place_pending]),
            place_rewarded=np.array([self.sim.place_rewarded]),
        )[0]
        _, _, terminated, truncated, info = policy_step(self.sim, joint_action)
        score = self._score()
        reward = float(score - self.score + penalty)
        self.score = score
        return self._policy_obs(), reward, terminated, truncated, info


# ===== 手写 IK Baseline：保留双精度状态和逐帧验收 =====
def run_motion(env, obs, target_q, target_pos, viewer=None, *, verbose=True, lift_seconds=1.5):
    """手写控制器确定各阶段的动作，环境执行动作并返回新观测。"""
    model, data = env.model, env.data
    home_q = obs["qpos"][:7].copy()
    pre_q = target_q
    grasp_q = None
    goal_xy = obs["goal_xy"]
    start_time = time.perf_counter()
    next_report = 0.0
    released = False
    action = np.empty(model.nu)

    def move(q0, q1, start, duration):
        return q0 + smooth(t, start, duration) * (q1 - q0)

    while viewer is None or viewer.is_running():
        t = obs["time"]
        cube, tcp = obs["cube"], obs["tcp"]
        both = obs["left"] and obs["right"]
        grounded, error_xy = obs["grounded"], obs["error_xy"]

        # 等待方块落地，再按实测的中心高度规划抓取点和放置点。
        if t >= 2.5 and grasp_q is None:
            if not grounded or np.linalg.norm(tcp - target_pos) > 0.003:
                raise EpisodeFailure("Cube or gripper not ready for grasp")
            rest_z = cube[2]
            grasp_q = solve_ik(model, data, cube)
            # 目标上方和落点共用 XY，先把方块搬到目标上方，再降低高度。
            hover_pos = env.hover_pos
            place_pos = np.array([*goal_xy, rest_z])
            hover_q = solve_ik(model, data, hover_pos)
            place_q = solve_ik(model, data, place_pos)
            if any(q is None for q in (grasp_q, hover_q, place_q)):
                raise EpisodeFailure("IK failed for grasp, hover or place")

        # 闭合后到放置前，都要确保双指仍然接触方块。
        if 5.5 <= t < 13.5 and not both:
            raise EpisodeFailure(f"Lost grip at {t:.3f} s")
        if 7.5 <= t < 11.5 and (grounded or cube[2] - rest_z < 0.08):
            raise EpisodeFailure(f"Carry height too low at {t:.3f} s")

        if t < 2.5:
            phase = "Approach"
            q = move(home_q, pre_q, 1.0, 1.0)
        elif t < 5.5:
            phase = "Descend" if t < 4.5 else "Grasp"
            q = move(pre_q, grasp_q, 2.5, 1.5)
        elif t < 9.0:
            phase = "Lift"
            q = move(grasp_q, pre_q, 5.5, lift_seconds)
        elif t < 11.5:
            phase = "Transfer"
            q = move(pre_q, hover_q, 9.0, 2.0)
        elif t < 13.5:
            phase = "Lower"
            q = move(hover_q, place_q, 11.5, 1.5)
        elif t < 14.5:
            phase = "Release"
            if not released:
                if not (both and grounded and error_xy < 0.005):
                    raise EpisodeFailure("Release blocked: check contact and target XY")
                released = True
            q = place_q
        else:
            phase = "Retreat" if t < 16.5 else "Verify"
            if not grounded or (obs["left"] or obs["right"]):
                raise EpisodeFailure("Cube not released cleanly")
            q = move(place_q, hover_q, 14.5, 1.5)

        # action[7] 是夹爪指令。握住时保持 0，到达目标并落地后再张开。
        action[:7] = q
        close = smooth(t, 4.5, 0.5)
        reopen = smooth(t, 13.5, 0.5)
        action[7] = 255 * (1 - close + reopen)

        if verbose and t >= next_report:
            print(f"{t:4.1f}s {phase:8s} | cube={cube.round(5)} | "
                  f"XY={error_xy * 1000:.2f} mm | both={both} | floor={grounded}")
            next_report += 0.5

        _, _, terminated, truncated, info = env.step(action)
        obs = env.state
        if viewer is not None:
            viewer.sync()
            time.sleep(max(0.0, start_time + data.time - time.perf_counter()))
        if terminated:
            if verbose:
                print(f"PASS: max XY error in final second = {info['max_xy_mm']:.3f} mm")
            return info["max_xy_mm"]
        if truncated:
            raise EpisodeFailure("Final placement check failed at 17.5 s")


def run_episode(model, data, seed=None, *, display=False, verbose=True, backend="cpu"):
    """可视化、无窗口和批量三种模式使用同一套规划与控制。"""
    env = PickPlaceEnv(model, data, backend=backend)
    # 21.2 的 Warp 版本采用较平缓的抬升。CPU 保留原轨迹，验收条件相同。
    lift_seconds = 1.8 if backend == "warp" else 1.5
    env.reset(seed)
    obs = env.state
    target_pos = obs["cube"].copy()
    target_pos[2] = env.hover_z
    target_q = solve_ik(model, data, target_pos)
    if target_q is None:
        raise EpisodeFailure("IK failed before approach")

    if verbose:
        print(f"Seed: {seed} | cube XY: {target_pos[:2]} | goal XY: {data.site('goal').xpos[:2]}")
        print("Target Joint Angles (rad):", target_q)
    if display:
        import mujoco.viewer as viewer_api
        with viewer_api.launch_passive(model, data) as viewer:
            return run_motion(env, obs, target_q, target_pos, viewer,
                              verbose=verbose, lift_seconds=lift_seconds)
    return run_motion(env, obs, target_q, target_pos, verbose=verbose, lift_seconds=lift_seconds)


# ===== 批量评估 =====
def run_batch(model, data, episodes, *, start_seed=0, csv_path=None, backend="cpu"):
    """完整运行连续的种子，只有通过验收的回合才参与误差均值计算。"""
    if episodes <= 0 or start_seed < 0:
        raise ValueError("Expected episodes > 0 and start_seed >= 0")
    errors, failed_seeds = [], []
    # x 模式避免覆盖上一批实验，失败回合的误差留空。
    output = open(csv_path, "x", encoding="utf-8", newline="") if csv_path else nullcontext()
    with output as stream:
        if stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "success", "max_xy_mm", "reason"])
        for i in range(episodes):
            seed = start_seed + i
            try:
                error = run_episode(model, data, seed, verbose=False, backend=backend)
            except EpisodeFailure as exc:
                failed_seeds.append(seed)
                reason, error = str(exc), None
                status = f"FAIL | {reason}"
            else:
                errors.append(error)
                reason = ""
                status = f"PASS | {error:.3f} mm"
            print(f"Episode {i+1}/{episodes} | Seed {seed} | {status}", flush=True)
            if stream:
                writer.writerow([seed, int(error is not None), error, reason])
                stream.flush()

    print("\n========== RESULTS ==========")
    print(f"Total Episodes: {episodes}")
    print(f"Success: {len(errors)}")
    print(f"Failure: {len(failed_seeds)}")
    print(f"Success Rate: {len(errors) / episodes:.2%}")
    if errors:
        print(f"Average Error: {np.mean(errors):.3f} mm")
        print(f"Max Error: {max(errors):.3f} mm")
    print(f"Failed Seeds: {failed_seeds}")
    return errors, failed_seeds


# ===== 第 22.3 步：PPO 训练 =====
def train_ppo(timesteps, *, backend="cpu", n_envs=None, out="models", resume=None,
              max_decisions=550, learning_rate=3e-4, std=None, gamma=0.95, device=None,
              n_steps=None, seed=0, lr_decay=False):
    """PPO 训练，使用 warp_env.py 中的并行环境。

    backend="warp"：物理由 MuJoCo-Warp 在 GPU 上计算，默认 512 个环境。
    backend="cpu"：物理由 CPU MuJoCo 多线程计算，默认 64 个环境。
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.running_mean_std import RunningMeanStd
    from stable_baselines3.common.vec_env import VecNormalize
    from warp_env import WarpPickPlaceVecEnv

    stages = ("grasp_rewarded", "lift_rewarded", "placed", "place_rewarded")
    n_envs = n_envs or (512 if backend == "warp" else 64)
    out = Path(__file__).resolve().parent / out
    out.mkdir(exist_ok=True)

    class StageCallback(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            # 只统计最近 100 个 Episode 中从头开始的
            episodes = [ep for ep in self.model.ep_info_buffer if ep["from_start"]]
            if episodes:
                for name in stages:
                    rate = np.mean([ep[name] for ep in episodes])
                    self.logger.record(f"rollout/{name}", rate)
            # 每 20 次更新保存一次，意外中断也不会丢失全部进度
            if self.model.num_timesteps // (20 * self.model.n_steps * n_envs) != self.saved:
                self.saved = self.model.num_timesteps // (20 * self.model.n_steps * n_envs)
                save()

        saved = 0

    def save():
        # 最新模型，以及按训练步数命名的检查点（用于评估后挑选最好的）
        for folder in (out, out / f"step_{model.num_timesteps}"):
            folder.mkdir(exist_ok=True)
            model.save(folder / "ppo_pickplace")
            venv.save(str(folder / "vec_normalize.pkl"))

    if lr_decay:
        # 学习率线性降到 0，避免训练后期成功率来回波动
        initial_lr = learning_rate
        learning_rate = lambda remaining: initial_lr * remaining

    venv = WarpPickPlaceVecEnv(n_envs, seed=seed, max_decisions=max_decisions, staged_starts=0.6,
                               backend=backend, device=device)
    # 每次更新前收集的数据量 = 每个环境的决策数 n_steps × 环境数
    rollout = n_steps * n_envs if n_steps else max(8192, 16 * n_envs)
    batch_size = rollout // 16
    if resume:
        # 从已有模型继续训练
        resume = Path(resume)
        venv = VecNormalize.load(str(resume / "vec_normalize.pkl"), venv)
        venv.gamma, venv.ret_rms = gamma, RunningMeanStd(shape=())   # 重新统计奖励尺度
        model = PPO.load(resume / "ppo_pickplace", env=venv, device="cpu",
                         custom_objects={"learning_rate": learning_rate},
                         n_steps=rollout // n_envs, batch_size=batch_size, target_kl=0.02,
                         gamma=gamma)
    else:
        # 自动归一化 Observation 和 Reward
        venv = VecNormalize(venv, gamma=gamma)
        model = PPO("MlpPolicy", venv, n_steps=rollout // n_envs, batch_size=batch_size,
                    learning_rate=learning_rate, gamma=gamma, target_kl=0.03, seed=seed,
                    policy_kwargs={"net_arch": [128, 128], "log_std_init": -0.5}, device="cpu", verbose=1)
    if std is not None:
        # 重新设定探索幅度，用于继续训练时跳出局部最优
        model.policy.log_std.data.fill_(float(np.log(std)))
    try:
        model.learn(total_timesteps=timesteps, callback=StageCallback(),
                    reset_num_timesteps=not resume)
    except KeyboardInterrupt:
        print("Training stopped early, saving current model...")
    save()
    print(f"Saved to {out}")
    venv.close()


def load_policy(model_dir, env):
    """返回 obs -> action 的函数。加载网络参数和归一化统计量，不再更新。"""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    norm = VecNormalize.load(
        str(Path(model_dir) / "vec_normalize.pkl"), DummyVecEnv([lambda: env])
    )
    norm.training = False
    model = PPO.load(Path(model_dir) / "ppo_pickplace", device="cpu")
    return lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]


def evaluate_policy(model_dir, episodes, *, start_seed=0, backend="cpu", device=None):
    """用训练时未出现过的场景种子（0~9999）和原有验收标准评估。"""
    if episodes < 1 or not 0 <= start_seed <= 10_000 - episodes:
        raise ValueError("Evaluation seeds must stay within 0-9999")
    if backend == "warp":
        return _evaluate_parallel(model_dir, episodes, start_seed, device)
    env = PickPlaceGymEnv(backend=backend)
    policy = load_policy(model_dir, env)
    names = ("grasp_rewarded", "lift_rewarded", "placed", "place_rewarded", "is_success")
    results, errors = [], []
    for seed in range(start_seed, start_seed + episodes):
        obs, info = env.reset(options={"scene_seed": seed})
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
        results.append([info[name] for name in names])
        if info["is_success"]:
            errors.append(info["max_xy_mm"])
        else:
            d = np.linalg.norm(env.sim.state["tcp"] - env.sim.hover_pos) * 1000
            print(f"Seed {seed}: FAIL | xy={info['xy_mm']:.1f} mm | hover={d:.1f} mm | "
                  f"{dict(zip(names, results[-1]))}", flush=True)
    rates = np.mean(results, axis=0)
    print(f"\nEpisodes: {episodes} | seeds {start_seed}-{start_seed + episodes - 1}")
    for name, rate in zip(names, rates):
        print(f"{name:15s} {rate:.1%}")
    if errors:
        print(f"XY error of successes: mean {np.mean(errors):.2f} mm, max {max(errors):.2f} mm")
    return rates[-1]


def _evaluate_parallel(model_dir, episodes, start_seed, device=None):
    """在 MuJoCo-Warp 中同时跑完所有评估场景，场景和验收标准与 CPU 评估相同。"""
    from warp_env import WarpPickPlaceVecEnv

    env = WarpPickPlaceVecEnv(episodes, auto_reset=False, backend="warp", device=device)
    policy = load_policy(model_dir, PickPlaceGymEnv())
    seeds = np.arange(start_seed, start_seed + episodes)
    obs = env.reset(seeds)
    for _ in range(875):
        env.step_async(policy(obs))
        obs, *_ = env.step_wait()
    hover = np.linalg.norm(env.tcp - env.hover_pos, axis=1) * 1000
    for i in np.flatnonzero(~env.success):
        print(f"Seed {seeds[i]}: FAIL | xy={env.error_xy[i] * 1000:.1f} mm | hover={hover[i]:.1f} mm")
    print(f"\nMuJoCo-Warp on {env.physics.device} | Episodes: {episodes} | "
          f"seeds {seeds[0]}-{seeds[-1]}")
    for name in ("grasp_rewarded", "lift_rewarded", "placed", "place_rewarded"):
        print(f"{name:15s} {getattr(env, name).mean():.1%}")
    print(f"{'is_success':15s} {env.success.mean():.1%}")
    if env.success.any():
        errors = env.max_error_mm[env.success]
        print(f"XY error of successes: mean {errors.mean():.2f} mm, max {errors.max():.2f} mm")
    return env.success.mean()


def watch_policy(model_dir, *, seed=0, backend="cpu"):
    import mujoco.viewer as viewer_api

    env = PickPlaceGymEnv(backend=backend)
    policy = load_policy(model_dir, env)
    obs, info = env.reset(options={"scene_seed": seed})
    n, done = 0, False
    with viewer_api.launch_passive(env.sim.model, env.sim.data) as viewer:
        while viewer.is_running() and not done:
            start = time.perf_counter()
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            n += 1
            viewer.sync()
            if n % 50 == 0:
                state = env.sim.state
                dist = np.linalg.norm(state["tcp"] - state["cube"])
                print(f"{n / 50:4.1f}s | dist={dist * 100:5.1f} cm | "
                      f"grip={state['ctrl'][7]:5.0f} | "
                      f"touch={state['left']:d}{state['right']:d} | "
                      f"cube_z={state['cube'][2]:.3f} | xy={state['error_xy'] * 1000:6.1f} mm")
            time.sleep(max(0.0, 0.02 - (time.perf_counter() - start)))
    print({k: info[k] for k in ("grasp_rewarded", "lift_rewarded",
                                "place_rewarded", "is_success")})

# ===== 独立测试，不干扰场景重置 =====
def test_policy(*, backend="cpu"):
    env = PickPlaceEnv(backend=backend)
    observation, _ = env.reset(seed=42)
    # 执行50次Policy决策，并用物理坐标独立验证奖励。
    for i in range(50):
        d = env.data
        before = np.linalg.norm(d.site("tcp").xpos - d.body("cube").xpos)
        action = simple_policy(observation)
        observation, reward, terminated, truncated, info = policy_step(env, action)
        after = np.linalg.norm(d.site("tcp").xpos - d.body("cube").xpos)
        assert not (terminated or truncated)
        assert info["task_reward"] == 0.0
        np.testing.assert_allclose(info["reach_reward"], 10*(before-after), atol=2e-6)
        parts = ("task", "reach", "grasp", "lift", "transport", "place")
        assert np.isclose(reward, sum(info[name + "_reward"] for name in parts))
        assert all(info[name + "_reward"] == 0 for name in parts if name != "reach")
        if i == 0:
            print(f"First decision: {before:.7f} -> {after:.7f} m, reward={reward:.7f}")

    actual_angle, target_angle = observation[0], observation[39]
    print(f"50 decisions, {env.steps} steps, {d.time:.3f} s, "
          f"target={target_angle:.7f}, actual={actual_angle:.7f} rad")
    assert env.steps == 500 and np.isclose(d.time, 1.0)
    if backend == "warp":
        gpu = env._warp.data
        assert gpu.qpos.device.is_cuda and info["backend"] == "warp"
        np.testing.assert_allclose(gpu.time.numpy()[0], d.time, atol=2e-5)
        np.testing.assert_array_equal(gpu.qpos.numpy()[0], d.qpos)
        np.testing.assert_array_equal(gpu.qvel.numpy()[0], d.qvel)
        print("CUDA simulation time, positions and velocities PASS")
    assert np.isclose(target_angle, 0.1, atol=1e-6)
    assert abs(actual_angle - target_angle) < 0.001


def run_tests(*, backend="cpu"):
    env = PickPlaceEnv(backend=backend)
    model, data = env.model, env.data
    obs, _ = env.reset(seed=42)
    assert obs.shape == (47,) and obs.dtype == np.float32
    assert np.isfinite(obs).all()
    expected = np.r_[data.qpos, data.qvel, data.site("tcp").xpos,
                     data.site("goal").xpos[:2], 0, 0, 0, data.ctrl]
    np.testing.assert_allclose(obs, expected)
    env.step(data.ctrl.copy())
    again, _ = env.reset(seed=42)
    np.testing.assert_array_equal(obs, again)
    assert data.time == 0 and env.steps == 0

    # 测试绝对动作映射、零增量和两侧饱和。
    low, high = model.actuator_ctrlrange.T
    mid = (low + high) / 2
    for sign, limit in [(-1, low), (1, high)]:
        action = np.full(8, sign)
        np.testing.assert_allclose(action_to_ctrl(model, action), limit)
        np.testing.assert_allclose(delta_action_to_ctrl(model, limit, action), limit)
    np.testing.assert_array_equal(delta_action_to_ctrl(model, mid, np.zeros(8)), mid)

    # 每个物理步的目标增量应当相同。
    seq = get_control_sequence(model, mid, np.ones(8))
    assert seq.shape == (10, 8) and np.isclose(env.dt, 1/500)
    assert np.isclose(len(seq)*env.dt, 1/50)
    delta = np.array([0.02]*7 + [10.2])
    np.testing.assert_allclose(seq, mid + np.arange(1, 11)[:, None]*delta/10, atol=1e-12)
    print("Observation (47,) float32, actions and sequence (10, 8) PASS")

    near = np.zeros(47, dtype=np.float32)
    far = near.copy()
    far[31] = 0.1
    for a, b, expected in [(far, near, 1), (near, far, -1), (far, far, 0)]:
        np.testing.assert_allclose(compute_reach_reward(a, b), expected)
    print("Reach reward +1, -1, 0 PASS")
    test_policy(backend=backend)

    for seed in (None, 42):
        error = run_episode(model, data, seed, verbose=False, backend=backend)
        assert error < 5
        print(f"Seed {seed}: PASS {error:.4f} mm")
    errors, failed = run_batch(model, data, 5, backend=backend)
    assert len(errors) == 5 and not failed
    print("All tests passed")

def test_gym(*, backend="cpu"):
    from stable_baselines3.common.env_checker import check_env

    env = PickPlaceGymEnv(backend=backend)
    check_env(env)
    print("check_env PASS")

    # 场景可复现，且每回合不同
    scenes = [env.reset(seed=s)[1]["seed"] for s in (42, None, None, 42)]
    assert scenes[0] == scenes[3] and len(set(scenes)) == 3
    print("Random scenes PASS")

    # 垂直下降 1 秒，再停 0.5 秒
    for action, count in [([0, 0, -1, 1], 50), ([0, 0, 0, 0], 25)]:
        for _ in range(count):
            env.step(action)
        print("TCP:", env.sim.state["tcp"].round(3))

    # 用随机动作跑完一个 Episode
    env.reset(seed=0)
    env.action_space.seed(0)
    total, n, done = 0.0, 0, False
    start = time.perf_counter()
    while not done:
        action = env.action_space.sample()
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        n += 1
        done = terminated or truncated
    speed = n / (time.perf_counter() - start)
    assert n == 875
    print(f"{n} decisions | reward={total:.3f} | "
          f"success={info['is_success']} | {speed:.0f} steps/s")

def test_parallel():

    import warp as wp
    import mujoco_warp as mjw

    wp.init()

    # 创建原来的环境
    env = PickPlaceEnv()
    env.reset(seed=42)

    # 并行环境数量
    nworld = 4

    with wp.ScopedDevice("cuda:0"):

        # 将模型上传到 GPU
        m = mjw.put_model(env.model)

        # 创建多个独立的物理状态
        d = mjw.put_data(
            env.model,
            env.data,
            nworld=nworld,
            nconmax=64,
            njmax=256
        )

        print("qpos:", d.qpos.shape)
        print("qvel:", d.qvel.shape)
        print("ctrl:", d.ctrl.shape)

def main():
    parser = argparse.ArgumentParser(description="Franka Panda pick and place")
    parser.add_argument("--backend", choices=("cpu", "warp"), default="cpu",
                        help="Physics engine: CPU MuJoCo (default) or MuJoCo-Warp on CUDA.")
    parser.add_argument("--headless", action="store_true", help="Run 17.5 s without the viewer.")
    parser.add_argument("--seed", type=int, help="Scene seed or first seed of a batch.")
    parser.add_argument("--episodes", type=int, help="Number of headless episodes (default first seed 0).")
    parser.add_argument("--csv", type=Path, help="Save batch results to a new CSV file.")
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--test", action="store_true", help="Run all tests headlessly.")
    tests.add_argument("--test-policy", action="store_true", help="Run 50 policy decisions.")
    tests.add_argument("--test-gym", action="store_true", help="Check the Gymnasium environment.")
    tests.add_argument("--train", type=int, metavar="STEPS", help="Train PPO for STEPS decisions.")
    parser.add_argument("--resume", type=Path, metavar="DIR", help="Continue training a saved policy.")
    parser.add_argument("--out", default="models", metavar="DIR",
                        help="Where --train saves models (default: models).")
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate.")
    parser.add_argument("--envs", type=int, help="Parallel environments (default: 512 warp, 64 cpu).")
    parser.add_argument("--n-steps", type=int,
                        help="Decisions per environment between PPO updates.")
    parser.add_argument("--train-seed", type=int, default=0, help="Random seed for training.")
    parser.add_argument("--lr-decay", action="store_true",
                        help="Decrease the learning rate linearly to zero.")
    parser.add_argument("--std", type=float, help="Reset exploration noise when training.")
    tests.add_argument("--eval", type=Path, metavar="DIR",
                       help="Evaluate a trained policy (--episodes, default 100).")
    tests.add_argument("--watch", type=Path, metavar="DIR", help="Watch a trained policy.")

    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.csv and args.episodes is None:
        parser.error("--csv requires --episodes")

    if args.backend == "warp":
        print("MuJoCo Warp | cuda:0 | loading GPU kernels...", flush=True)
    if args.test:
        return run_tests(backend=args.backend)
    if args.test_policy:
        return test_policy(backend=args.backend)
    if args.test_gym:
        return test_gym(backend=args.backend)
    if args.train:
        return train_ppo(args.train, backend=args.backend, resume=args.resume,
                         std=args.std, learning_rate=args.lr, n_envs=args.envs,
                         out=args.out, n_steps=args.n_steps, seed=args.train_seed,
                         lr_decay=args.lr_decay)
    if args.eval:
        return evaluate_policy(args.eval, args.episodes or 100, start_seed=args.seed or 0,
                               backend=args.backend)
    if args.watch:
        return watch_policy(args.watch, seed=args.seed or 0, backend=args.backend)
    model = build_model()
    data = mujoco.MjData(model)
    if args.episodes is not None:
        try:
            run_batch(model, data, args.episodes, start_seed=args.seed or 0,
                      csv_path=args.csv, backend=args.backend)
        except FileExistsError:
            parser.error(f"Refusing to overwrite {args.csv}. Choose a new file.")
    else:
        try:
            result = run_episode(model, data, args.seed, display=not args.headless,
                                 backend=args.backend)
            if result is None:
                print("Viewer closed before verification. No result recorded.")
        except EpisodeFailure as exc:
            raise SystemExit(f"FAIL: {exc}") from exc


if __name__ == "__main__":
    main()
