

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np


def solve_ik(model, data, target_pos):
    hand_id = model.body("hand").id
    ik_data = mujoco.MjData(model)
    ik_data.qpos[:] = data.qpos

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    max_iterations = 100
    tolerance = 0.0005
    step_size = 0.5

    for i in range(max_iterations + 1):
        mujoco.mj_forward(model, ik_data)
        current_pos = ik_data.body("hand").xpos.copy()
        error = target_pos - current_pos
        distance = np.linalg.norm(error)
        print(f"Iteration {i}: Error = {distance:.6f} m")

        if distance < tolerance:
            return ik_data.qpos[:7].copy()
        if i == max_iterations:
            break

        mujoco.mj_jacBody(model, ik_data, jacp, jacr, hand_id)
        J = jacp[:, :7]
        delta_q = np.linalg.pinv(J) @ error
        ik_data.qpos[:7] = np.clip(
            ik_data.qpos[:7] + step_size * delta_q,
            model.jnt_range[:7, 0],
            model.jnt_range[:7, 1],
        )

    return None


def run_motion(model, data, target_q, target_pos, viewer=None):
    start_q = data.qpos[:7].copy()
    gravity_data = mujoco.MjData(model)
    next_report = 0.0
    start_time = time.perf_counter()

    while viewer is None or viewer.is_running():
        if data.time + 1e-9 >= next_report:
            mujoco.mj_forward(model, data)
            actual_pos = data.body("hand").xpos.copy()
            error_mm = np.linalg.norm(target_pos - actual_pos) * 1000

            next_report += 0.5
            if viewer is None and next_report > 5.0:
                return

        alpha = np.clip(data.time - 1.0, 0.0, 1.0)
        data.ctrl[:7] = (1 - alpha) * start_q + alpha * target_q

        gravity_data.qpos[:] = data.qpos
        gravity_data.qvel[:] = 0

        mujoco.mj_forward(model, gravity_data)

        data.qfrc_applied[:7] = gravity_data.qfrc_bias[:7]
        
        mujoco.mj_step(model, data)

        if viewer is not None:
            viewer.sync()
            time.sleep(max(0.0, start_time + data.time - time.perf_counter()))


def main():
    parser = argparse.ArgumentParser(description="Franka Panda IK tracking")
    parser.add_argument("--headless", action="store_true",
                        help="Run 5 simulated seconds without opening the viewer.")
    args = parser.parse_args()

    relative_scene = Path("mujoco_menagerie/franka_emika_panda/scene.xml")
    scene = Path(__file__).resolve().parent / relative_scene
    if not scene.is_file():
        scene = Path(r"C:\Robotic") / relative_scene

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    current_pos = data.body("hand").xpos.copy()
    target_pos = current_pos + np.array([0.0, 0.05, 0.0])
    print("Current Position (m):", current_pos)
    print("Target Position (m):", target_pos)

    target_q = solve_ik(model, data, target_pos)
    if target_q is None:
        raise SystemExit("IK failed. Motion cancelled.")
    print("Target Joint Angles (rad):", target_q)

    if args.headless:
        run_motion(model, data, target_q, target_pos)
    else:
        import mujoco.viewer as viewer_api

        with viewer_api.launch_passive(model, data) as viewer:
            run_motion(model, data, target_q, target_pos, viewer)


if __name__ == "__main__":
    main()
