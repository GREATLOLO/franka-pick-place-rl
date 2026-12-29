import mujoco
import mujoco.viewer
import time

model = mujoco.MjModel.from_xml_path(
    "mujoco_menagerie/franka_emika_panda/scene.xml"
)

data = mujoco.MjData(model)

mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        if data.time < 2:
            data.ctrl[0] = 0

        elif data.time < 4:
            data.ctrl[0] = 0.5

        elif data.time < 6:
            data.ctrl[7] = 0
        elif data.time < 8:
            data.ctrl[7] = 255

        else:
            data.ctrl[0] = 0

        mujoco.mj_step(model, data)

        if int(data.time / model.opt.timestep) % 250 == 0:

            mujoco.mj_forward(model, data)

            print("Time:", round(data.time, 2))
            print("Joint:", data.qpos[:7].round(3))
            print("Hand:", data.body("hand").xpos.round(3))
            print("--------------------")

        viewer.sync()

        time.sleep(model.opt.timestep)

print("Joint Position:")
print(data.qpos[:7])

print("Hand Position:")
print(data.body("hand").xpos)