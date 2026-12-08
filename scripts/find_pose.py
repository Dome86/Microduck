"""Find and measure a resting pose for the Microduck (e.g. a "play dead" pose).

Edit POSE below, run the script, look at the duck and read the measured values.
The duck is dropped onto its back with the joint targets from POSE, the
simulation runs until it rests, and the script prints what a task config needs:
trunk height, gravity direction in the trunk frame, and the joint angles.

    uv run mjpython scripts/find_pose.py            # measure, then open the viewer
    uv run python scripts/find_pose.py --no-viewer  # measure only
"""

import argparse
import math
import time

import mujoco
import numpy as np

SCENE = "src/mjlab_microduck/robot/microduck/scene.xml"

# Joint targets in rad. Joints not listed keep their STAND value.
POSE = {
    "left_hip_pitch": -1.5,
    "right_hip_pitch": 1.5,
    "left_knee": -0.0,
    "right_knee": 0.0,
    "left_ankle": 0.0,
    "right_ankle": 0.0,
    "head_yaw": 0.5,
    "head_roll": 0.3,
    "mouth": 0.2,
}

SETTLE_SECONDS = 4.0


def joint_names(model):
    names = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j))
    return names


def build(scene, pose):
    model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    mujoco.mj_resetDataKeyframe(model, data, key)

    targets = {}
    for name in joint_names(model):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr = model.jnt_qposadr[jid]
        if name in pose:
            lo, hi = model.jnt_range[jid]
            if not lo <= pose[name] <= hi:
                raise ValueError(f"{name}={pose[name]} is outside the joint range [{lo:.3f}, {hi:.3f}]")
            data.qpos[adr] = pose[name]
        targets[name] = float(data.qpos[adr])
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        data.ctrl[aid] = targets[name]

    # Trunk on its back: pitch -90 deg about the y axis, a few cm above the floor.
    half = math.radians(-90.0) / 2.0
    data.qpos[0:3] = (0.0, 0.0, 0.08)
    data.qpos[3:7] = (math.cos(half), 0.0, math.sin(half), 0.0)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return model, data, targets


def settle(model, data, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def report(model, data, targets):
    rot = data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")].reshape(3, 3)
    gravity_b = rot.T @ np.array([0.0, 0.0, -1.0])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -gravity_b[2]))))
    print(f"\ntrunk height z        : {data.qpos[2]:.4f} m")
    print(f"gravity in trunk frame: [{gravity_b[0]:+.3f}, {gravity_b[1]:+.3f}, {gravity_b[2]:+.3f}]")
    print(f"tilt from upright     : {tilt:.1f} deg")
    print(f"trunk speed           : {np.linalg.norm(data.qvel[0:3]):.4f} m/s (near 0 = at rest)")
    print(f"\n{'joint':18s} {'target':>8s} {'actual':>8s} {'error':>8s}   (rad)")
    for name, target in targets.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        actual = float(data.qpos[model.jnt_qposadr[jid]])
        flag = "  <-- not reached" if abs(actual - target) > 0.15 else ""
        print(f"{name:18s} {target:+8.3f} {actual:+8.3f} {actual - target:+8.3f}{flag}")


def show(model, data):
    """Open the viewer and keep simulating so the duck holds the pose."""
    import mujoco.viewer

    print("\nViewer open: the duck holds the pose. Close the window to exit.")
    try:
        # Passive viewer: what `mjpython` provides (needed on macOS).
        viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    except RuntimeError:
        # Plain `python`: fall back to the blocking viewer.
        mujoco.viewer.launch(model, data)
        return
    with viewer:
        while viewer.is_running():
            start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default=SCENE, help="Path to the scene XML")
    parser.add_argument("--no-viewer", action="store_true", help="Print the measurements only")
    args = parser.parse_args()

    model, data, targets = build(args.scene, POSE)
    settle(model, data, SETTLE_SECONDS)
    report(model, data, targets)

    if not args.no_viewer:
        show(model, data)


if __name__ == "__main__":
    main()
