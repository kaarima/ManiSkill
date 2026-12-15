"""Checks that the Koch v1.1 model follows the LeRobot koch_follower calibration:
LeRobot motor names, and 0 in the middle of each joint's range of motion."""

import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

KOCH_URDF = os.path.join(
    os.path.dirname(__file__),
    "..",
    "mani_skill/assets/robots/koch/follower_arm_v1.1.urdf",
)
LEROBOT_KOCH_MOTORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# TCP positions in the base_link frame, computed with the model from before the
# remodel at the old rest and elevated_turn keyframes. The remodel only moves joint
# zeros, so the new keyframes must put the TCPs at the same place.
EXPECTED_TCP_POSITIONS = {
    "rest": {
        "gripper_tcp": [0.00217, -0.174953, 0.015402],
        "gripper_tcp2": [0.001929, -0.19153, 0.044597],
    },
    "elevated_turn": {
        "gripper_tcp": [-0.00583, -0.207966, 0.069818],
        "gripper_tcp2": [0.045557, -0.196064, 0.073752],
    },
}


def _urdf_revolute_joints():
    root = ET.parse(KOCH_URDF).getroot()
    joints = []
    for joint in root.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        limit = joint.find("limit")
        joints.append(
            (joint.get("name"), float(limit.get("lower")), float(limit.get("upper")))
        )
    return joints


def test_koch_urdf_joint_names_match_lerobot():
    assert [name for name, _, _ in _urdf_revolute_joints()] == LEROBOT_KOCH_MOTORS


def test_koch_urdf_joint_limits_centered_on_zero():
    for name, lower, upper in _urdf_revolute_joints():
        assert lower < 0 < upper, name
        assert lower == pytest.approx(-upper), name


@pytest.mark.parametrize("keyframe", list(EXPECTED_TCP_POSITIONS.keys()))
def test_koch_keyframes_keep_the_same_pose(keyframe):
    import gymnasium as gym

    import mani_skill.envs  # noqa: F401

    env = gym.make("Empty-v1", robot_uids="koch-v1.1")
    env.reset(seed=0)
    agent = env.unwrapped.agent
    assert [j.name for j in agent.robot.active_joints] == LEROBOT_KOCH_MOTORS

    agent.robot.set_qpos(agent.keyframes[keyframe].qpos)
    base_inv = agent.robot.pose.inv()
    for link_name, expected in EXPECTED_TCP_POSITIONS[keyframe].items():
        link = agent.robot.links_map[link_name]
        p = (base_inv * link.pose).p[0].cpu().numpy()
        np.testing.assert_allclose(p, expected, atol=1e-4, err_msg=link_name)
    env.close()
