"""Tests for LeRobotRealAgent that run without any robot hardware."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("lerobot")

from mani_skill.agents.robots.koch.koch_real import KochRealAgent
from mani_skill.agents.robots.lerobot import manipulator
from mani_skill.agents.robots.lerobot.manipulator import LeRobotRealAgent
from mani_skill.agents.robots.so100.so_100_real import SO100RealAgent

MOTORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


class FakeBus:
    def __init__(self, positions_deg):
        self.motors = {
            name: SimpleNamespace(norm_mode=manipulator.MotorNormMode.RANGE_M100_100)
            for name in MOTORS
        }
        self.positions_deg = dict(positions_deg)

    def sync_read(self, data_name):
        assert data_name == "Present_Position"
        return dict(self.positions_deg)


class FakeRobot:
    def __init__(self, name, positions_deg):
        self.name = name
        self.bus = FakeBus(positions_deg)
        self.sent_actions = []

    def send_action(self, action):
        self.sent_actions.append(action)
        return action


def zero_positions():
    return {name: 0.0 for name in MOTORS}


def test_lerobot_symbols_are_imported():
    assert manipulator._LEROBOT_IMPORT_ERROR is None
    assert callable(manipulator.busy_wait)
    assert manipulator.MotorNormMode.DEGREES.value == "degrees"


@pytest.mark.parametrize("agent_cls", [LeRobotRealAgent, KochRealAgent, SO100RealAgent])
def test_agent_can_be_created(agent_cls):
    agent = agent_cls(FakeRobot("koch_follower", zero_positions()))
    assert agent.real_robot.name == "koch_follower"


@pytest.mark.parametrize("name", ["so100_follower", "so_follower"])
def test_so100_follower_gripper_uses_degrees(name):
    robot = FakeRobot(name, zero_positions())
    SO100RealAgent(robot)
    assert robot.bus.motors["gripper"].norm_mode == manipulator.MotorNormMode.DEGREES


def test_other_robots_keep_their_gripper_mode():
    robot = FakeRobot("koch_follower", zero_positions())
    KochRealAgent(robot)
    assert (
        robot.bus.motors["gripper"].norm_mode
        == manipulator.MotorNormMode.RANGE_M100_100
    )


@pytest.mark.parametrize("name", ["so100_follower", "so_follower"])
def test_so100_follower_elbow_offset_round_trip(name):
    positions = zero_positions()
    positions["elbow_flex"] = 96.8
    robot = FakeRobot(name, positions)
    agent = SO100RealAgent(robot, use_cached_qpos=False)

    qpos = agent.get_qpos()
    assert qpos.shape == (1, len(MOTORS))
    assert torch.isclose(qpos[0, 2], torch.deg2rad(torch.tensor(90.0)), atol=1e-5)

    agent.set_target_qpos(qpos)
    sent = robot.sent_actions[-1]
    assert sent["elbow_flex.pos"] == pytest.approx(96.8, abs=1e-4)


def test_koch_qpos_is_read_without_offsets():
    positions = {name: 10.0 * (i + 1) for i, name in enumerate(MOTORS)}
    robot = FakeRobot("koch_follower", positions)
    agent = KochRealAgent(robot, use_cached_qpos=False)

    qpos = agent.get_qpos()[0].numpy()
    expected = np.deg2rad([positions[name] for name in MOTORS])
    np.testing.assert_allclose(qpos, expected, atol=1e-5)


def test_missing_lerobot_gives_clear_error(monkeypatch):
    monkeypatch.setattr(
        manipulator, "_LEROBOT_IMPORT_ERROR", ImportError("No module named 'lerobot'")
    )
    with pytest.raises(ImportError, match="requires LeRobot"):
        LeRobotRealAgent(FakeRobot("koch_follower", zero_positions()))
