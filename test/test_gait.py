"""Check actual leg geometry, bounded motion, and command loss handling."""

import math

import pytest

from qadru_bot.gait import GAIT_PROFILES, Gait, GaitConfig, inverse_kinematics


def forward_kinematics(angles, side):
    roll, hip, knee = angles
    x = -0.15 * (math.sin(hip) + math.sin(hip + knee))
    down = -0.15 * (math.cos(hip) + math.cos(hip + knee))
    offset = side * 0.05
    return (x, math.cos(roll) * offset - math.sin(roll) * down,
            math.sin(roll) * offset + math.cos(roll) * down)


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('x', [-0.04, 0.0, 0.04])
@pytest.mark.parametrize('height', [0.20, 0.24, 0.26])
def test_ik_matches_leg_geometry(side, x, height):
    target = (x, side * 0.095, -height)
    assert forward_kinematics(inverse_kinematics(*target, side), side) == pytest.approx(target)


@pytest.mark.parametrize('command', [
    (0.12, 0, 0), (-0.12, 0, 0), (0, 0.08, 0), (0, -0.08, 0),
    (0, 0, 0.5), (0, 0, -0.5), (0.12, 0.08, 0.5),
])
@pytest.mark.parametrize('name', GAIT_PROFILES)
def test_motion_is_continuous_and_within_joint_limits(command, name):
    gait = Gait(GaitConfig(gait=name))
    previous = gait.step(0.01, 0)
    for tick in range(1000):
        now = tick * 0.01
        if tick < 700:
            gait.command(*command, now)
        positions = gait.step(0.01, now, 0.04, -0.03)
        assert len(positions) == 12
        for index, (current, last) in enumerate(zip(positions, previous)):
            lower, upper = ((-0.8, 0.8), (-1.5, 1.5), (-2.6, -0.05))[index % 3]
            assert lower <= current <= upper
            assert abs(current - last) < 0.08
        previous = positions
    assert gait.velocity == [0, 0, 0]
    assert gait.activity == 0


@pytest.mark.parametrize('name', GAIT_PROFILES)
def test_watchdog_stops_after_publisher_disappears(name):
    gait = Gait(GaitConfig(gait=name))
    for tick in range(100):
        now = tick * 0.01
        gait.command(0.1, 0, 0.3, now)
        gait.step(0.01, now)
    assert gait.velocity == pytest.approx([min(0.1, gait.profile.max_forward_speed), 0, 0.3])
    for tick in range(100, 250):
        positions = gait.step(0.01, tick * 0.01)
    assert gait.velocity == [0, 0, 0]
    assert positions == pytest.approx(Gait().step(0.01, 0))


def test_nonfinite_command_stops_and_large_commands_are_clamped():
    gait = Gait()
    assert gait.command(100, -100, 100, 0)
    assert gait.target == [0.12, -0.08, 0.5]
    assert not gait.command(float('nan'), 0, 0, 1)
    assert gait.target == [0, 0, 0]
    assert not gait.command(0, float('inf'), 0, 1)
    assert all(math.isfinite(value) for value in gait.step(0.01, 1))


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        GaitConfig(period=-0.1)
    with pytest.raises(ValueError):
        GaitConfig(command_timeout=-1)
    with pytest.raises(ValueError):
        GaitConfig(step_height=float('nan'))
    with pytest.raises(ValueError):
        GaitConfig(gait='gallop')


@pytest.mark.parametrize('start', GAIT_PROFILES)
@pytest.mark.parametrize('finish', GAIT_PROFILES)
def test_gait_switch_decelerates_before_changing_pattern(start, finish):
    gait = Gait(GaitConfig(gait=start))
    for tick in range(100):
        gait.command(0.07, 0.03, 0.2, tick * 0.01)
        gait.step(0.01, tick * 0.01)
    previous = list(gait.positions)
    gait.request_gait(finish)
    assert gait.name == start
    observed_change = False
    for tick in range(100, 300):
        # Even if another publisher keeps driving, switching must first stop.
        gait.command(0.07, 0.03, 0.2, tick * 0.01)
        before = gait.name
        positions = gait.step(0.01, tick * 0.01)
        assert max(abs(a-b) for a, b in zip(previous, positions)) <= 0.060001
        if gait.name != before:
            observed_change = True
            assert gait.activity == 0
            assert gait.velocity == [0, 0, 0]
        previous = positions
    assert gait.name == finish
    assert observed_change == (start != finish)


def test_invalid_gait_request_preserves_motion_and_selection():
    gait = Gait()
    gait.command(0.1, 0, 0, 0)
    with pytest.raises(ValueError):
        gait.request_gait('unknown')
    assert gait.name == 'trot'
    assert gait.pending_gait is None
    assert gait.target == [0.1, 0, 0]


def test_profiles_have_distinct_support_patterns():
    assert GAIT_PROFILES['trot'].phase_offsets == (0, 0.5, 0.5, 0)
    assert GAIT_PROFILES['walk'].phase_offsets == (0, 0.5, 0.25, 0.75)
    crawl = GAIT_PROFILES['crawl']
    for tick in range(1000):
        phase = tick / 1000
        airborne = [(phase + offset) % 1 >= crawl.duty_factor
                    for offset in crawl.phase_offsets]
        assert sum(airborne) <= 1
