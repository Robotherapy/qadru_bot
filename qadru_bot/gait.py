"""Three-axis leg kinematics and selectable flat-ground walking patterns."""

from dataclasses import dataclass
import math


LEGS = ('fl', 'fr', 'rl', 'rr')
HIP_X = (0.24, 0.24, -0.24, -0.24)
SIDES = (1, -1, 1, -1)


@dataclass(frozen=True)
class GaitProfile:
    period: float
    duty_factor: float
    step_height: float
    phase_offsets: tuple
    max_forward_speed: float
    max_lateral_speed: float
    max_yaw_rate: float


# Phase order is FL, FR, RL, RR. Trot alternates diagonal pairs. Crawl uses
# a slow diagonal four-beat sequence; walk uses a faster lateral sequence.
GAIT_PROFILES = {
    'trot': GaitProfile(0.6, 0.6, 0.025, (0.0, 0.5, 0.5, 0.0), 0.12, 0.08, 0.5),
    'crawl': GaitProfile(0.9, 0.8, 0.020, (0.0, 0.5, 0.75, 0.25), 0.07, 0.05, 0.35),
    'walk': GaitProfile(0.7, 0.75, 0.020, (0.0, 0.5, 0.25, 0.75), 0.09, 0.06, 0.4),
}
JOINT_NAMES = tuple(
    joint
    for leg in LEGS
    for joint in (f'thigh_joint_{leg}_x', f'thigh_joint_{leg}_y', f'shank_joint_{leg}')
)


def clamp(value, lower, upper):
    return max(lower, min(upper, value))


def inverse_kinematics(x, y, z, side):
    """Return roll, hip pitch, knee pitch for a foot relative to its hip."""
    offset = side * 0.05
    radius = max(math.hypot(y, z), abs(offset) + 1e-6)
    down = math.sqrt(radius * radius - offset * offset)
    roll = math.atan2(y, -z) - math.atan2(offset, down)
    # Project unreachable targets into the two-link workspace.
    reach = math.hypot(x, down)
    scale = min(1.0, 0.299 / reach)
    x, down = x * scale, down * scale
    cosine = clamp((x * x + down * down - 2 * 0.15**2) / (2 * 0.15**2), -1, 1)
    knee = -math.acos(cosine)
    hip = math.atan2(-x, down) - knee / 2.0
    return (clamp(roll, -0.8, 0.8), clamp(hip, -1.5, 1.5),
            clamp(knee, -2.6, -0.05))


@dataclass(frozen=True)
class GaitConfig:
    gait: str = 'trot'
    # Zero selects the named gait's tuned value; positive values override it.
    period: float = 0.0
    duty_factor: float = 0.0
    step_height: float = 0.0
    stance_height: float = 0.24
    stance_half_width: float = 0.15
    max_forward_speed: float = 0.12
    max_lateral_speed: float = 0.08
    max_yaw_rate: float = 0.5
    linear_acceleration: float = 0.25
    angular_acceleration: float = 0.8
    command_timeout: float = 0.5
    attitude_gain: float = 0.8

    def __post_init__(self):
        if self.gait not in GAIT_PROFILES:
            raise ValueError('gait must be trot, crawl or walk')
        if not all(math.isfinite(v) for key, v in vars(self).items() if key != 'gait'):
            raise ValueError('Gait parameters must be finite')
        if (self.period != 0 and not 0.3 <= self.period <= 2.0
                or self.duty_factor != 0 and not 0.5 <= self.duty_factor <= 0.8):
            raise ValueError('Invalid gait period or duty factor')
        if self.step_height != 0 and not 0.005 <= self.step_height <= 0.05:
            raise ValueError('step_height must be 0 (automatic) or between 0.005 and 0.05 m')
        if not 0.20 <= self.stance_height <= 0.26:
            raise ValueError('stance_height must be between 0.20 and 0.26 m')
        if not 0.11 <= self.stance_half_width <= 0.17:
            raise ValueError('stance_half_width must be between 0.11 and 0.17 m')
        if any(getattr(self, name) <= 0 for name in (
                'max_forward_speed', 'max_lateral_speed', 'max_yaw_rate',
                'linear_acceleration', 'angular_acceleration', 'command_timeout')):
            raise ValueError('Speed, acceleration and timeout values must be positive')
        if not 0 <= self.attitude_gain <= 1.0:
            raise ValueError('attitude_gain must be between 0 and 1')


class Gait:
    """Rate-limit Twist commands, generate foot paths and solve joint targets."""

    def __init__(self, config=None):
        self.config = config or GaitConfig()
        self.name = self.config.gait
        self.pending_gait = None
        self.reset()

    def reset(self):
        self.name = self.pending_gait or self.name
        self.phase = 0.0
        self.activity = 0.0
        self.velocity = [0.0, 0.0, 0.0]
        self.target = [0.0, 0.0, 0.0]
        self.last_command = None
        self.pending_gait = None
        self.positions = [
            angle for side in SIDES
            for angle in inverse_kinematics(
                0, side * (self.config.stance_half_width - 0.055),
                -self.config.stance_height, side)
        ]

    def request_gait(self, name):
        """Queue a change; decelerate and stand before changing the foot order."""
        if name not in GAIT_PROFILES:
            raise ValueError('gait must be trot, crawl or walk')
        self.pending_gait = name if name != self.name else None

    @property
    def profile(self):
        return GAIT_PROFILES[self.name]

    def command(self, vx, vy, wz, now):
        values = (vx, vy, wz)
        valid = all(math.isfinite(v) for v in values)
        limits = (self.config.max_forward_speed, self.config.max_lateral_speed,
                  self.config.max_yaw_rate)
        self.target = [clamp(v, -limit, limit) for v, limit in zip(values, limits)] \
            if valid else [0.0, 0.0, 0.0]
        self.last_command = now
        return valid

    def step(self, dt, now, roll=0.0, pitch=0.0):
        cfg = self.config
        profile = self.profile
        period = cfg.period or profile.period
        duty_factor = cfg.duty_factor or profile.duty_factor
        step_height = cfg.step_height or profile.step_height
        dt = clamp(dt, 0.0, 0.05)
        fresh = self.last_command is not None and 0 <= now - self.last_command <= cfg.command_timeout
        desired = self.target if fresh and self.pending_gait is None else [0.0, 0.0, 0.0]
        desired = [clamp(v, -limit, limit) for v, limit in zip(desired, (
            profile.max_forward_speed, profile.max_lateral_speed, profile.max_yaw_rate))]
        for i, acceleration in enumerate(
                (cfg.linear_acceleration, cfg.linear_acceleration, cfg.angular_acceleration)):
            self.velocity[i] += clamp(desired[i] - self.velocity[i],
                                      -acceleration * dt, acceleration * dt)
        moving = any(abs(v) > 0.001 for v in self.velocity)
        self.activity += clamp(float(moving) - self.activity, -dt / 0.3, dt / 0.3)
        if self.activity > 0:
            self.phase = (self.phase + dt / period) % 1.0
        else:
            self.phase = 0.0

        vx, vy, wz = self.velocity
        positions = []
        for hip_x, side, phase_offset in zip(HIP_X, SIDES, profile.phase_offsets):
            foot_y = side * cfg.stance_half_width
            phase = (self.phase + phase_offset) % 1.0
            if phase < duty_factor:
                progress = 0.5 - phase / duty_factor
                lift = 0.0
            else:
                swing = (phase - duty_factor) / (1 - duty_factor)
                progress = -0.5 * math.cos(math.pi * swing)
                lift = step_height * math.sin(math.pi * swing)**2 * self.activity
            stance_time = period * duty_factor
            x = (vx - wz * foot_y) * stance_time * progress
            y = foot_y - side * 0.055 + (vy + wz * hip_x) * stance_time * progress
            correction = clamp(cfg.attitude_gain * (pitch * hip_x - roll * foot_y),
                               -0.035, 0.035)
            z = -cfg.stance_height + lift + correction
            positions.extend(inverse_kinematics(x, y, z, side))
        # Also bound changes from attitude feedback and gait transitions.
        self.positions = [
            last + clamp(target - last, -6.0 * dt, 6.0 * dt)
            for last, target in zip(self.positions, positions)
        ]
        if (self.pending_gait is not None and self.activity == 0
                and max(abs(a-b) for a, b in zip(self.positions, positions)) < 0.01):
            self.name = self.pending_gait
            self.pending_gait = None
            self.phase = 0.0
        return list(self.positions)
