#!/usr/bin/env python3
"""Run against real Gazebo physics: python3 test/simulation_smoke.py.

Requires a built, sourced ROS workspace. This starts and stops its own simulator.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

# Isolate the simulator and ROS graph from other running projects.
os.environ['ROS_DOMAIN_ID'] = '87'
os.environ['GZ_PARTITION'] = f'qadru_smoke_{os.getpid()}'

from actuator_msgs.msg import Actuators
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


class Probe(Node):
    def __init__(self):
        super().__init__('simulation_probe')
        self.odom = None
        self.joints = None
        self.commands = None
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 1)
        self.gait_client = self.create_client(SetParameters, '/cmd_vel_gait/set_parameters')
        self.create_subscription(
            Odometry, '/odom', lambda msg: setattr(self, 'odom', msg),
            qos_profile_sensor_data)
        self.create_subscription(
            JointState, '/joint_states', lambda msg: setattr(self, 'joints', msg),
            qos_profile_sensor_data)
        self.create_subscription(
            Actuators, '/joint_commands', lambda msg: setattr(self, 'commands', msg), 1)

    def change_gait(self, name):
        assert self.gait_client.wait_for_service(timeout_sec=10), 'Gait service unavailable'
        request = SetParameters.Request(parameters=[
            Parameter(name='gait', value=ParameterValue(
                type=ParameterType.PARAMETER_STRING, string_value=name))])
        future = self.gait_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10)
        assert future.done(), 'Gait selection timed out'
        response = future.result()
        assert response.results and response.results[0].successful, response

    def state(self):
        p = self.odom.pose.pose.position
        q = self.odom.pose.pose.orientation
        return {
            'time': self.odom.header.stamp.sec + self.odom.header.stamp.nanosec * 1e-9,
            'x': p.x, 'y': p.y, 'z': p.z,
            'roll': math.atan2(2*(q.w*q.x + q.y*q.z), 1-2*(q.x*q.x + q.y*q.y)),
            'pitch': math.asin(max(-1, min(1, 2*(q.w*q.y - q.z*q.x)))),
            'yaw': math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z)),
        }

    def run_phase(self, name, duration, command=None):
        start = self.state()
        deadline = time.monotonic() + duration * 8 + 10
        next_publish = 0
        samples = []
        while self.state()['time'] - start['time'] < duration:
            now = time.monotonic()
            if now > deadline:
                raise AssertionError(f'{name}: simulation clock stalled')
            if command is not None and now > next_publish:
                message = Twist()
                message.linear.x, message.linear.y, message.angular.z = command
                self.publisher.publish(message)
                next_publish = now + 0.05
            rclpy.spin_once(self, timeout_sec=0.01)
            samples.append(self.state())
        end = self.state()
        dx, dy = end['x'] - start['x'], end['y'] - start['y']
        result = {
            'phase': name,
            'forward': dx*math.cos(start['yaw']) + dy*math.sin(start['yaw']),
            'lateral': -dx*math.sin(start['yaw']) + dy*math.cos(start['yaw']),
            'turn': math.atan2(math.sin(end['yaw']-start['yaw']),
                               math.cos(end['yaw']-start['yaw'])),
            'min_height': min(s['z'] for s in samples),
            'max_tilt': max(max(abs(s['roll']), abs(s['pitch'])) for s in samples),
            'end': end,
        }
        print(json.dumps(result), flush=True)
        assert result['min_height'] > 0.18, f'{name}: body fell'
        assert result['max_tilt'] < 0.6, f'{name}: lost balance'
        return result


def exercise(node, name):
    node.change_gait(name)
    node.run_phase(f'{name}:stand', 3, (0.0, 0.0, 0.0))
    result = node.run_phase(f'{name}:forward', 6, (0.07, 0.0, 0.0))
    assert result['forward'] > 0.15, 'Forward command did not move forward'
    node.run_phase(f'{name}:stop', 2, (0.0, 0.0, 0.0))
    result = node.run_phase(f'{name}:reverse', 4, (-0.06, 0.0, 0.0))
    assert result['forward'] < -0.08, 'Reverse command did not move backward'
    node.run_phase(f'{name}:stop', 2, (0.0, 0.0, 0.0))
    result = node.run_phase(f'{name}:turn', 5, (0.0, 0.0, 0.3))
    assert result['turn'] > 0.25, 'Turn command did not rotate counterclockwise'
    node.run_phase(f'{name}:stop', 2, (0.0, 0.0, 0.0))
    result = node.run_phase(f'{name}:strafe', 4, (0.0, 0.05, 0.0))
    assert result['lateral'] > 0.06, 'Lateral command did not move left'
    node.run_phase(f'{name}:command_loss', 2)
    before = list(node.commands.position)
    result = node.run_phase(f'{name}:watchdog_stopped', 2)
    assert math.hypot(result['forward'], result['lateral']) < 0.03
    assert max(abs(a-b) for a, b in zip(before, node.commands.position)) < 0.04
    print(f'PASS {name}: stand, forward, reverse, turn, strafe, watchdog', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gait', choices=['all', 'trot', 'crawl', 'walk'], default='all')
    args = parser.parse_args()
    names = ('trot', 'crawl', 'walk') if args.gait == 'all' else (args.gait,)
    log_path = Path(f'build/simulation-{args.gait}.log')
    log_path.parent.mkdir(exist_ok=True)
    process = None
    node = None
    rclpy.init()
    try:
        with log_path.open('w') as log:
            process = subprocess.Popen(
                ['ros2', 'launch', 'qadru_bot', 'gazebo.launch.py', 'gui:=false',
                 f'gait:={names[0]}'],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            node = Probe()
            deadline = time.monotonic() + 45
            while node.odom is None or node.joints is None or node.commands is None:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise AssertionError(f'Simulation did not start; see {log_path}')
                rclpy.spin_once(node, timeout_sec=0.1)
            assert len(node.joints.name) == 12
            assert len(node.commands.position) == 12
            for name in names:
                exercise(node, name)
    finally:
        if node:
            node.destroy_node()
        rclpy.shutdown()
        if process and process.poll() is None:
            # Let ros2 launch signal its children once and coordinate shutdown.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == '__main__':
    main()
