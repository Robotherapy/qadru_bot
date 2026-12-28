#!/usr/bin/env python3
"""Build and source the package, then run python3 test/sensor_smoke.py [--rviz]."""

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from simulation_smoke import Probe

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import Imu
from visualization_msgs.msg import MarkerArray

from qadru_bot.gait import LEGS


class SensorProbe(Probe):
    def __init__(self):
        super().__init__()
        self.imu = None
        self.imu_count = 0
        self.peak_rotation = 0
        self.surfaces = {leg: set() for leg in LEGS}
        self.states = {leg: set() for leg in LEGS}
        self.axes = set()
        self.terrain = None
        self.create_subscription(Imu, '/imu/data', self.read_imu, qos_profile_sensor_data)
        for leg in LEGS:
            self.create_subscription(
                Contacts, f'/foot_contacts/{leg}',
                lambda msg, name=leg: self.read_contact(name, msg), qos_profile_sensor_data)
        self.create_subscription(MarkerArray, '/sensor_markers', self.read_markers, 1)
        self.create_subscription(
            MarkerArray, '/terrain_markers', lambda msg: setattr(self, 'terrain', msg),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def read_imu(self, msg):
        assert msg.header.frame_id == 'imu_link'
        q = msg.orientation
        assert math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1, abs_tol=0.005)
        self.imu = msg
        self.imu_count += 1
        w = msg.angular_velocity
        self.peak_rotation = max(self.peak_rotation, math.hypot(w.x, w.y, w.z))

    def read_contact(self, leg, msg):
        foot = f'qadru_bot::foot_{leg}::foot_{leg}_collision'
        for pair in msg.contacts:
            names = {pair.collision1.name, pair.collision2.name}
            assert foot in names, (leg, names)
            self.surfaces[leg].update(names - {foot})

    def read_markers(self, msg):
        self.axes = {m.id for m in msg.markers if m.ns == 'imu_axes'}
        for marker in msg.markers:
            if marker.ns == 'contact_labels':
                leg = marker.header.frame_id.removeprefix('foot_')
                self.states[leg].add(marker.text.split(':', 1)[1])

    def ready(self):
        return (self.odom is not None and self.commands is not None and self.imu is not None
                and self.terrain is not None and self.axes == {0, 1, 2}
                and all(self.surfaces.values()))

    def rviz_connected(self):
        return all(any(endpoint.node_name == 'rviz' for endpoint in
                       self.get_subscriptions_info_by_topic(topic))
                   for topic in ['/sensor_markers', '/terrain_markers', '/robot_description'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rviz', action='store_true', help='also check the RViz displays (needs a display)')
    args = parser.parse_args()
    os.environ['ROS_DOMAIN_ID'] = '89'
    os.environ['GZ_PARTITION'] = f'qadru_sensors_{os.getpid()}'
    rclpy.init(args=[])
    node = SensorProbe()
    path = Path('build/sensor-smoke.log')
    path.parent.mkdir(exist_ok=True)
    with path.open('w') as log:
        process = subprocess.Popen(
            ['ros2', 'launch', 'qadru_bot', 'gazebo.launch.py', 'gui:=false',
             f'rviz:={str(args.rviz).lower()}', 'x:=2.25'],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            while not (node.ready() and (not args.rviz or node.rviz_connected())):
                assert process.poll() is None and time.monotonic() < deadline, (
                    f'Startup timed out, see {path}', node.states, node.surfaces, node.axes)
                rclpy.spin_once(node, timeout_sec=0.05)
            node.run_phase('standing at ramp entry', 2)
            accel = node.imu.linear_acceleration
            assert 9.4 < math.hypot(accel.x, accel.y, accel.z) < 10.2
            assert len(node.terrain.markers) >= 5
            assert all(m.header.frame_id == 'odom' for m in node.terrain.markers)
            count_before = node.imu_count
            node.peak_rotation = 0
            node.states = {leg: set() for leg in LEGS}
            motion = node.run_phase('walk onto ramp', 12, (0.08, 0.0, 0.0))
            assert motion['forward'] > 0.3
            assert node.imu_count > count_before + 50 and node.peak_rotation > 0.05
            for leg in LEGS:
                assert {'contact', 'air'} <= node.states[leg], (leg, node.states)
                assert any('ramp_up::' in s for s in node.surfaces[leg]), node.surfaces
            print('PASS: IMU, four independent foot sensors, stance/swing markers, ramp contacts')
            if args.rviz:
                print('PASS: RViz subscribed to the robot model and both marker displays')
        finally:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
