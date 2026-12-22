"""ROS adapter for the Gazebo leg controller."""

from dataclasses import fields
import math
import time

from actuator_msgs.msg import Actuators
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from qadru_bot.gait import GAIT_PROFILES, Gait, GaitConfig


class CmdVelGait(Node):
    def __init__(self):
        super().__init__('cmd_vel_gait')
        defaults = GaitConfig()
        config = {
            field.name: self.declare_parameter(
                field.name, getattr(defaults, field.name),
                ParameterDescriptor(read_only=field.name != 'gait')).value
            for field in fields(defaults)
        }
        self.gait = Gait(GaitConfig(**config))
        self.add_on_set_parameters_callback(self.validate_parameters)
        self.add_post_set_parameters_callback(self.apply_parameters)
        self.publisher = self.create_publisher(Actuators, 'joint_commands', 1)
        self.create_subscription(Twist, 'cmd_vel', self.on_command, 1)
        self.create_subscription(Odometry, 'odom', self.on_odometry, qos_profile_sensor_data)
        self.roll = self.pitch = 0.0
        self.last_odometry = None
        self.last_tick = None
        self.create_timer(0.01, self.update)
        self.get_logger().info(
            f'Leg controller ready ({self.gait.name}): send geometry_msgs/Twist to /cmd_vel')

    def validate_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == 'gait' and (
                    not isinstance(parameter.value, str) or parameter.value not in GAIT_PROFILES):
                return SetParametersResult(
                    successful=False, reason='gait must be trot, crawl or walk')
        return SetParametersResult(successful=True)

    def apply_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == 'gait':
                self.gait.request_gait(parameter.value)
                self.get_logger().info(f'Requested {parameter.value}; switching through standing')

    def on_command(self, message):
        if not self.gait.command(
                message.linear.x, message.linear.y, message.angular.z, time.monotonic()):
            self.get_logger().warning('Rejected a non-finite /cmd_vel; stopping')

    def on_odometry(self, message):
        q = message.pose.pose.orientation
        self.roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x*q.x + q.y*q.y))
        self.pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
        self.last_odometry = time.monotonic()

    def update(self):
        stamp = self.get_clock().now()
        current = stamp.nanoseconds * 1e-9
        dt = 0.01 if self.last_tick is None else current - self.last_tick
        self.last_tick = current
        if dt < 0:
            self.gait.reset()
            return
        now = time.monotonic()
        attitude_fresh = self.last_odometry is not None and now - self.last_odometry < 0.5
        message = Actuators()
        message.header.stamp = stamp.to_msg()
        message.position = self.gait.step(
            dt, now, self.roll if attitude_fresh else 0.0,
            self.pitch if attitude_fresh else 0.0)
        self.publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CmdVelGait()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
