"""Exercise runtime gait selection through ROS parameters."""

import pytest
import rclpy
from rclpy.parameter import Parameter

from qadru_bot.cmd_vel_gait import CmdVelGait


@pytest.fixture
def ros_context():
    rclpy.init(args=[], domain_id=88)
    yield
    rclpy.shutdown()


def test_runtime_gait_selection_and_rejection(ros_context):
    node = CmdVelGait()
    try:
        result = node.set_parameters([Parameter('gait', value='crawl')])[0]
        assert result.successful
        assert node.gait.pending_gait == 'crawl'
        rejected = node.set_parameters([Parameter('gait', value='invalid')])[0]
        assert not rejected.successful
        assert node.get_parameter('gait').value == 'crawl'
        assert node.gait.pending_gait == 'crawl'
        node.gait.step(0.01, 0)
        assert node.gait.name == 'crawl'
    finally:
        node.destroy_node()
