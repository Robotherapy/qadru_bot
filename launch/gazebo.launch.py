"""Launch Gazebo Harmonic, spawn the robot and start /cmd_vel locomotion."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable, DeclareLaunchArgument, EmitEvent,
    ExecuteProcess, RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    share = get_package_share_directory('qadru_bot')
    description = xacro.process_file(
        os.path.join(share, 'description', 'robot.urdf.xacro'),
        mappings={'simulation': 'true'},
    ).toxml()
    world = LaunchConfiguration('world')
    gui = LaunchConfiguration('gui')
    # Own both processes directly so shutdown cannot leave a detached simulator.
    server = ExecuteProcess(
        cmd=[FindExecutable(name='gz'), 'sim', '-r', '-s', world], output='screen')
    client = ExecuteProcess(
        cmd=[FindExecutable(name='gz'), 'sim', '-g'], output='screen',
        condition=IfCondition(gui))

    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-name', 'qadru_bot', '-topic', '/robot_description',
                   '-x', LaunchConfiguration('x'), '-y', LaunchConfiguration('y'),
                   '-z', '0.35', '-allow_renaming', 'false'],
    )
    gait = Node(
        package='qadru_bot', executable='cmd_vel_gait', output='screen',
        parameters=[LaunchConfiguration('gait_config'),
                    {'use_sim_time': True, 'gait': LaunchConfiguration('gait')}],
    )

    def after_spawn(event, context):
        if event.returncode != 0:
            return [EmitEvent(event=Shutdown(reason='Robot spawn failed'))]
        return [gait]

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Show the Gazebo window'),
        DeclareLaunchArgument('rviz', default_value='false',
                             description='Show robot, terrain, IMU axes and foot contacts in RViz'),
        DeclareLaunchArgument('gait', default_value='trot', choices=['trot', 'crawl', 'walk'],
                             description='Initial walking pattern'),
        DeclareLaunchArgument('world', default_value=os.path.join(share, 'worlds', 'quadruped.world')),
        DeclareLaunchArgument('gait_config', default_value=os.path.join(share, 'config', 'gait.yaml')),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(share)),
        RegisterEventHandler(OnProcessExit(
            target_action=server,
            on_exit=[EmitEvent(event=Shutdown(reason='Gazebo server exited'))])),
        RegisterEventHandler(OnProcessExit(
            target_action=client,
            on_exit=[EmitEvent(event=Shutdown(reason='Gazebo window closed'))])),
        server,
        client,
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
            output='screen'),
        Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            parameters=[{'config_file': os.path.join(share, 'config', 'gazebo_bridge.yaml'),
                         'use_sim_time': True}],
            output='screen'),
        Node(
            package='qadru_bot', executable='sensor_visualizer',
            parameters=[{'use_sim_time': True, 'world': world}], output='screen'),
        Node(
            package='rviz2', executable='rviz2',
            arguments=['-d', os.path.join(share, 'config', 'sensors.rviz')],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(LaunchConfiguration('rviz')), output='screen'),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=after_spawn)),
        spawn,
    ])
