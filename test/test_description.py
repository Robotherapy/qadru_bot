"""Validate the expanded robot and its Gazebo control connections."""

from pathlib import Path
import xml.etree.ElementTree as ET

import xacro
import yaml

from qadru_bot.gait import JOINT_NAMES


ROOT = Path(__file__).resolve().parents[1]


def test_simulation_has_mass_collision_and_all_actuators():
    xml = xacro.process_file(
        str(ROOT / 'description' / 'robot.urdf.xacro'),
        mappings={'simulation': 'true'}).toxml()
    robot = ET.fromstring(xml)
    for link in robot.findall('link'):
        if link.get('name') == 'base_link':
            continue
        assert link.find('collision/geometry') is not None
        assert float(link.find('inertial/mass').get('value')) > 0
        inertia = link.find('inertial/inertia')
        assert all(float(inertia.get(axis)) > 0 for axis in ('ixx', 'iyy', 'izz'))
    joints = {joint.get('name') for joint in robot.findall('joint')
              if joint.get('type') == 'revolute'}
    assert joints == set(JOINT_NAMES)
    controllers = [p for p in robot.findall('gazebo/plugin')
                   if p.get('name').endswith('::JointPositionController')]
    assert len(controllers) == 12
    assert [p.findtext('joint_name') for p in controllers] == list(JOINT_NAMES)
    assert [int(p.findtext('actuator_number')) for p in controllers] == list(range(12))
    publisher = robot.find("gazebo/plugin[@name='gz::sim::systems::JointStatePublisher']")
    assert [joint.text for joint in publisher.findall('joint_name')] == list(JOINT_NAMES)
    for mesh in robot.findall('.//mesh'):
        assert (ROOT / mesh.get('filename').removeprefix('package://qadru_bot/')).is_file()
    with (ROOT / 'config' / 'gazebo_bridge.yaml').open() as source:
        bridges = yaml.safe_load(source)
    command_bridge = next(b for b in bridges if b['ros_topic_name'] == '/joint_commands')
    assert command_bridge['direction'] == 'ROS_TO_GZ'
    assert all(p.findtext('topic') == command_bridge['gz_topic_name'] for p in controllers)


def test_description_only_does_not_load_simulator_plugins():
    robot = ET.fromstring(xacro.process_file(
        str(ROOT / 'description' / 'robot.urdf.xacro')).toxml())
    assert not robot.findall('gazebo/plugin')
