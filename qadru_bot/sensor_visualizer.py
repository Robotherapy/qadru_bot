"""Display measured IMU orientation, contact status and the SDF world in RViz."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import Imu
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from qadru_bot.gait import LEGS


def quaternion(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r/2), math.sin(r/2), math.cos(p/2),
                              math.sin(p/2), math.cos(y/2), math.sin(y/2))
    return (sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
            cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy)


def multiply(a, b):
    x, y, z, w = a
    u, v, t, s = b
    return (w*u+x*s+y*t-z*v, w*v-x*t+y*s+z*u,
            w*t+x*v-y*u+z*s, w*s-x*u-y*v-z*t)


def compose(first, second):
    """Compose two SDF xyz/rpy poses, returning xyz and quaternion."""
    xyz, q = first
    local, rotation = second[:3], quaternion(*second[3:])
    rotated = multiply(multiply(q, (*local, 0.0)), (-q[0], -q[1], -q[2], q[3]))
    return tuple(a+b for a, b in zip(xyz, rotated[:3])), multiply(q, rotation)


def sdf_pose(element):
    return tuple(float(v) for v in element.findtext('pose', '0 0 0 0 0 0').split())


def terrain_markers(path):
    """Read local static primitives so Gazebo and RViz use one terrain definition."""
    result = MarkerArray()
    for model in ET.parse(path).findall('./world/model'):
        if model.findtext('static', 'false').lower() not in ('true', '1'):
            continue
        model_pose = compose(((0, 0, 0), (0, 0, 0, 1)), sdf_pose(model))
        for link in model.findall('link'):
            link_pose = compose(model_pose, sdf_pose(link))
            for visual in link.findall('visual'):
                geometry = visual.find('geometry')
                marker = Marker()
                marker.header.frame_id = 'odom'
                marker.ns = 'terrain'
                marker.id = len(result.markers)
                marker.action = Marker.ADD
                xyz, q = compose(link_pose, sdf_pose(visual))
                if geometry.find('box') is not None:
                    marker.type = Marker.CUBE
                    size = [float(v) for v in geometry.findtext('box/size').split()]
                elif geometry.find('cylinder') is not None:
                    marker.type = Marker.CYLINDER
                    radius = float(geometry.findtext('cylinder/radius'))
                    size = [2*radius, 2*radius, float(geometry.findtext('cylinder/length'))]
                elif geometry.find('plane') is not None:
                    marker.type = Marker.CUBE
                    size = [float(v) for v in geometry.findtext('plane/size').split()] + [0.01]
                    xyz = (xyz[0], xyz[1], xyz[2]-0.005)
                else:
                    continue
                marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = xyz
                (marker.pose.orientation.x, marker.pose.orientation.y,
                 marker.pose.orientation.z, marker.pose.orientation.w) = q
                marker.scale.x, marker.scale.y, marker.scale.z = size
                color = [float(v) for v in visual.findtext(
                    'material/diffuse', '0.6 0.6 0.6 1').split()]
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
                result.markers.append(marker)
    return result


class SensorVisualizer(Node):
    def __init__(self):
        super().__init__('sensor_visualizer')
        world = self.declare_parameter('world', '').value
        self.timeout = self.declare_parameter('contact_hold_seconds', 0.04).value
        self.contacts = {}
        self.imu = None
        self.imu_received = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(MarkerArray, 'sensor_markers', 1)
        terrain_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.terrain_publisher = self.create_publisher(MarkerArray, 'terrain_markers', terrain_qos)
        # The bundled terrain uses static primitives in the odom/world frame.
        # External Gazebo worlds may use Fuel URIs, nested frames or meshes.
        worlds = Path(get_package_share_directory('qadru_bot')) / 'worlds'
        if world and Path(world).resolve() in {
                (worlds / name).resolve() for name in ('quadruped.world', 'empty.world')}:
            self.terrain_publisher.publish(terrain_markers(world))
        self.create_subscription(Imu, 'imu/data', self.on_imu, qos_profile_sensor_data)
        for leg in LEGS:
            self.create_subscription(
                Contacts, f'foot_contacts/{leg}',
                lambda message, name=leg: self.on_contact(name, message), qos_profile_sensor_data)
        self.create_timer(0.05, self.publish_markers)

    def on_contact(self, leg, message):
        self.contacts[leg] = (bool(message.contacts), Time.from_msg(message.header.stamp).nanoseconds)

    def on_imu(self, message):
        self.imu = message
        self.imu_received = Time.from_msg(message.header.stamp).nanoseconds

    def marker(self, frame, namespace, number, kind):
        marker = Marker()
        marker.header.frame_id = frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns, marker.id, marker.type = namespace, number, kind
        marker.pose.orientation.w = 1.0
        marker.frame_locked = True
        marker.lifetime = Duration(seconds=0.3).to_msg()
        marker.color.a = 1.0
        return marker

    def publish_markers(self):
        now = self.get_clock().now().nanoseconds
        result = MarkerArray()
        for index, leg in enumerate(LEGS):
            # Harmonic reports only positive contacts. Infer lift-off after a
            # short gap in simulation time once the sensor has reported.
            touching, received = self.contacts.get(leg, (False, None))
            known = received is not None and received <= now + 100_000_000
            touching = known and touching and (now-received)*1e-9 < self.timeout
            color = (0.1, 0.9, 0.25) if touching else (1.0, 0.45, 0.05)
            if not known:
                color = (0.5, 0.5, 0.5)
            sphere = self.marker(f'foot_{leg}', 'contacts', index, Marker.SPHERE)
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.05
            sphere.color.r, sphere.color.g, sphere.color.b = color
            result.markers.append(sphere)
            label = self.marker(f'foot_{leg}', 'contact_labels', index, Marker.TEXT_VIEW_FACING)
            label.pose.position.y = 0.12 if leg.endswith('l') else -0.12
            label.pose.position.z = 0.08
            label.scale.z = 0.035
            label.color.r, label.color.g, label.color.b = color
            state = ('contact' if touching else 'air') if known else 'waiting'
            label.text = f'{leg.upper()}:{state}'
            result.markers.append(label)

        label = self.marker('base_link', 'imu_label', 0, Marker.TEXT_VIEW_FACING)
        label.pose.position.z = 0.47
        label.scale.z = 0.04
        label.color.r = label.color.g = label.color.b = 0.9
        label.text = 'IMU:waiting'
        if self.imu is not None and -0.1 < (now-self.imu_received)*1e-9 < 0.3:
            q = self.imu.orientation
            norm = math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
            if norm > 0.5 and self.imu.orientation_covariance[0] != -1:
                roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
                pitch = math.asin(max(-1, min(1, 2*(q.w*q.y-q.z*q.x))))
                label.text = f'Roll:{math.degrees(roll):+.1f}deg\nPitch:{math.degrees(pitch):+.1f}deg'
                try:
                    transform = self.tf_buffer.lookup_transform('odom', self.imu.header.frame_id, Time())
                    for index in range(3):
                        axis = self.marker('odom', 'imu_axes', index, Marker.ARROW)
                        axis.frame_locked = False
                        axis.pose.position.x = transform.transform.translation.x
                        axis.pose.position.y = transform.transform.translation.y
                        axis.pose.position.z = transform.transform.translation.z + 0.12
                        axis.pose.orientation = q
                        point = Point()
                        setattr(point, ('x', 'y', 'z')[index], 0.18)
                        axis.points = [Point(), point]
                        axis.scale.x, axis.scale.y, axis.scale.z = 0.008, 0.016, 0.025
                        setattr(axis.color, ('r', 'g', 'b')[index], 1.0)
                        result.markers.append(axis)
                except TransformException:
                    label.text += '\nTF:waiting'
            else:
                label.text = 'IMU:unavailable'
        result.markers.append(label)
        self.publisher.publish(result)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SensorVisualizer()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
