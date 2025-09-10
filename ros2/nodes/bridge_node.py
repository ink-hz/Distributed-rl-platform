#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image, PointCloud2
from geometry_msgs.msg import Twist, Pose, PoseStamped
from std_msgs.msg import Float32MultiArray, Bool, Header
import numpy as np
import zmq
import msgpack
import threading
import queue
import time
from typing import Any, Dict, List, Optional
import cv2
from cv_bridge import CvBridge
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ROS2BridgeNode(Node):
    def __init__(self):
        super().__init__('rl_bridge_node')
        
        self.declare_parameter('zmq_state_port', 5555)
        self.declare_parameter('zmq_action_port', 5556)
        self.declare_parameter('simulation_namespace', '/simulation')
        self.declare_parameter('control_frequency', 50.0)
        
        self.zmq_state_port = self.get_parameter('zmq_state_port').value
        self.zmq_action_port = self.get_parameter('zmq_action_port').value
        self.sim_namespace = self.get_parameter('simulation_namespace').value
        self.control_freq = self.get_parameter('control_frequency').value
        
        self.bridge = CvBridge()
        self.last_observation = None
        self.last_reward = 0.0
        self.episode_done = False
        self.episode_info = {}
        
        self._setup_ros_communication()
        self._setup_zmq_communication()
        
        self.state_queue = queue.Queue(maxsize=100)
        self.action_queue = queue.Queue(maxsize=100)
        
        self.zmq_thread = threading.Thread(target=self._zmq_loop)
        self.zmq_thread.daemon = True
        self.zmq_thread.start()
        
        self.control_timer = self.create_timer(1.0 / self.control_freq, self._control_callback)
        
        self.get_logger().info(f"ROS2 Bridge Node initialized on namespace {self.sim_namespace}")
    
    def _setup_ros_communication(self):
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.VOLATILE
        )
        
        self.image_sub = self.create_subscription(
            Image,
            f'{self.sim_namespace}/camera/image_raw',
            self._image_callback,
            qos_profile
        )
        
        self.pointcloud_sub = self.create_subscription(
            PointCloud2,
            f'{self.sim_namespace}/lidar/points',
            self._pointcloud_callback,
            qos_profile
        )
        
        self.reward_sub = self.create_subscription(
            Float32MultiArray,
            f'{self.sim_namespace}/reward',
            self._reward_callback,
            qos_profile
        )
        
        self.done_sub = self.create_subscription(
            Bool,
            f'{self.sim_namespace}/episode_done',
            self._done_callback,
            qos_profile
        )
        
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            f'{self.sim_namespace}/cmd_vel',
            qos_profile
        )
        
        self.reset_pub = self.create_publisher(
            Bool,
            f'{self.sim_namespace}/reset',
            qos_profile
        )
        
        self.pose_pub = self.create_publisher(
            PoseStamped,
            f'{self.sim_namespace}/target_pose',
            qos_profile
        )
    
    def _setup_zmq_communication(self):
        self.zmq_context = zmq.Context()
        
        self.state_socket = self.zmq_context.socket(zmq.PUB)
        self.state_socket.bind(f"tcp://*:{self.zmq_state_port}")
        
        self.action_socket = self.zmq_context.socket(zmq.SUB)
        self.action_socket.bind(f"tcp://*:{self.zmq_action_port}")
        self.action_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        
        self.get_logger().info(f"ZMQ sockets bound - State: {self.zmq_state_port}, Action: {self.zmq_action_port}")
    
    def _image_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            resized = cv2.resize(cv_image, (84, 84))
            
            self.last_observation = resized
            
            self._publish_state()
            
        except Exception as e:
            self.get_logger().error(f"Image processing error: {e}")
    
    def _pointcloud_callback(self, msg: PointCloud2):
        pass
    
    def _reward_callback(self, msg: Float32MultiArray):
        if len(msg.data) > 0:
            self.last_reward = msg.data[0]
            
            if len(msg.data) > 1:
                self.episode_info['auxiliary_rewards'] = msg.data[1:].tolist()
    
    def _done_callback(self, msg: Bool):
        self.episode_done = msg.data
        if self.episode_done:
            self.episode_info['episode_end_time'] = time.time()
    
    def _publish_state(self):
        if self.last_observation is None:
            return
        
        state_data = {
            'observation': self.last_observation.tolist(),
            'reward': self.last_reward,
            'done': self.episode_done,
            'truncated': False,
            'info': self.episode_info.copy(),
            'timestamp': time.time()
        }
        
        try:
            if not self.state_queue.full():
                self.state_queue.put(state_data)
        except queue.Full:
            self.get_logger().warning("State queue full, dropping state")
    
    def _zmq_loop(self):
        poller = zmq.Poller()
        poller.register(self.action_socket, zmq.POLLIN)
        
        while rclpy.ok():
            try:
                if not self.state_queue.empty():
                    state = self.state_queue.get_nowait()
                    message = msgpack.packb(state)
                    self.state_socket.send(message)
                
                socks = dict(poller.poll(10))
                if self.action_socket in socks:
                    message = self.action_socket.recv()
                    action_data = msgpack.unpackb(message, raw=False)
                    
                    if not self.action_queue.full():
                        self.action_queue.put(action_data)
                    
            except Exception as e:
                logger.error(f"ZMQ loop error: {e}")
    
    def _control_callback(self):
        if not self.action_queue.empty():
            try:
                action_data = self.action_queue.get_nowait()
                
                if 'command' in action_data:
                    if action_data['command'] == 'reset':
                        self._handle_reset(action_data.get('seed'))
                    return
                
                if 'action' in action_data:
                    self._publish_action(action_data['action'])
                    
            except queue.Empty:
                pass
    
    def _publish_action(self, action: Any):
        if isinstance(action, (list, np.ndarray)):
            if len(action) >= 2:
                twist = Twist()
                twist.linear.x = float(action[0])
                twist.angular.z = float(action[1])
                self.cmd_vel_pub.publish(twist)
            
            if len(action) >= 6:
                pose_stamped = PoseStamped()
                pose_stamped.header.stamp = self.get_clock().now().to_msg()
                pose_stamped.header.frame_id = "world"
                pose_stamped.pose.position.x = float(action[2])
                pose_stamped.pose.position.y = float(action[3])
                pose_stamped.pose.position.z = float(action[4])
                pose_stamped.pose.orientation.z = float(action[5])
                pose_stamped.pose.orientation.w = 1.0
                self.pose_pub.publish(pose_stamped)
        
        elif isinstance(action, int):
            action_mapping = {
                0: (1.0, 0.0),
                1: (-1.0, 0.0),
                2: (0.0, 1.0),
                3: (0.0, -1.0),
                4: (0.5, 0.5),
                5: (0.5, -0.5),
            }
            
            if action in action_mapping:
                linear, angular = action_mapping[action]
                twist = Twist()
                twist.linear.x = linear
                twist.angular.z = angular
                self.cmd_vel_pub.publish(twist)
    
    def _handle_reset(self, seed: Optional[int] = None):
        self.last_observation = None
        self.last_reward = 0.0
        self.episode_done = False
        self.episode_info = {'reset_seed': seed, 'reset_time': time.time()}
        
        reset_msg = Bool()
        reset_msg.data = True
        self.reset_pub.publish(reset_msg)
        
        self.get_logger().info(f"Environment reset with seed: {seed}")
    
    def destroy_node(self):
        self.state_socket.close()
        self.action_socket.close()
        self.zmq_context.term()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    
    bridge_node = ROS2BridgeNode()
    
    try:
        rclpy.spin(bridge_node)
    except KeyboardInterrupt:
        pass
    finally:
        bridge_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()