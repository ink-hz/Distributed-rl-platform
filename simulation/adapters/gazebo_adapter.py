import rclpy
from rclpy.node import Node
from gazebo_msgs.srv import SpawnEntity, DeleteEntity, SetEntityState
from gazebo_msgs.msg import EntityState, ModelStates
from geometry_msgs.msg import Pose, Twist, Point, Quaternion
from sensor_msgs.msg import Image, LaserScan, PointCloud2
from std_msgs.msg import Float32MultiArray, Bool
import numpy as np
import random
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GazeboSimulationAdapter(Node):
    def __init__(self):
        super().__init__('gazebo_simulation_adapter')
        
        self.declare_parameter('world_name', 'default_world')
        self.declare_parameter('robot_model', 'turtlebot3')
        self.declare_parameter('num_robots', 1)
        self.declare_parameter('spawn_radius', 5.0)
        self.declare_parameter('goal_tolerance', 0.5)
        self.declare_parameter('collision_penalty', -10.0)
        self.declare_parameter('goal_reward', 100.0)
        self.declare_parameter('step_penalty', -0.1)
        
        self.world_name = self.get_parameter('world_name').value
        self.robot_model = self.get_parameter('robot_model').value
        self.num_robots = self.get_parameter('num_robots').value
        self.spawn_radius = self.get_parameter('spawn_radius').value
        self.goal_tolerance = self.get_parameter('goal_tolerance').value
        self.collision_penalty = self.get_parameter('collision_penalty').value
        self.goal_reward = self.get_parameter('goal_reward').value
        self.step_penalty = self.get_parameter('step_penalty').value
        
        self.robots = {}
        self.goals = {}
        self.robot_states = {}
        self.collision_detected = {}
        self.episode_steps = 0
        self.max_episode_steps = 1000
        
        self._setup_services()
        self._setup_subscribers()
        self._setup_publishers()
        
        self.get_logger().info(f"Gazebo adapter initialized for {self.num_robots} robots")
    
    def _setup_services(self):
        self.spawn_entity_client = self.create_client(SpawnEntity, '/spawn_entity')
        self.delete_entity_client = self.create_client(DeleteEntity, '/delete_entity')
        self.set_entity_state_client = self.create_client(SetEntityState, '/set_entity_state')
        
        self._wait_for_services()
    
    def _wait_for_services(self):
        services = [
            (self.spawn_entity_client, '/spawn_entity'),
            (self.delete_entity_client, '/delete_entity'),
            (self.set_entity_state_client, '/set_entity_state')
        ]
        
        for client, name in services:
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f'Waiting for service {name}...')
    
    def _setup_subscribers(self):
        self.model_states_sub = self.create_subscription(
            ModelStates,
            '/gazebo/model_states',
            self._model_states_callback,
            10
        )
        
        self.cmd_vel_sub = self.create_subscription(
            Twist,
            '/simulation/cmd_vel',
            self._cmd_vel_callback,
            10
        )
        
        self.reset_sub = self.create_subscription(
            Bool,
            '/simulation/reset',
            self._reset_callback,
            10
        )
        
        for i in range(self.num_robots):
            robot_name = f"robot_{i}"
            
            self.create_subscription(
                LaserScan,
                f'/{robot_name}/scan',
                lambda msg, idx=i: self._laser_callback(msg, idx),
                10
            )
            
            self.create_subscription(
                Image,
                f'/{robot_name}/camera/image_raw',
                lambda msg, idx=i: self._camera_callback(msg, idx),
                10
            )
    
    def _setup_publishers(self):
        self.reward_pub = self.create_publisher(
            Float32MultiArray,
            '/simulation/reward',
            10
        )
        
        self.done_pub = self.create_publisher(
            Bool,
            '/simulation/episode_done',
            10
        )
        
        self.robot_cmd_pubs = {}
        for i in range(self.num_robots):
            robot_name = f"robot_{i}"
            self.robot_cmd_pubs[robot_name] = self.create_publisher(
                Twist,
                f'/{robot_name}/cmd_vel',
                10
            )
    
    def spawn_robot(self, robot_id: int, position: Tuple[float, float, float]):
        robot_name = f"robot_{robot_id}"
        
        robot_urdf = self._get_robot_urdf(self.robot_model)
        
        request = SpawnEntity.Request()
        request.name = robot_name
        request.xml = robot_urdf
        request.robot_namespace = robot_name
        request.initial_pose = Pose()
        request.initial_pose.position.x = position[0]
        request.initial_pose.position.y = position[1]
        request.initial_pose.position.z = position[2]
        request.initial_pose.orientation.w = 1.0
        
        future = self.spawn_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        
        if future.result().success:
            self.robots[robot_name] = {
                'id': robot_id,
                'position': position,
                'velocity': (0.0, 0.0),
                'laser_data': None,
                'camera_data': None
            }
            self.get_logger().info(f"Spawned {robot_name} at position {position}")
        else:
            self.get_logger().error(f"Failed to spawn {robot_name}: {future.result().status_message}")
    
    def delete_robot(self, robot_id: int):
        robot_name = f"robot_{robot_id}"
        
        request = DeleteEntity.Request()
        request.name = robot_name
        
        future = self.delete_entity_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        
        if future.result().success:
            del self.robots[robot_name]
            self.get_logger().info(f"Deleted {robot_name}")
    
    def reset_simulation(self, seed: Optional[int] = None):
        if seed:
            random.seed(seed)
            np.random.seed(seed)
        
        for robot_name in list(self.robots.keys()):
            robot_id = self.robots[robot_name]['id']
            self.delete_robot(robot_id)
        
        time.sleep(0.5)
        
        for i in range(self.num_robots):
            angle = 2 * np.pi * i / self.num_robots
            x = self.spawn_radius * np.cos(angle) + np.random.uniform(-1, 1)
            y = self.spawn_radius * np.sin(angle) + np.random.uniform(-1, 1)
            position = (x, y, 0.0)
            
            self.spawn_robot(i, position)
            
            goal_angle = angle + np.pi + np.random.uniform(-np.pi/4, np.pi/4)
            goal_x = self.spawn_radius * np.cos(goal_angle)
            goal_y = self.spawn_radius * np.sin(goal_angle)
            self.goals[f"robot_{i}"] = (goal_x, goal_y)
        
        self.episode_steps = 0
        self.collision_detected = {name: False for name in self.robots.keys()}
        
        self.get_logger().info("Simulation reset complete")
    
    def _model_states_callback(self, msg: ModelStates):
        for i, name in enumerate(msg.name):
            if name in self.robots:
                pose = msg.pose[i]
                twist = msg.twist[i]
                
                self.robots[name]['position'] = (
                    pose.position.x,
                    pose.position.y,
                    pose.position.z
                )
                
                self.robots[name]['velocity'] = (
                    twist.linear.x,
                    twist.angular.z
                )
                
                self._check_collision(name)
                self._calculate_reward(name)
    
    def _laser_callback(self, msg: LaserScan, robot_id: int):
        robot_name = f"robot_{robot_id}"
        if robot_name in self.robots:
            self.robots[robot_name]['laser_data'] = np.array(msg.ranges)
            
            min_distance = np.min(msg.ranges[np.isfinite(msg.ranges)])
            if min_distance < 0.2:
                self.collision_detected[robot_name] = True
    
    def _camera_callback(self, msg: Image, robot_id: int):
        robot_name = f"robot_{robot_id}"
        if robot_name in self.robots:
            self.robots[robot_name]['camera_data'] = msg
    
    def _cmd_vel_callback(self, msg: Twist):
        for robot_name, pub in self.robot_cmd_pubs.items():
            pub.publish(msg)
    
    def _reset_callback(self, msg: Bool):
        if msg.data:
            self.reset_simulation()
    
    def _check_collision(self, robot_name: str):
        if robot_name not in self.robots:
            return
        
        robot_pos = self.robots[robot_name]['position']
        
        for other_name, other_robot in self.robots.items():
            if other_name != robot_name:
                other_pos = other_robot['position']
                distance = np.sqrt(
                    (robot_pos[0] - other_pos[0])**2 + 
                    (robot_pos[1] - other_pos[1])**2
                )
                
                if distance < 0.5:
                    self.collision_detected[robot_name] = True
                    self.collision_detected[other_name] = True
    
    def _calculate_reward(self, robot_name: str):
        if robot_name not in self.robots or robot_name not in self.goals:
            return
        
        robot_pos = self.robots[robot_name]['position']
        goal_pos = self.goals[robot_name]
        
        distance_to_goal = np.sqrt(
            (robot_pos[0] - goal_pos[0])**2 + 
            (robot_pos[1] - goal_pos[1])**2
        )
        
        reward = self.step_penalty
        
        if self.collision_detected.get(robot_name, False):
            reward += self.collision_penalty
        
        if distance_to_goal < self.goal_tolerance:
            reward += self.goal_reward
        else:
            reward += 1.0 / (1.0 + distance_to_goal)
        
        done = (
            distance_to_goal < self.goal_tolerance or 
            self.collision_detected.get(robot_name, False) or
            self.episode_steps >= self.max_episode_steps
        )
        
        reward_msg = Float32MultiArray()
        reward_msg.data = [reward, distance_to_goal]
        self.reward_pub.publish(reward_msg)
        
        done_msg = Bool()
        done_msg.data = done
        self.done_pub.publish(done_msg)
        
        self.episode_steps += 1
    
    def _get_robot_urdf(self, model_name: str) -> str:
        basic_urdf = '''<?xml version="1.0"?>
        <robot name="simple_robot">
          <link name="base_link">
            <visual>
              <geometry>
                <cylinder radius="0.2" length="0.1"/>
              </geometry>
            </visual>
            <collision>
              <geometry>
                <cylinder radius="0.2" length="0.1"/>
              </geometry>
            </collision>
            <inertial>
              <mass value="1.0"/>
              <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
            </inertial>
          </link>
        </robot>'''
        
        return basic_urdf


def main(args=None):
    rclpy.init(args=args)
    
    adapter = GazeboSimulationAdapter()
    
    try:
        rclpy.spin(adapter)
    except KeyboardInterrupt:
        pass
    finally:
        adapter.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()