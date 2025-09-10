import gymnasium as gym
from gymnasium import spaces
import numpy as np
import asyncio
import threading
import queue
import time
from typing import Dict, Any, Tuple, Optional
import logging
from dataclasses import dataclass
import zmq
import msgpack

logger = logging.getLogger(__name__)


@dataclass
class SimulationState:
    observation: np.ndarray
    reward: float
    done: bool
    truncated: bool
    info: Dict[str, Any]
    timestamp: float


class SimulationEnv(gym.Env):
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__()
        
        self.env_config = env_config['env_config']
        self.ros_config = env_config['ros_config']
        
        obs_config = self.env_config['observation_space']
        self.observation_space = spaces.Box(
            low=0, 
            high=255, 
            shape=tuple(obs_config['shape']), 
            dtype=np.uint8
        )
        
        action_config = self.env_config['action_space']
        if action_config['type'] == 'discrete':
            self.action_space = spaces.Discrete(action_config['n'])
        else:
            self.action_space = spaces.Box(
                low=-1.0, 
                high=1.0, 
                shape=(action_config['n'],), 
                dtype=np.float32
            )
        
        self.step_rate = self.ros_config['step_rate']
        self.timeout = self.ros_config['timeout']
        self.ros_domain_id = self.ros_config['ros_domain_id']
        
        self._setup_communication()
        self.state_queue = queue.Queue(maxsize=100)
        self.action_queue = queue.Queue(maxsize=100)
        
        self.communication_thread = None
        self.running = False
        self.current_state = None
        self.episode_steps = 0
        self.max_episode_steps = self.env_config['max_episode_steps']
        
    def _setup_communication(self):
        self.context = zmq.Context()
        
        self.state_socket = self.context.socket(zmq.SUB)
        self.state_socket.connect(f"tcp://ros-bridge-service:5555")
        self.state_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        
        self.action_socket = self.context.socket(zmq.PUB)
        self.action_socket.connect(f"tcp://ros-bridge-service:5556")
        
        logger.info(f"Connected to ROS bridge for domain {self.ros_domain_id}")
    
    def _communication_loop(self):
        poller = zmq.Poller()
        poller.register(self.state_socket, zmq.POLLIN)
        
        while self.running:
            try:
                socks = dict(poller.poll(100))
                
                if self.state_socket in socks:
                    message = self.state_socket.recv()
                    data = msgpack.unpackb(message, raw=False)
                    
                    state = SimulationState(
                        observation=np.array(data['observation'], dtype=np.uint8),
                        reward=data['reward'],
                        done=data['done'],
                        truncated=data.get('truncated', False),
                        info=data.get('info', {}),
                        timestamp=time.time()
                    )
                    
                    if not self.state_queue.full():
                        self.state_queue.put(state)
                
                if not self.action_queue.empty():
                    action = self.action_queue.get_nowait()
                    message = msgpack.packb({
                        'action': action.tolist() if isinstance(action, np.ndarray) else action,
                        'timestamp': time.time()
                    })
                    self.action_socket.send(message)
                    
            except Exception as e:
                logger.error(f"Communication error: {e}")
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        if not self.running:
            self.running = True
            self.communication_thread = threading.Thread(target=self._communication_loop)
            self.communication_thread.daemon = True
            self.communication_thread.start()
        
        reset_msg = msgpack.packb({'command': 'reset', 'seed': seed})
        self.action_socket.send(reset_msg)
        
        start_time = time.time()
        while time.time() - start_time < self.timeout:
            try:
                state = self.state_queue.get(timeout=0.1)
                self.current_state = state
                self.episode_steps = 0
                return state.observation, state.info
            except queue.Empty:
                continue
        
        logger.warning("Reset timeout reached, returning default observation")
        default_obs = np.zeros(self.observation_space.shape, dtype=np.uint8)
        return default_obs, {}
    
    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        if not self.running:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        
        self.action_queue.put(action)
        
        start_time = time.time()
        while time.time() - start_time < 1.0 / self.step_rate:
            try:
                state = self.state_queue.get(timeout=0.01)
                self.current_state = state
                self.episode_steps += 1
                
                truncated = state.truncated or (self.episode_steps >= self.max_episode_steps)
                
                state.info['episode_steps'] = self.episode_steps
                state.info['communication_latency'] = time.time() - state.timestamp
                
                return state.observation, state.reward, state.done, truncated, state.info
            except queue.Empty:
                continue
        
        logger.warning("Step timeout reached, returning last known state")
        if self.current_state:
            return (
                self.current_state.observation,
                -1.0,
                True,
                True,
                {'timeout': True}
            )
        else:
            return (
                np.zeros(self.observation_space.shape, dtype=np.uint8),
                -1.0,
                True,
                True,
                {'timeout': True}
            )
    
    def close(self):
        self.running = False
        if self.communication_thread:
            self.communication_thread.join(timeout=2.0)
        
        self.state_socket.close()
        self.action_socket.close()
        self.context.term()
        
        super().close()
    
    def render(self):
        pass


class MultiAgentSimulationEnv(SimulationEnv):
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self.num_agents = env_config.get('num_agents', 4)
        self.agent_ids = [f"agent_{i}" for i in range(self.num_agents)]
        
        self.observation_space = spaces.Dict({
            agent_id: self.observation_space
            for agent_id in self.agent_ids
        })
        
        self.action_space = spaces.Dict({
            agent_id: self.action_space
            for agent_id in self.agent_ids
        })
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        obs, info = super().reset(seed=seed, options=options)
        
        obs_dict = {agent_id: obs.copy() for agent_id in self.agent_ids}
        info_dict = {agent_id: info.copy() for agent_id in self.agent_ids}
        
        return obs_dict, info_dict
    
    def step(self, action_dict: Dict[str, Any]) -> Tuple[Dict, Dict, Dict, Dict, Dict]:
        combined_action = np.array([action_dict[agent_id] for agent_id in self.agent_ids])
        
        obs, reward, done, truncated, info = super().step(combined_action)
        
        obs_dict = {agent_id: obs.copy() for agent_id in self.agent_ids}
        reward_dict = {agent_id: reward for agent_id in self.agent_ids}
        done_dict = {agent_id: done for agent_id in self.agent_ids}
        done_dict["__all__"] = done
        truncated_dict = {agent_id: truncated for agent_id in self.agent_ids}
        truncated_dict["__all__"] = truncated
        info_dict = {agent_id: info.copy() for agent_id in self.agent_ids}
        
        return obs_dict, reward_dict, done_dict, truncated_dict, info_dict