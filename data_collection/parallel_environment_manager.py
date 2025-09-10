#!/usr/bin/env python3

import asyncio
import logging
import time
import threading
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from collections import deque, defaultdict
import queue
import multiprocessing as mp
import concurrent.futures
import uuid

import ray
from ray.util.queue import Queue as RayQueue
import zmq
import msgpack
import redis
import pickle

from communication.optimized_serializers import OptimizedMessagePackSerializer, BatchedMessageProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnvironmentStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    ERROR = "error"
    CRASHED = "crashed"
    RESTARTING = "restarting"


class DataPriority(Enum):
    CRITICAL = 1    # Episode transitions, rewards
    HIGH = 2        # Observations with high information content
    MEDIUM = 3      # Regular observations
    LOW = 4         # Debug/status information


@dataclass
class EnvironmentConfig:
    env_id: str
    env_type: str
    ros_domain_id: int
    simulation_params: Dict[str, Any]
    resource_requirements: Dict[str, float]
    restart_policy: str = "always"
    max_restarts: int = 5
    health_check_interval: float = 30.0


@dataclass
class DataSample:
    env_id: str
    timestamp: float
    episode_id: str
    step_id: int
    observation: np.ndarray
    action: np.ndarray
    reward: float
    done: bool
    truncated: bool
    info: Dict[str, Any]
    priority: DataPriority = DataPriority.MEDIUM
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentMetrics:
    env_id: str
    status: EnvironmentStatus
    episodes_completed: int
    total_steps: int
    average_episode_length: float
    average_reward: float
    samples_per_second: float
    last_heartbeat: float
    error_count: int
    restart_count: int
    cpu_usage: float
    memory_usage: float
    network_latency_ms: float


class HighPerformanceDataBuffer:
    """High-performance circular buffer for environment data"""
    
    def __init__(self, 
                 capacity: int = 100000,
                 enable_compression: bool = True,
                 priority_queues: bool = True):
        
        self.capacity = capacity
        self.enable_compression = enable_compression
        self.serializer = OptimizedMessagePackSerializer(use_compression=enable_compression)
        
        if priority_queues:
            # Separate buffers by priority
            self.buffers = {
                priority: deque(maxlen=capacity // len(DataPriority))
                for priority in DataPriority
            }
        else:
            self.buffers = {DataPriority.MEDIUM: deque(maxlen=capacity)}
        
        self.lock = threading.RLock()
        self.stats = {
            'samples_added': 0,
            'samples_retrieved': 0,
            'buffer_overruns': 0,
            'compression_ratio': 1.0
        }
    
    def add_sample(self, sample: DataSample):
        """Add sample to appropriate priority buffer"""
        with self.lock:
            buffer = self.buffers.get(sample.priority, self.buffers[DataPriority.MEDIUM])
            
            if len(buffer) >= buffer.maxlen:
                self.stats['buffer_overruns'] += 1
            
            buffer.append(sample)
            self.stats['samples_added'] += 1
    
    def get_batch(self, 
                  batch_size: int = 32,
                  priority_sampling: bool = True) -> List[DataSample]:
        """Get a batch of samples with optional priority sampling"""
        
        with self.lock:
            if not priority_sampling:
                # Simple round-robin sampling
                all_samples = []
                for buffer in self.buffers.values():
                    all_samples.extend(list(buffer)[-batch_size//len(self.buffers):])
                return all_samples[:batch_size]
            
            # Priority-based sampling
            batch = []
            remaining = batch_size
            
            # Sample from highest priority first
            for priority in sorted(DataPriority, key=lambda x: x.value):
                if remaining <= 0:
                    break
                
                buffer = self.buffers.get(priority)
                if not buffer:
                    continue
                
                # Take proportional samples based on priority
                priority_weight = 1.0 / priority.value
                samples_to_take = min(
                    int(remaining * priority_weight),
                    len(buffer),
                    remaining
                )
                
                if samples_to_take > 0:
                    samples = list(buffer)[-samples_to_take:]
                    batch.extend(samples)
                    remaining -= samples_to_take
            
            self.stats['samples_retrieved'] += len(batch)
            return batch
    
    def get_stats(self) -> Dict[str, Any]:
        """Get buffer statistics"""
        with self.lock:
            buffer_sizes = {
                priority.name: len(buffer)
                for priority, buffer in self.buffers.items()
            }
            
            return {
                **self.stats,
                'buffer_sizes': buffer_sizes,
                'total_buffered': sum(buffer_sizes.values()),
                'capacity_utilization': sum(buffer_sizes.values()) / self.capacity
            }


class DistributedEnvironmentPool:
    """Manages a pool of distributed simulation environments"""
    
    def __init__(self, 
                 pool_size: int = 16,
                 max_concurrent_envs: int = 32,
                 redis_connection: Optional[redis.Redis] = None):
        
        self.pool_size = pool_size
        self.max_concurrent_envs = max_concurrent_envs
        
        # Environment management
        self.environments = {}  # env_id -> EnvironmentConfig
        self.env_metrics = {}   # env_id -> EnvironmentMetrics
        self.env_actors = {}    # env_id -> Ray actor
        
        # Data collection
        self.data_buffer = HighPerformanceDataBuffer()
        self.batch_processor = BatchedMessageProcessor(
            batch_size=64,
            batch_timeout_ms=50.0
        )
        
        # Communication
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        self.zmq_context = zmq.Context()
        
        # Performance tracking
        self.collection_stats = {
            'total_samples': 0,
            'samples_per_second': 0.0,
            'average_latency_ms': 0.0,
            'active_environments': 0,
            'failed_environments': 0
        }
        
        # Background tasks
        self._running = False
        self._monitoring_task = None
        self._collection_task = None
        
        # Initialize Ray if not already
        try:
            ray.get_runtime_context()
        except RuntimeError:
            ray.init(ignore_reinit_error=True)
    
    def start_pool(self):
        """Start the environment pool"""
        if self._running:
            return
        
        self._running = True
        
        # Start background tasks
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        self._monitoring_task = loop.create_task(self._monitoring_loop())
        self._collection_task = loop.create_task(self._data_collection_loop())
        
        # Start event loop in background
        self._event_loop_thread = threading.Thread(
            target=lambda: loop.run_forever(),
            daemon=True
        )
        self._event_loop_thread.start()
        
        logger.info(f"Environment pool started with capacity {self.pool_size}")
    
    def stop_pool(self):
        """Stop the environment pool"""
        self._running = False
        
        # Cancel tasks
        if self._monitoring_task:
            self._monitoring_task.cancel()
        if self._collection_task:
            self._collection_task.cancel()
        
        # Clean up environments
        for env_id in list(self.environments.keys()):
            self.remove_environment(env_id)
    
    def add_environment(self, config: EnvironmentConfig) -> bool:
        """Add a new environment to the pool"""
        if len(self.environments) >= self.max_concurrent_envs:
            logger.warning(f"Cannot add environment {config.env_id}: pool at capacity")
            return False
        
        try:
            # Create Ray actor for environment
            env_actor = self._create_environment_actor(config)
            
            # Initialize metrics
            self.env_metrics[config.env_id] = EnvironmentMetrics(
                env_id=config.env_id,
                status=EnvironmentStatus.IDLE,
                episodes_completed=0,
                total_steps=0,
                average_episode_length=0.0,
                average_reward=0.0,
                samples_per_second=0.0,
                last_heartbeat=time.time(),
                error_count=0,
                restart_count=0,
                cpu_usage=0.0,
                memory_usage=0.0,
                network_latency_ms=0.0
            )
            
            # Store configuration and actor
            self.environments[config.env_id] = config
            self.env_actors[config.env_id] = env_actor
            
            logger.info(f"Added environment {config.env_id} to pool")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add environment {config.env_id}: {e}")
            return False
    
    def remove_environment(self, env_id: str):
        """Remove environment from pool"""
        try:
            # Stop Ray actor
            if env_id in self.env_actors:
                ray.kill(self.env_actors[env_id])
                del self.env_actors[env_id]
            
            # Clean up tracking data
            if env_id in self.environments:
                del self.environments[env_id]
            if env_id in self.env_metrics:
                del self.env_metrics[env_id]
            
            logger.info(f"Removed environment {env_id} from pool")
            
        except Exception as e:
            logger.error(f"Failed to remove environment {env_id}: {e}")
    
    def _create_environment_actor(self, config: EnvironmentConfig):
        """Create Ray actor for environment"""
        
        @ray.remote(
            num_cpus=config.resource_requirements.get('cpu', 1.0),
            num_gpus=config.resource_requirements.get('gpu', 0.0),
            memory=config.resource_requirements.get('memory', 2) * 1024 * 1024 * 1024
        )
        class DistributedEnvironmentActor:
            def __init__(self, env_config: EnvironmentConfig):
                self.env_config = env_config
                self.env = None
                self.episode_data = []
                self.episode_count = 0
                self.step_count = 0
                self.last_reward = 0.0
                self.episode_start_time = time.time()
                
                # Initialize environment
                self._initialize_environment()
                
                # Communication setup
                self.zmq_context = zmq.Context()
                self.publisher = self.zmq_context.socket(zmq.PUB)
                self.publisher.connect(f"tcp://data-collector:5557")
                
                self.serializer = OptimizedMessagePackSerializer()
            
            def _initialize_environment(self):
                """Initialize the simulation environment"""
                try:
                    # This would initialize the actual simulation environment
                    # For now, we'll use a placeholder
                    from ray.rllib.env.env_context import EnvContext
                    from simulation.adapters.gazebo_adapter import GazeboSimulationAdapter
                    
                    # In practice, this would create the appropriate environment
                    # based on env_config.env_type
                    self.env = "placeholder"  # Actual environment initialization
                    
                    logger.info(f"Initialized environment {self.env_config.env_id}")
                    
                except Exception as e:
                    logger.error(f"Failed to initialize environment {self.env_config.env_id}: {e}")
                    raise
            
            def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
                """Reset environment and start new episode"""
                self.episode_data = []
                self.episode_count += 1
                self.episode_start_time = time.time()
                
                # Generate mock observation
                observation = np.random.rand(84, 84, 3).astype(np.uint8)
                
                return {
                    'observation': observation,
                    'info': {'episode_id': f"ep_{self.episode_count}"}
                }
            
            def step(self, action: np.ndarray) -> Dict[str, Any]:
                """Execute environment step"""
                self.step_count += 1
                
                # Generate mock step data
                observation = np.random.rand(84, 84, 3).astype(np.uint8)
                reward = np.random.normal(1.0, 0.5)
                done = np.random.random() < 0.01  # 1% chance of episode end
                truncated = self.step_count % 1000 == 0  # Truncate after 1000 steps
                
                self.last_reward = reward
                
                # Create data sample
                sample = DataSample(
                    env_id=self.env_config.env_id,
                    timestamp=time.time(),
                    episode_id=f"ep_{self.episode_count}",
                    step_id=self.step_count,
                    observation=observation,
                    action=action,
                    reward=reward,
                    done=done,
                    truncated=truncated,
                    info={'step_time': time.time()},
                    priority=DataPriority.HIGH if done else DataPriority.MEDIUM
                )
                
                # Store in episode data
                self.episode_data.append(sample)
                
                # Publish data sample
                self._publish_sample(sample)
                
                return {
                    'observation': observation,
                    'reward': reward,
                    'done': done,
                    'truncated': truncated,
                    'info': {'step_time': time.time()}
                }
            
            def _publish_sample(self, sample: DataSample):
                """Publish sample to data collection system"""
                try:
                    # Serialize with compression
                    serialized_data = self.serializer.serialize(sample)
                    
                    # Publish via ZMQ
                    self.publisher.send_multipart([
                        b"data_sample",
                        self.env_config.env_id.encode(),
                        serialized_data
                    ])
                    
                except Exception as e:
                    logger.error(f"Failed to publish sample from {self.env_config.env_id}: {e}")
            
            def get_metrics(self) -> Dict[str, Any]:
                """Get environment performance metrics"""
                current_time = time.time()
                episode_duration = current_time - self.episode_start_time
                
                return {
                    'env_id': self.env_config.env_id,
                    'episode_count': self.episode_count,
                    'step_count': self.step_count,
                    'last_reward': self.last_reward,
                    'episode_duration': episode_duration,
                    'samples_in_episode': len(self.episode_data),
                    'samples_per_second': len(self.episode_data) / max(episode_duration, 1.0),
                    'status': 'running'
                }
            
            def health_check(self) -> Dict[str, Any]:
                """Environment health check"""
                return {
                    'env_id': self.env_config.env_id,
                    'status': 'healthy',
                    'last_heartbeat': time.time(),
                    'episodes_completed': self.episode_count,
                    'total_steps': self.step_count
                }
        
        return DistributedEnvironmentActor.remote(config)
    
    async def _monitoring_loop(self):
        """Monitor environment health and performance"""
        while self._running:
            try:
                current_time = time.time()
                
                # Check health of all environments
                health_checks = []
                for env_id, actor in self.env_actors.items():
                    health_checks.append(actor.health_check.remote())
                
                if health_checks:
                    health_results = await asyncio.gather(*[
                        asyncio.create_task(asyncio.wrap_future(
                            concurrent.futures.ThreadPoolExecutor().submit(ray.get, check)
                        )) for check in health_checks
                    ], return_exceptions=True)
                    
                    # Process health check results
                    for i, result in enumerate(health_results):
                        if isinstance(result, Exception):
                            env_id = list(self.env_actors.keys())[i]
                            logger.error(f"Health check failed for {env_id}: {result}")
                            await self._handle_environment_failure(env_id)
                        else:
                            self._update_environment_metrics(result)
                
                # Update collection statistics
                self._update_collection_stats()
                
                await asyncio.sleep(10.0)  # Check every 10 seconds
                
            except Exception as e:
                logger.error(f"Monitoring loop error: {e}")
                await asyncio.sleep(5.0)
    
    async def _handle_environment_failure(self, env_id: str):
        """Handle environment failure and restart if needed"""
        try:
            config = self.environments.get(env_id)
            if not config:
                return
            
            metrics = self.env_metrics.get(env_id)
            if metrics:
                metrics.status = EnvironmentStatus.ERROR
                metrics.error_count += 1
            
            # Check restart policy
            if config.restart_policy == "always" and metrics.restart_count < config.max_restarts:
                logger.info(f"Restarting failed environment {env_id}")
                
                # Remove and recreate
                self.remove_environment(env_id)
                success = self.add_environment(config)
                
                if success and metrics:
                    metrics.restart_count += 1
                    metrics.status = EnvironmentStatus.RUNNING
            else:
                logger.error(f"Environment {env_id} failed permanently")
                self.remove_environment(env_id)
                
        except Exception as e:
            logger.error(f"Failed to handle environment failure for {env_id}: {e}")
    
    def _update_environment_metrics(self, health_data: Dict[str, Any]):
        """Update environment metrics from health check"""
        env_id = health_data.get('env_id')
        if env_id not in self.env_metrics:
            return
        
        metrics = self.env_metrics[env_id]
        metrics.last_heartbeat = health_data.get('last_heartbeat', time.time())
        metrics.episodes_completed = health_data.get('episodes_completed', 0)
        metrics.total_steps = health_data.get('total_steps', 0)
        
        if health_data.get('status') == 'healthy':
            metrics.status = EnvironmentStatus.RUNNING
        else:
            metrics.status = EnvironmentStatus.ERROR
    
    def _update_collection_stats(self):
        """Update data collection statistics"""
        active_envs = sum(1 for m in self.env_metrics.values() 
                         if m.status == EnvironmentStatus.RUNNING)
        
        failed_envs = sum(1 for m in self.env_metrics.values()
                         if m.status in [EnvironmentStatus.ERROR, EnvironmentStatus.CRASHED])
        
        total_samples = sum(m.total_steps for m in self.env_metrics.values())
        
        # Calculate samples per second
        if self.env_metrics:
            avg_samples_per_sec = np.mean([
                m.samples_per_second for m in self.env_metrics.values()
                if m.samples_per_second > 0
            ])
        else:
            avg_samples_per_sec = 0.0
        
        self.collection_stats.update({
            'total_samples': total_samples,
            'samples_per_second': avg_samples_per_sec,
            'active_environments': active_envs,
            'failed_environments': failed_envs
        })
    
    async def _data_collection_loop(self):
        """Collect data from environments"""
        # Setup ZMQ subscriber for data samples
        subscriber = self.zmq_context.socket(zmq.SUB)
        subscriber.bind("tcp://*:5557")
        subscriber.setsockopt_string(zmq.SUBSCRIBE, "data_sample")
        
        poller = zmq.Poller()
        poller.register(subscriber, zmq.POLLIN)
        
        serializer = OptimizedMessagePackSerializer()
        
        while self._running:
            try:
                # Poll for messages with timeout
                socks = dict(poller.poll(timeout=100))
                
                if subscriber in socks:
                    # Receive data sample
                    topic, env_id, data = subscriber.recv_multipart()
                    
                    # Deserialize sample
                    sample = serializer.deserialize(data)
                    
                    # Add to buffer
                    self.data_buffer.add_sample(sample)
                    
                    # Update Redis for real-time access
                    await self._update_redis_cache(sample)
                
                await asyncio.sleep(0.001)  # Minimal sleep to prevent busy waiting
                
            except Exception as e:
                logger.error(f"Data collection loop error: {e}")
                await asyncio.sleep(0.1)
    
    async def _update_redis_cache(self, sample: DataSample):
        """Update Redis cache with latest sample"""
        try:
            # Store latest sample per environment
            cache_key = f"latest_sample:{sample.env_id}"
            serialized = pickle.dumps(sample)
            
            self.redis_client.setex(
                cache_key,
                60,  # 1 minute expiry
                serialized
            )
            
            # Update environment statistics
            stats_key = f"env_stats:{sample.env_id}"
            stats = {
                'last_update': sample.timestamp,
                'episode_id': sample.episode_id,
                'step_id': sample.step_id,
                'reward': sample.reward
            }
            
            self.redis_client.hmset(stats_key, stats)
            self.redis_client.expire(stats_key, 300)  # 5 minutes
            
        except Exception as e:
            logger.error(f"Failed to update Redis cache: {e}")
    
    def get_data_batch(self, 
                      batch_size: int = 64,
                      priority_sampling: bool = True) -> List[DataSample]:
        """Get batch of collected data"""
        return self.data_buffer.get_batch(batch_size, priority_sampling)
    
    def get_pool_stats(self) -> Dict[str, Any]:
        """Get comprehensive pool statistics"""
        buffer_stats = self.data_buffer.get_stats()
        
        return {
            'pool_info': {
                'total_environments': len(self.environments),
                'active_environments': self.collection_stats['active_environments'],
                'failed_environments': self.collection_stats['failed_environments'],
                'max_capacity': self.max_concurrent_envs
            },
            'collection_stats': self.collection_stats.copy(),
            'buffer_stats': buffer_stats,
            'environment_metrics': {
                env_id: {
                    'status': metrics.status.value,
                    'episodes_completed': metrics.episodes_completed,
                    'total_steps': metrics.total_steps,
                    'samples_per_second': metrics.samples_per_second,
                    'error_count': metrics.error_count,
                    'restart_count': metrics.restart_count
                }
                for env_id, metrics in self.env_metrics.items()
            }
        }


# Factory function for creating optimized environment configurations
def create_optimized_environment_configs(
    num_environments: int = 16,
    env_type: str = "gazebo_navigation",
    base_ros_domain: int = 42
) -> List[EnvironmentConfig]:
    """Create optimized environment configurations"""
    
    configs = []
    
    for i in range(num_environments):
        config = EnvironmentConfig(
            env_id=f"env_{i:03d}",
            env_type=env_type,
            ros_domain_id=base_ros_domain + i,
            simulation_params={
                'world_name': f"training_world_{i % 4}",  # Rotate through 4 worlds
                'robot_model': 'turtlebot3',
                'spawn_position': {
                    'x': np.random.uniform(-5, 5),
                    'y': np.random.uniform(-5, 5),
                    'theta': np.random.uniform(0, 2*np.pi)
                },
                'goal_position': {
                    'x': np.random.uniform(-5, 5),
                    'y': np.random.uniform(-5, 5)
                },
                'physics_params': {
                    'real_time_factor': 1.0,
                    'max_step_size': 0.001,
                    'gravity': -9.81
                }
            },
            resource_requirements={
                'cpu': 2.0,
                'memory': 4.0,  # GB
                'gpu': 0.0
            },
            restart_policy="always",
            max_restarts=5,
            health_check_interval=30.0
        )
        
        configs.append(config)
    
    return configs


# Example usage and testing
async def test_parallel_environment_manager():
    """Test the parallel environment manager"""
    
    # Create environment pool
    pool = DistributedEnvironmentPool(
        pool_size=8,
        max_concurrent_envs=16
    )
    
    # Create environment configurations
    configs = create_optimized_environment_configs(num_environments=8)
    
    # Start the pool
    pool.start_pool()
    
    # Add environments
    for config in configs:
        success = pool.add_environment(config)
        if not success:
            logger.warning(f"Failed to add environment {config.env_id}")
    
    # Let environments run and collect data
    logger.info("Collecting data from environments...")
    await asyncio.sleep(30)
    
    # Get some data batches
    for i in range(5):
        batch = pool.get_data_batch(batch_size=32)
        logger.info(f"Batch {i}: collected {len(batch)} samples")
    
    # Get statistics
    stats = pool.get_pool_stats()
    logger.info(f"Pool statistics: {stats}")
    
    # Stop the pool
    pool.stop_pool()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_parallel_environment_manager())