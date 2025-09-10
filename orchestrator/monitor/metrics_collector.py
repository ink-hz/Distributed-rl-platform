import asyncio
import logging
from typing import Dict, Any, List
from datetime import datetime, timedelta
import prometheus_client
from prometheus_client import CollectorRegistry, Gauge, Counter, Histogram, push_to_gateway
import psutil
import ray
import redis
import pickle
import json
from dataclasses import dataclass, asdict
import numpy as np
from collections import deque

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MetricSnapshot:
    timestamp: datetime
    job_id: str
    metric_type: str
    value: float
    metadata: Dict[str, Any]


class MetricsCollector:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.redis_client = None
        self.ray_address = config.get('ray_address')
        self.prometheus_gateway = config.get('prometheus_gateway', 'localhost:9091')
        
        self.registry = CollectorRegistry()
        self._setup_metrics()
        
        self.metric_buffer = deque(maxlen=10000)
        self.aggregation_window = config.get('aggregation_window', 60)
        
        self._initialize_clients()
    
    def _setup_metrics(self):
        self.training_metrics = {
            'loss': Gauge('rl_training_loss', 'Training loss', ['job_id', 'algorithm'], registry=self.registry),
            'reward': Gauge('rl_episode_reward', 'Episode reward', ['job_id', 'env_id'], registry=self.registry),
            'episode_length': Gauge('rl_episode_length', 'Episode length', ['job_id', 'env_id'], registry=self.registry),
            'learning_rate': Gauge('rl_learning_rate', 'Current learning rate', ['job_id'], registry=self.registry),
            'entropy': Gauge('rl_policy_entropy', 'Policy entropy', ['job_id'], registry=self.registry),
            'kl_divergence': Gauge('rl_kl_divergence', 'KL divergence', ['job_id'], registry=self.registry),
            'value_loss': Gauge('rl_value_loss', 'Value function loss', ['job_id'], registry=self.registry),
            'policy_loss': Gauge('rl_policy_loss', 'Policy loss', ['job_id'], registry=self.registry),
        }
        
        self.system_metrics = {
            'cpu_percent': Gauge('system_cpu_percent', 'CPU utilization', ['node_id'], registry=self.registry),
            'memory_percent': Gauge('system_memory_percent', 'Memory utilization', ['node_id'], registry=self.registry),
            'gpu_utilization': Gauge('system_gpu_utilization', 'GPU utilization', ['node_id', 'gpu_id'], registry=self.registry),
            'gpu_memory': Gauge('system_gpu_memory', 'GPU memory usage', ['node_id', 'gpu_id'], registry=self.registry),
            'network_throughput': Gauge('system_network_throughput', 'Network throughput', ['node_id', 'direction'], registry=self.registry),
            'disk_io': Gauge('system_disk_io', 'Disk I/O', ['node_id', 'operation'], registry=self.registry),
        }
        
        self.ray_metrics = {
            'num_actors': Gauge('ray_num_actors', 'Number of Ray actors', ['state'], registry=self.registry),
            'num_tasks': Gauge('ray_num_tasks', 'Number of Ray tasks', ['state'], registry=self.registry),
            'object_store_memory': Gauge('ray_object_store_memory', 'Ray object store memory', ['type'], registry=self.registry),
            'available_resources': Gauge('ray_available_resources', 'Available Ray resources', ['resource_type'], registry=self.registry),
        }
        
        self.communication_metrics = {
            'ros_latency': Histogram('ros_communication_latency', 'ROS communication latency', ['job_id', 'message_type'], registry=self.registry),
            'zmq_throughput': Gauge('zmq_throughput', 'ZMQ message throughput', ['job_id', 'direction'], registry=self.registry),
            'simulation_step_time': Histogram('simulation_step_time', 'Simulation step execution time', ['job_id', 'env_id'], registry=self.registry),
        }
        
        self.counters = {
            'episodes_completed': Counter('rl_episodes_completed', 'Total episodes completed', ['job_id'], registry=self.registry),
            'training_steps': Counter('rl_training_steps', 'Total training steps', ['job_id'], registry=self.registry),
            'rollout_steps': Counter('rl_rollout_steps', 'Total rollout steps', ['job_id'], registry=self.registry),
            'checkpoints_saved': Counter('rl_checkpoints_saved', 'Total checkpoints saved', ['job_id'], registry=self.registry),
        }
    
    def _initialize_clients(self):
        redis_host = self.config.get('redis_host', 'localhost')
        redis_port = self.config.get('redis_port', 6379)
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, db=0)
        
        logger.info(f"Connected to Redis at {redis_host}:{redis_port}")
    
    async def collect_training_metrics(self, job_id: str):
        try:
            metrics_key = f"metrics:{job_id}"
            raw_metrics = self.redis_client.get(metrics_key)
            
            if raw_metrics:
                metrics = pickle.loads(raw_metrics)
                
                if 'loss' in metrics:
                    self.training_metrics['loss'].labels(
                        job_id=job_id,
                        algorithm=metrics.get('algorithm', 'PPO')
                    ).set(metrics['loss'])
                
                if 'episode_reward_mean' in metrics:
                    self.training_metrics['reward'].labels(
                        job_id=job_id,
                        env_id='all'
                    ).set(metrics['episode_reward_mean'])
                
                if 'episode_len_mean' in metrics:
                    self.training_metrics['episode_length'].labels(
                        job_id=job_id,
                        env_id='all'
                    ).set(metrics['episode_len_mean'])
                
                if 'cur_lr' in metrics:
                    self.training_metrics['learning_rate'].labels(
                        job_id=job_id
                    ).set(metrics['cur_lr'])
                
                if 'entropy' in metrics:
                    self.training_metrics['entropy'].labels(
                        job_id=job_id
                    ).set(metrics['entropy'])
                
                if 'kl' in metrics:
                    self.training_metrics['kl_divergence'].labels(
                        job_id=job_id
                    ).set(metrics['kl'])
                
                if 'vf_loss' in metrics:
                    self.training_metrics['value_loss'].labels(
                        job_id=job_id
                    ).set(metrics['vf_loss'])
                
                if 'policy_loss' in metrics:
                    self.training_metrics['policy_loss'].labels(
                        job_id=job_id
                    ).set(metrics['policy_loss'])
                
                if 'episodes_total' in metrics:
                    self.counters['episodes_completed'].labels(
                        job_id=job_id
                    )._value.set(metrics['episodes_total'])
                
                if 'timesteps_total' in metrics:
                    self.counters['training_steps'].labels(
                        job_id=job_id
                    )._value.set(metrics['timesteps_total'])
                
                snapshot = MetricSnapshot(
                    timestamp=datetime.now(),
                    job_id=job_id,
                    metric_type='training',
                    value=metrics.get('episode_reward_mean', 0),
                    metadata=metrics
                )
                self.metric_buffer.append(snapshot)
                
        except Exception as e:
            logger.error(f"Failed to collect training metrics for job {job_id}: {e}")
    
    async def collect_system_metrics(self):
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            
            node_id = self.config.get('node_id', 'default')
            
            self.system_metrics['cpu_percent'].labels(node_id=node_id).set(cpu_percent)
            self.system_metrics['memory_percent'].labels(node_id=node_id).set(memory.percent)
            
            net_io = psutil.net_io_counters()
            self.system_metrics['network_throughput'].labels(
                node_id=node_id,
                direction='sent'
            ).set(net_io.bytes_sent)
            self.system_metrics['network_throughput'].labels(
                node_id=node_id,
                direction='recv'
            ).set(net_io.bytes_recv)
            
            disk_io = psutil.disk_io_counters()
            if disk_io:
                self.system_metrics['disk_io'].labels(
                    node_id=node_id,
                    operation='read'
                ).set(disk_io.read_bytes)
                self.system_metrics['disk_io'].labels(
                    node_id=node_id,
                    operation='write'
                ).set(disk_io.write_bytes)
            
            try:
                import pynvml
                pynvml.nvmlInit()
                device_count = pynvml.nvmlDeviceGetCount()
                
                for i in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    self.system_metrics['gpu_utilization'].labels(
                        node_id=node_id,
                        gpu_id=str(i)
                    ).set(util.gpu)
                    
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    self.system_metrics['gpu_memory'].labels(
                        node_id=node_id,
                        gpu_id=str(i)
                    ).set(mem_info.used / mem_info.total * 100)
                
            except Exception as e:
                logger.debug(f"GPU metrics collection failed: {e}")
            
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")
    
    async def collect_ray_metrics(self):
        try:
            ray.init(address=self.ray_address, ignore_reinit_error=True)
            
            from ray.util.state import list_actors, list_tasks
            
            actors = list_actors()
            num_alive_actors = sum(1 for a in actors if a.state == 'ALIVE')
            num_dead_actors = sum(1 for a in actors if a.state == 'DEAD')
            
            self.ray_metrics['num_actors'].labels(state='alive').set(num_alive_actors)
            self.ray_metrics['num_actors'].labels(state='dead').set(num_dead_actors)
            
            tasks = list_tasks()
            num_running_tasks = sum(1 for t in tasks if t.state == 'RUNNING')
            num_pending_tasks = sum(1 for t in tasks if t.state == 'PENDING')
            
            self.ray_metrics['num_tasks'].labels(state='running').set(num_running_tasks)
            self.ray_metrics['num_tasks'].labels(state='pending').set(num_pending_tasks)
            
            resources = ray.available_resources()
            for resource, value in resources.items():
                if resource in ['CPU', 'GPU', 'memory']:
                    self.ray_metrics['available_resources'].labels(
                        resource_type=resource.lower()
                    ).set(value)
            
        except Exception as e:
            logger.error(f"Failed to collect Ray metrics: {e}")
    
    async def collect_communication_metrics(self, job_id: str):
        try:
            comm_key = f"communication:{job_id}"
            raw_data = self.redis_client.get(comm_key)
            
            if raw_data:
                comm_metrics = json.loads(raw_data)
                
                if 'ros_latency' in comm_metrics:
                    for msg_type, latencies in comm_metrics['ros_latency'].items():
                        for latency in latencies:
                            self.communication_metrics['ros_latency'].labels(
                                job_id=job_id,
                                message_type=msg_type
                            ).observe(latency)
                
                if 'zmq_throughput' in comm_metrics:
                    for direction, throughput in comm_metrics['zmq_throughput'].items():
                        self.communication_metrics['zmq_throughput'].labels(
                            job_id=job_id,
                            direction=direction
                        ).set(throughput)
                
                if 'sim_step_times' in comm_metrics:
                    for env_id, times in comm_metrics['sim_step_times'].items():
                        for step_time in times:
                            self.communication_metrics['simulation_step_time'].labels(
                                job_id=job_id,
                                env_id=env_id
                            ).observe(step_time)
        
        except Exception as e:
            logger.error(f"Failed to collect communication metrics for job {job_id}: {e}")
    
    async def aggregate_metrics(self) -> Dict[str, Any]:
        current_time = datetime.now()
        window_start = current_time - timedelta(seconds=self.aggregation_window)
        
        recent_metrics = [
            m for m in self.metric_buffer
            if m.timestamp >= window_start
        ]
        
        if not recent_metrics:
            return {}
        
        aggregated = {
            'timestamp': current_time.isoformat(),
            'window_seconds': self.aggregation_window,
            'num_samples': len(recent_metrics),
        }
        
        by_job = {}
        for metric in recent_metrics:
            if metric.job_id not in by_job:
                by_job[metric.job_id] = []
            by_job[metric.job_id].append(metric.value)
        
        for job_id, values in by_job.items():
            aggregated[f'{job_id}_mean'] = np.mean(values)
            aggregated[f'{job_id}_std'] = np.std(values)
            aggregated[f'{job_id}_min'] = np.min(values)
            aggregated[f'{job_id}_max'] = np.max(values)
        
        return aggregated
    
    async def push_metrics(self):
        try:
            push_to_gateway(
                self.prometheus_gateway,
                job='rl_training_metrics',
                registry=self.registry
            )
            logger.debug("Successfully pushed metrics to Prometheus gateway")
        except Exception as e:
            logger.error(f"Failed to push metrics: {e}")
    
    async def collect_loop(self):
        while True:
            try:
                active_jobs = self.redis_client.smembers('active_jobs')
                
                tasks = []
                for job_id in active_jobs:
                    job_id = job_id.decode('utf-8') if isinstance(job_id, bytes) else job_id
                    tasks.append(self.collect_training_metrics(job_id))
                    tasks.append(self.collect_communication_metrics(job_id))
                
                tasks.append(self.collect_system_metrics())
                tasks.append(self.collect_ray_metrics())
                
                await asyncio.gather(*tasks, return_exceptions=True)
                
                aggregated = await self.aggregate_metrics()
                if aggregated:
                    self.redis_client.set(
                        'aggregated_metrics',
                        json.dumps(aggregated),
                        ex=300
                    )
                
                await self.push_metrics()
                
            except Exception as e:
                logger.error(f"Error in collection loop: {e}")
            
            await asyncio.sleep(self.config.get('collection_interval', 10))


async def main():
    config = {
        'redis_host': 'localhost',
        'redis_port': 6379,
        'ray_address': 'ray://localhost:10001',
        'prometheus_gateway': 'localhost:9091',
        'collection_interval': 10,
        'aggregation_window': 60,
        'node_id': 'main'
    }
    
    collector = MetricsCollector(config)
    await collector.collect_loop()


if __name__ == "__main__":
    asyncio.run(main())