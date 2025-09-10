#!/usr/bin/env python3

import asyncio
import logging
import time
import json
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from collections import deque, defaultdict
import threading
import statistics
import pickle

import prometheus_client
from prometheus_client import CollectorRegistry, Gauge, Counter, Histogram, Summary
import redis
import ray
from ray.util.state import list_nodes, list_actors, list_tasks
import psutil
import kubernetes
from kubernetes import client, config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class MetricType(Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


@dataclass
class Alert:
    alert_id: str
    level: AlertLevel
    title: str
    description: str
    metric_name: str
    threshold_value: float
    current_value: float
    timestamp: float
    resolved: bool = False
    resolution_time: Optional[float] = None
    actions_taken: List[str] = field(default_factory=list)


@dataclass
class MetricConfig:
    name: str
    metric_type: MetricType
    description: str
    labels: List[str] = field(default_factory=list)
    buckets: Optional[List[float]] = None  # For histograms
    quantiles: Optional[Dict[float, float]] = None  # For summaries


@dataclass
class ThresholdRule:
    metric_name: str
    condition: str  # "gt", "lt", "eq", "gte", "lte"
    threshold: float
    duration: float  # seconds
    alert_level: AlertLevel
    description: str
    auto_action: Optional[str] = None


class AdvancedMetricsCollector:
    """Advanced metrics collection with ML-based anomaly detection"""
    
    def __init__(self, 
                 collection_interval: float = 10.0,
                 redis_connection: Optional[redis.Redis] = None):
        
        self.collection_interval = collection_interval
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        
        # Prometheus metrics
        self.registry = CollectorRegistry()
        self._setup_metrics()
        
        # Historical data for anomaly detection
        self.metric_history = defaultdict(lambda: deque(maxlen=2000))
        self.anomaly_scores = defaultdict(lambda: deque(maxlen=1000))
        
        # Kubernetes client
        try:
            config.load_incluster_config()
        except:
            config.load_kube_config()
        self.k8s_client = client.CoreV1Api()
        
        # Background tasks
        self._running = False
        self._collection_task = None
        self._anomaly_task = None
    
    def _setup_metrics(self):
        """Setup Prometheus metrics"""
        
        # Training metrics
        self.training_metrics = {
            'episode_reward': Gauge('rl_episode_reward_current', 'Current episode reward', ['job_id', 'env_id'], registry=self.registry),
            'episode_length': Gauge('rl_episode_length_current', 'Current episode length', ['job_id', 'env_id'], registry=self.registry),
            'training_loss': Gauge('rl_training_loss', 'Training loss', ['job_id', 'loss_type'], registry=self.registry),
            'learning_rate': Gauge('rl_learning_rate', 'Current learning rate', ['job_id'], registry=self.registry),
            'samples_per_second': Gauge('rl_samples_per_second', 'Training samples per second', ['job_id'], registry=self.registry),
            'policy_entropy': Gauge('rl_policy_entropy', 'Policy entropy', ['job_id'], registry=self.registry),
            'value_function_error': Gauge('rl_value_function_error', 'Value function error', ['job_id'], registry=self.registry)
        }
        
        # System metrics
        self.system_metrics = {
            'cpu_utilization': Gauge('system_cpu_utilization', 'CPU utilization percentage', ['node_id', 'cpu_type'], registry=self.registry),
            'memory_utilization': Gauge('system_memory_utilization', 'Memory utilization percentage', ['node_id'], registry=self.registry),
            'gpu_utilization': Gauge('system_gpu_utilization', 'GPU utilization percentage', ['node_id', 'gpu_id'], registry=self.registry),
            'gpu_memory_utilization': Gauge('system_gpu_memory_utilization', 'GPU memory utilization', ['node_id', 'gpu_id'], registry=self.registry),
            'gpu_temperature': Gauge('system_gpu_temperature', 'GPU temperature celsius', ['node_id', 'gpu_id'], registry=self.registry),
            'network_bandwidth': Gauge('system_network_bandwidth_mbps', 'Network bandwidth usage', ['node_id', 'direction'], registry=self.registry),
            'disk_io_rate': Gauge('system_disk_io_rate', 'Disk I/O rate', ['node_id', 'operation'], registry=self.registry),
            'memory_pressure': Gauge('system_memory_pressure', 'Memory pressure indicator', ['node_id'], registry=self.registry)
        }
        
        # Ray cluster metrics
        self.ray_metrics = {
            'nodes_total': Gauge('ray_nodes_total', 'Total Ray nodes', registry=self.registry),
            'nodes_alive': Gauge('ray_nodes_alive', 'Alive Ray nodes', registry=self.registry),
            'actors_total': Gauge('ray_actors_total', 'Total Ray actors', ['state'], registry=self.registry),
            'tasks_total': Gauge('ray_tasks_total', 'Total Ray tasks', ['state'], registry=self.registry),
            'object_store_memory': Gauge('ray_object_store_memory_bytes', 'Ray object store memory usage', ['node_id', 'type'], registry=self.registry),
            'cluster_resources': Gauge('ray_cluster_resources', 'Ray cluster resources', ['resource_type', 'state'], registry=self.registry),
            'scheduling_latency': Histogram('ray_scheduling_latency_seconds', 'Ray task scheduling latency', registry=self.registry)
        }
        
        # Communication metrics
        self.communication_metrics = {
            'message_latency': Histogram('communication_message_latency_ms', 'Message latency', ['protocol', 'message_type'], registry=self.registry),
            'message_throughput': Gauge('communication_message_throughput', 'Message throughput per second', ['protocol', 'direction'], registry=self.registry),
            'serialization_time': Histogram('communication_serialization_time_ms', 'Serialization time', ['serializer'], registry=self.registry),
            'compression_ratio': Gauge('communication_compression_ratio', 'Data compression ratio', ['compressor'], registry=self.registry),
            'network_errors': Counter('communication_network_errors_total', 'Network communication errors', ['error_type'], registry=self.registry)
        }
        
        # Custom application metrics
        self.application_metrics = {
            'environments_active': Gauge('rl_environments_active', 'Active simulation environments', registry=self.registry),
            'environments_failed': Counter('rl_environments_failed_total', 'Failed environments', ['failure_reason'], registry=self.registry),
            'checkpoint_save_time': Histogram('rl_checkpoint_save_time_seconds', 'Checkpoint save time', registry=self.registry),
            'data_collection_rate': Gauge('rl_data_collection_rate', 'Data collection rate samples/sec', ['env_type'], registry=self.registry),
            'training_convergence': Gauge('rl_training_convergence', 'Training convergence indicator', ['job_id'], registry=self.registry)
        }
    
    def start_collection(self):
        """Start metrics collection"""
        if self._running:
            return
        
        self._running = True
        
        # Start async tasks
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        self._collection_task = loop.create_task(self._collection_loop())
        self._anomaly_task = loop.create_task(self._anomaly_detection_loop())
        
        # Start event loop in background
        self._event_loop_thread = threading.Thread(
            target=lambda: loop.run_forever(),
            daemon=True
        )
        self._event_loop_thread.start()
        
        logger.info("Advanced metrics collection started")
    
    def stop_collection(self):
        """Stop metrics collection"""
        self._running = False
        
        if self._collection_task:
            self._collection_task.cancel()
        if self._anomaly_task:
            self._anomaly_task.cancel()
    
    async def _collection_loop(self):
        """Main metrics collection loop"""
        while self._running:
            try:
                start_time = time.time()
                
                # Collect all metrics in parallel
                await asyncio.gather(
                    self._collect_training_metrics(),
                    self._collect_system_metrics(),
                    self._collect_ray_metrics(),
                    self._collect_communication_metrics(),
                    self._collect_application_metrics(),
                    return_exceptions=True
                )
                
                # Store collection latency
                collection_time = time.time() - start_time
                self.metric_history['collection_latency'].append(collection_time)
                
                await asyncio.sleep(self.collection_interval)
                
            except Exception as e:
                logger.error(f"Metrics collection error: {e}")
                await asyncio.sleep(5.0)
    
    async def _collect_training_metrics(self):
        """Collect RL training metrics"""
        try:
            # Get training metrics from Redis
            active_jobs = self.redis_client.smembers('active_training_jobs')
            
            for job_id_bytes in active_jobs:
                job_id = job_id_bytes.decode('utf-8')
                
                metrics_key = f"training_metrics:{job_id}"
                metrics_data = self.redis_client.get(metrics_key)
                
                if metrics_data:
                    metrics = pickle.loads(metrics_data)
                    
                    # Update Prometheus metrics
                    if 'episode_reward_mean' in metrics:
                        self.training_metrics['episode_reward'].labels(job_id=job_id, env_id='all').set(metrics['episode_reward_mean'])
                        self.metric_history[f'episode_reward_{job_id}'].append(metrics['episode_reward_mean'])
                    
                    if 'episode_len_mean' in metrics:
                        self.training_metrics['episode_length'].labels(job_id=job_id, env_id='all').set(metrics['episode_len_mean'])
                    
                    if 'policy_loss' in metrics:
                        self.training_metrics['training_loss'].labels(job_id=job_id, loss_type='policy').set(metrics['policy_loss'])
                    
                    if 'vf_loss' in metrics:
                        self.training_metrics['training_loss'].labels(job_id=job_id, loss_type='value_function').set(metrics['vf_loss'])
                    
                    if 'cur_lr' in metrics:
                        self.training_metrics['learning_rate'].labels(job_id=job_id).set(metrics['cur_lr'])
                    
                    if 'timesteps_per_second' in metrics:
                        self.training_metrics['samples_per_second'].labels(job_id=job_id).set(metrics['timesteps_per_second'])
                        self.metric_history[f'samples_per_second_{job_id}'].append(metrics['timesteps_per_second'])
                    
                    if 'entropy' in metrics:
                        self.training_metrics['policy_entropy'].labels(job_id=job_id).set(metrics['entropy'])
                    
        except Exception as e:
            logger.error(f"Training metrics collection error: {e}")
    
    async def _collect_system_metrics(self):
        """Collect system resource metrics"""
        try:
            # Get node information from Kubernetes
            nodes = self.k8s_client.list_node()
            
            for node in nodes.items:
                node_name = node.metadata.name
                
                # CPU metrics
                cpu_percent = psutil.cpu_percent(interval=1, percpu=True)
                for i, cpu_usage in enumerate(cpu_percent):
                    self.system_metrics['cpu_utilization'].labels(node_id=node_name, cpu_type=f'core_{i}').set(cpu_usage)
                
                # Memory metrics
                memory = psutil.virtual_memory()
                self.system_metrics['memory_utilization'].labels(node_id=node_name).set(memory.percent)
                self.metric_history[f'memory_util_{node_name}'].append(memory.percent)
                
                # Memory pressure calculation
                memory_pressure = self._calculate_memory_pressure(memory)
                self.system_metrics['memory_pressure'].labels(node_id=node_name).set(memory_pressure)
                
                # Network metrics
                net_io = psutil.net_io_counters()
                if net_io:
                    # Convert to Mbps (approximate)
                    sent_mbps = (net_io.bytes_sent * 8) / (1024 * 1024) / self.collection_interval
                    recv_mbps = (net_io.bytes_recv * 8) / (1024 * 1024) / self.collection_interval
                    
                    self.system_metrics['network_bandwidth'].labels(node_id=node_name, direction='sent').set(sent_mbps)
                    self.system_metrics['network_bandwidth'].labels(node_id=node_name, direction='received').set(recv_mbps)
                
                # Disk I/O metrics
                disk_io = psutil.disk_io_counters()
                if disk_io:
                    read_rate = disk_io.read_bytes / self.collection_interval
                    write_rate = disk_io.write_bytes / self.collection_interval
                    
                    self.system_metrics['disk_io_rate'].labels(node_id=node_name, operation='read').set(read_rate)
                    self.system_metrics['disk_io_rate'].labels(node_id=node_name, operation='write').set(write_rate)
                
                # GPU metrics (if available)
                await self._collect_gpu_metrics(node_name)
                
        except Exception as e:
            logger.error(f"System metrics collection error: {e}")
    
    async def _collect_gpu_metrics(self, node_name: str):
        """Collect GPU metrics"""
        try:
            import pynvml
            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()
            
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                
                # GPU utilization
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                self.system_metrics['gpu_utilization'].labels(node_id=node_name, gpu_id=str(i)).set(utilization.gpu)
                self.metric_history[f'gpu_util_{node_name}_{i}'].append(utilization.gpu)
                
                # GPU memory
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory_percent = (mem_info.used / mem_info.total) * 100
                self.system_metrics['gpu_memory_utilization'].labels(node_id=node_name, gpu_id=str(i)).set(memory_percent)
                
                # GPU temperature
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    self.system_metrics['gpu_temperature'].labels(node_id=node_name, gpu_id=str(i)).set(temp)
                    self.metric_history[f'gpu_temp_{node_name}_{i}'].append(temp)
                except:
                    pass  # Temperature not available on all GPUs
                    
        except ImportError:
            pass  # pynvml not available
        except Exception as e:
            logger.debug(f"GPU metrics collection error: {e}")
    
    def _calculate_memory_pressure(self, memory) -> float:
        """Calculate memory pressure indicator (0-1)"""
        # Simple heuristic combining utilization and available memory
        util_pressure = memory.percent / 100.0
        available_gb = memory.available / (1024**3)
        
        # High pressure if less than 1GB available regardless of percentage
        if available_gb < 1.0:
            available_pressure = 1.0
        elif available_gb < 2.0:
            available_pressure = 0.7
        else:
            available_pressure = 0.0
        
        return max(util_pressure, available_pressure)
    
    async def _collect_ray_metrics(self):
        """Collect Ray cluster metrics"""
        try:
            # Get cluster state
            nodes = list_nodes()
            alive_nodes = sum(1 for node in nodes if node['alive'])
            
            self.ray_metrics['nodes_total'].set(len(nodes))
            self.ray_metrics['nodes_alive'].set(alive_nodes)
            
            # Actor metrics
            actors = list_actors()
            actor_states = defaultdict(int)
            for actor in actors:
                actor_states[actor['state']] += 1
            
            for state, count in actor_states.items():
                self.ray_metrics['actors_total'].labels(state=state).set(count)
            
            # Task metrics  
            tasks = list_tasks()
            task_states = defaultdict(int)
            for task in tasks:
                task_states[task['state']] += 1
            
            for state, count in task_states.items():
                self.ray_metrics['tasks_total'].labels(state=state).set(count)
            
            # Resource metrics
            cluster_resources = ray.cluster_resources()
            for resource, total_amount in cluster_resources.items():
                available = ray.available_resources().get(resource, 0)
                used = total_amount - available
                
                self.ray_metrics['cluster_resources'].labels(resource_type=resource, state='total').set(total_amount)
                self.ray_metrics['cluster_resources'].labels(resource_type=resource, state='used').set(used)
                self.ray_metrics['cluster_resources'].labels(resource_type=resource, state='available').set(available)
                
                # Track resource utilization
                if total_amount > 0:
                    utilization = used / total_amount
                    self.metric_history[f'ray_{resource}_utilization'].append(utilization)
            
        except Exception as e:
            logger.error(f"Ray metrics collection error: {e}")
    
    async def _collect_communication_metrics(self):
        """Collect communication metrics"""
        try:
            # Get communication metrics from Redis
            comm_metrics_key = "communication_metrics"
            metrics_data = self.redis_client.get(comm_metrics_key)
            
            if metrics_data:
                comm_metrics = json.loads(metrics_data)
                
                # Message throughput
                for protocol in ['zmq', 'ros', 'grpc']:
                    sent_rate = comm_metrics.get(f'{protocol}_sent_rate', 0)
                    recv_rate = comm_metrics.get(f'{protocol}_recv_rate', 0)
                    
                    self.communication_metrics['message_throughput'].labels(protocol=protocol, direction='sent').set(sent_rate)
                    self.communication_metrics['message_throughput'].labels(protocol=protocol, direction='received').set(recv_rate)
                
                # Latency metrics
                for msg_type in ['observation', 'action', 'reward']:
                    latency = comm_metrics.get(f'{msg_type}_latency_ms', 0)
                    if latency > 0:
                        self.communication_metrics['message_latency'].labels(protocol='zmq', message_type=msg_type).observe(latency)
                
                # Serialization metrics
                for serializer in ['msgpack', 'pickle', 'json']:
                    ser_time = comm_metrics.get(f'{serializer}_serialization_time_ms', 0)
                    if ser_time > 0:
                        self.communication_metrics['serialization_time'].labels(serializer=serializer).observe(ser_time)
                
                # Compression ratios
                for compressor in ['lz4', 'gzip', 'zstd']:
                    ratio = comm_metrics.get(f'{compressor}_compression_ratio', 1.0)
                    self.communication_metrics['compression_ratio'].labels(compressor=compressor).set(ratio)
            
        except Exception as e:
            logger.error(f"Communication metrics collection error: {e}")
    
    async def _collect_application_metrics(self):
        """Collect application-specific metrics"""
        try:
            # Environment metrics
            env_stats_key = "environment_pool_stats"
            env_data = self.redis_client.get(env_stats_key)
            
            if env_data:
                env_stats = json.loads(env_data)
                
                active_envs = env_stats.get('active_environments', 0)
                self.application_metrics['environments_active'].set(active_envs)
                self.metric_history['active_environments'].append(active_envs)
                
                # Data collection rate
                for env_type in ['gazebo', 'airsim', 'carla']:
                    collection_rate = env_stats.get(f'{env_type}_collection_rate', 0)
                    self.application_metrics['data_collection_rate'].labels(env_type=env_type).set(collection_rate)
            
            # Training convergence metrics
            convergence_key = "training_convergence"
            conv_data = self.redis_client.get(convergence_key)
            
            if conv_data:
                conv_metrics = json.loads(conv_data)
                
                for job_id, convergence_score in conv_metrics.items():
                    self.application_metrics['training_convergence'].labels(job_id=job_id).set(convergence_score)
            
        except Exception as e:
            logger.error(f"Application metrics collection error: {e}")
    
    async def _anomaly_detection_loop(self):
        """Anomaly detection using statistical methods"""
        while self._running:
            try:
                await asyncio.sleep(60.0)  # Check every minute
                
                # Check key metrics for anomalies
                anomaly_metrics = [
                    'episode_reward',
                    'samples_per_second', 
                    'memory_util',
                    'gpu_util',
                    'gpu_temp',
                    'active_environments'
                ]
                
                for base_metric in anomaly_metrics:
                    await self._detect_metric_anomalies(base_metric)
                
            except Exception as e:
                logger.error(f"Anomaly detection error: {e}")
                await asyncio.sleep(30.0)
    
    async def _detect_metric_anomalies(self, base_metric: str):
        """Detect anomalies in a specific metric family"""
        try:
            # Find all metrics matching the base name
            matching_metrics = [
                key for key in self.metric_history.keys()
                if key.startswith(base_metric)
            ]
            
            for metric_key in matching_metrics:
                history = list(self.metric_history[metric_key])
                
                if len(history) < 30:  # Need minimum history
                    continue
                
                # Statistical anomaly detection
                recent_values = history[-10:]  # Last 10 values
                historical_values = history[-100:-10]  # Previous 90 values
                
                if len(historical_values) < 20:
                    continue
                
                # Calculate statistical properties
                hist_mean = statistics.mean(historical_values)
                hist_std = statistics.stdev(historical_values)
                
                # Z-score based anomaly detection
                for value in recent_values:
                    if hist_std > 0:
                        z_score = abs(value - hist_mean) / hist_std
                        
                        if z_score > 3.0:  # 3-sigma rule
                            anomaly_score = min(z_score / 3.0, 2.0)  # Cap at 2.0
                            self.anomaly_scores[metric_key].append(anomaly_score)
                            
                            logger.warning(f"Anomaly detected in {metric_key}: "
                                         f"value={value:.3f}, z_score={z_score:.3f}")
                            
                            # Store anomaly in Redis for alerting
                            await self._store_anomaly_alert(metric_key, value, z_score, hist_mean, hist_std)
            
        except Exception as e:
            logger.error(f"Anomaly detection error for {base_metric}: {e}")
    
    async def _store_anomaly_alert(self, 
                                 metric_key: str,
                                 value: float,
                                 z_score: float,
                                 mean: float,
                                 std: float):
        """Store anomaly alert in Redis"""
        try:
            alert = {
                'metric': metric_key,
                'value': value,
                'z_score': z_score,
                'expected_mean': mean,
                'expected_std': std,
                'timestamp': time.time(),
                'severity': 'high' if z_score > 4.0 else 'medium'
            }
            
            alert_key = f"anomaly_alert:{metric_key}:{int(time.time())}"
            self.redis_client.setex(
                alert_key,
                3600,  # 1 hour expiry
                json.dumps(alert)
            )
            
            # Add to alerts list
            self.redis_client.lpush("anomaly_alerts", alert_key)
            self.redis_client.ltrim("anomaly_alerts", 0, 999)  # Keep last 1000
            
        except Exception as e:
            logger.error(f"Failed to store anomaly alert: {e}")
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current metrics snapshot"""
        snapshot = {}
        
        # Get latest values from history
        for metric_name, history in self.metric_history.items():
            if history:
                snapshot[metric_name] = {
                    'current': history[-1],
                    'mean': statistics.mean(history),
                    'std': statistics.stdev(history) if len(history) > 1 else 0,
                    'min': min(history),
                    'max': max(history),
                    'trend': self._calculate_trend(list(history))
                }
        
        return snapshot
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction"""
        if len(values) < 10:
            return "insufficient_data"
        
        recent = values[-10:]
        older = values[-20:-10] if len(values) >= 20 else values[:-10]
        
        recent_avg = statistics.mean(recent)
        older_avg = statistics.mean(older)
        
        if recent_avg > older_avg * 1.05:
            return "increasing"
        elif recent_avg < older_avg * 0.95:
            return "decreasing"
        else:
            return "stable"
    
    def get_anomalies(self, hours_back: int = 1) -> List[Dict[str, Any]]:
        """Get recent anomalies"""
        try:
            cutoff_time = time.time() - (hours_back * 3600)
            anomalies = []
            
            # Get alerts from Redis
            alert_keys = self.redis_client.lrange("anomaly_alerts", 0, -1)
            
            for key_bytes in alert_keys:
                key = key_bytes.decode('utf-8')
                alert_data = self.redis_client.get(key)
                
                if alert_data:
                    alert = json.loads(alert_data)
                    if alert['timestamp'] >= cutoff_time:
                        anomalies.append(alert)
            
            # Sort by timestamp (newest first)
            anomalies.sort(key=lambda x: x['timestamp'], reverse=True)
            return anomalies
            
        except Exception as e:
            logger.error(f"Failed to get anomalies: {e}")
            return []


class AutoTuner:
    """Automatic hyperparameter and system tuning"""
    
    def __init__(self, 
                 metrics_collector: AdvancedMetricsCollector,
                 redis_connection: Optional[redis.Redis] = None):
        
        self.metrics_collector = metrics_collector
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        
        # Tuning rules and actions
        self.tuning_rules = []
        self.tuning_history = deque(maxlen=1000)
        
        # Performance baselines
        self.baselines = {}
        
        # Tuning state
        self._running = False
        self._tuning_task = None
        
        self._setup_default_tuning_rules()
    
    def _setup_default_tuning_rules(self):
        """Setup default tuning rules"""
        
        # Learning rate adjustment based on training loss
        self.tuning_rules.append({
            'name': 'adaptive_learning_rate',
            'condition': lambda metrics: self._check_learning_rate_condition(metrics),
            'action': self._adjust_learning_rate,
            'cooldown': 300.0,  # 5 minutes
            'description': 'Adjust learning rate based on training progress'
        })
        
        # Batch size adjustment based on GPU utilization
        self.tuning_rules.append({
            'name': 'adaptive_batch_size',
            'condition': lambda metrics: self._check_batch_size_condition(metrics),
            'action': self._adjust_batch_size,
            'cooldown': 600.0,  # 10 minutes
            'description': 'Adjust batch size based on GPU utilization'
        })
        
        # Environment scaling based on data collection rate
        self.tuning_rules.append({
            'name': 'adaptive_env_scaling',
            'condition': lambda metrics: self._check_env_scaling_condition(metrics),
            'action': self._adjust_environment_count,
            'cooldown': 180.0,  # 3 minutes
            'description': 'Scale environment count based on data collection needs'
        })
        
        # Memory optimization
        self.tuning_rules.append({
            'name': 'memory_optimization',
            'condition': lambda metrics: self._check_memory_condition(metrics),
            'action': self._optimize_memory_usage,
            'cooldown': 120.0,  # 2 minutes
            'description': 'Optimize memory usage when pressure is high'
        })
    
    def start_autotuning(self):
        """Start automatic tuning"""
        if self._running:
            return
        
        self._running = True
        
        # Start tuning loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        self._tuning_task = loop.create_task(self._tuning_loop())
        
        # Start event loop in background
        self._tuning_thread = threading.Thread(
            target=lambda: loop.run_forever(),
            daemon=True
        )
        self._tuning_thread.start()
        
        logger.info("Auto-tuning started")
    
    def stop_autotuning(self):
        """Stop automatic tuning"""
        self._running = False
        
        if self._tuning_task:
            self._tuning_task.cancel()
    
    async def _tuning_loop(self):
        """Main auto-tuning loop"""
        while self._running:
            try:
                # Get current metrics
                current_metrics = self.metrics_collector.get_current_metrics()
                
                # Check each tuning rule
                for rule in self.tuning_rules:
                    # Check cooldown
                    last_action = self._get_last_action_time(rule['name'])
                    if time.time() - last_action < rule['cooldown']:
                        continue
                    
                    # Check condition
                    try:
                        if rule['condition'](current_metrics):
                            # Execute action
                            success = await rule['action'](current_metrics)
                            
                            if success:
                                # Record action
                                self._record_tuning_action(rule['name'], current_metrics)
                                logger.info(f"Auto-tuning action executed: {rule['name']}")
                    
                    except Exception as e:
                        logger.error(f"Tuning rule {rule['name']} failed: {e}")
                
                await asyncio.sleep(30.0)  # Check every 30 seconds
                
            except Exception as e:
                logger.error(f"Auto-tuning loop error: {e}")
                await asyncio.sleep(10.0)
    
    def _check_learning_rate_condition(self, metrics: Dict[str, Any]) -> bool:
        """Check if learning rate should be adjusted"""
        # Look for training jobs with stagnant loss
        for metric_name, data in metrics.items():
            if 'training_loss' in metric_name and 'trend' in data:
                if data['trend'] == 'stable' and data['current'] > 0.1:
                    return True
        return False
    
    async def _adjust_learning_rate(self, metrics: Dict[str, Any]) -> bool:
        """Adjust learning rate for training jobs"""
        try:
            # Get active training jobs
            active_jobs = self.redis_client.smembers('active_training_jobs')
            
            for job_id_bytes in active_jobs:
                job_id = job_id_bytes.decode('utf-8')
                
                # Get current learning rate
                config_key = f"training_config:{job_id}"
                config_data = self.redis_client.get(config_key)
                
                if config_data:
                    config = json.loads(config_data)
                    current_lr = config.get('lr', 3e-4)
                    
                    # Adjust based on loss trend
                    metric_key = f'training_loss_{job_id}'
                    if metric_key in metrics:
                        trend = metrics[metric_key].get('trend', 'stable')
                        
                        if trend == 'stable':
                            # Reduce learning rate to escape plateau
                            new_lr = current_lr * 0.5
                            logger.info(f"Reducing learning rate for {job_id}: {current_lr} -> {new_lr}")
                        elif trend == 'increasing':
                            # Increase learning rate if loss is decreasing
                            new_lr = min(current_lr * 1.1, 1e-2)
                            logger.info(f"Increasing learning rate for {job_id}: {current_lr} -> {new_lr}")
                        else:
                            continue
                        
                        # Update configuration
                        config['lr'] = new_lr
                        self.redis_client.set(config_key, json.dumps(config))
                        
                        # Signal training process to update
                        self.redis_client.publish(f'config_update:{job_id}', json.dumps({'lr': new_lr}))
            
            return True
            
        except Exception as e:
            logger.error(f"Learning rate adjustment failed: {e}")
            return False
    
    def _check_batch_size_condition(self, metrics: Dict[str, Any]) -> bool:
        """Check if batch size should be adjusted"""
        # Check GPU utilization
        for metric_name, data in metrics.items():
            if 'gpu_util' in metric_name:
                if data['current'] < 50.0:  # Low GPU utilization
                    return True
                elif data['current'] > 95.0:  # Very high utilization
                    return True
        return False
    
    async def _adjust_batch_size(self, metrics: Dict[str, Any]) -> bool:
        """Adjust batch size based on GPU utilization"""
        try:
            # Get average GPU utilization
            gpu_utils = [data['current'] for name, data in metrics.items() if 'gpu_util' in name]
            
            if not gpu_utils:
                return False
            
            avg_gpu_util = statistics.mean(gpu_utils)
            
            active_jobs = self.redis_client.smembers('active_training_jobs')
            
            for job_id_bytes in active_jobs:
                job_id = job_id_bytes.decode('utf-8')
                
                config_key = f"training_config:{job_id}"
                config_data = self.redis_client.get(config_key)
                
                if config_data:
                    config = json.loads(config_data)
                    current_batch_size = config.get('train_batch_size', 4096)
                    
                    if avg_gpu_util < 50.0:
                        # Increase batch size to better utilize GPU
                        new_batch_size = min(current_batch_size * 2, 65536)
                        action = "increase"
                    elif avg_gpu_util > 95.0:
                        # Decrease batch size to prevent OOM
                        new_batch_size = max(current_batch_size // 2, 512)
                        action = "decrease"
                    else:
                        continue
                    
                    logger.info(f"Batch size adjustment for {job_id}: {current_batch_size} -> {new_batch_size} ({action})")
                    
                    # Update configuration
                    config['train_batch_size'] = new_batch_size
                    self.redis_client.set(config_key, json.dumps(config))
                    
                    # Signal training process
                    self.redis_client.publish(f'config_update:{job_id}', json.dumps({'train_batch_size': new_batch_size}))
            
            return True
            
        except Exception as e:
            logger.error(f"Batch size adjustment failed: {e}")
            return False
    
    def _check_env_scaling_condition(self, metrics: Dict[str, Any]) -> bool:
        """Check if environment count should be adjusted"""
        # Check data collection rate vs training consumption rate
        if 'active_environments' in metrics:
            active_envs = metrics['active_environments']['current']
            
            # Check if we need more environments (low data collection rate)
            for name, data in metrics.items():
                if 'samples_per_second' in name:
                    if data['current'] < 100 and active_envs < 32:  # Need more data
                        return True
                    elif data['current'] > 1000 and active_envs > 4:  # Too much data
                        return True
        
        return False
    
    async def _adjust_environment_count(self, metrics: Dict[str, Any]) -> bool:
        """Adjust number of simulation environments"""
        try:
            current_envs = metrics.get('active_environments', {}).get('current', 8)
            
            # Get training data consumption rate
            training_rate = 0
            for name, data in metrics.items():
                if 'samples_per_second' in name:
                    training_rate = max(training_rate, data['current'])
            
            if training_rate < 100 and current_envs < 32:
                # Scale up environments
                target_envs = min(current_envs + 4, 32)
                action = "scale_up"
            elif training_rate > 1000 and current_envs > 4:
                # Scale down environments  
                target_envs = max(current_envs - 2, 4)
                action = "scale_down"
            else:
                return False
            
            # Send scaling command
            scaling_command = {
                'action': action,
                'target_count': target_envs,
                'current_count': current_envs,
                'reason': f'training_rate_{training_rate:.1f}'
            }
            
            self.redis_client.publish('environment_scaling', json.dumps(scaling_command))
            
            logger.info(f"Environment scaling: {current_envs} -> {target_envs} ({action})")
            return True
            
        except Exception as e:
            logger.error(f"Environment scaling failed: {e}")
            return False
    
    def _check_memory_condition(self, metrics: Dict[str, Any]) -> bool:
        """Check if memory optimization is needed"""
        for name, data in metrics.items():
            if 'memory_util' in name and data['current'] > 85.0:
                return True
        return False
    
    async def _optimize_memory_usage(self, metrics: Dict[str, Any]) -> bool:
        """Optimize memory usage"""
        try:
            # Trigger garbage collection
            optimization_commands = {
                'gc_collect': True,
                'ray_object_cleanup': True,
                'reduce_buffer_sizes': True
            }
            
            self.redis_client.publish('memory_optimization', json.dumps(optimization_commands))
            
            logger.info("Memory optimization triggered")
            return True
            
        except Exception as e:
            logger.error(f"Memory optimization failed: {e}")
            return False
    
    def _get_last_action_time(self, rule_name: str) -> float:
        """Get timestamp of last action for a rule"""
        for record in reversed(self.tuning_history):
            if record['rule'] == rule_name:
                return record['timestamp']
        return 0.0
    
    def _record_tuning_action(self, rule_name: str, metrics: Dict[str, Any]):
        """Record a tuning action"""
        record = {
            'rule': rule_name,
            'timestamp': time.time(),
            'metrics_snapshot': {k: v.get('current', 0) for k, v in metrics.items()}
        }
        
        self.tuning_history.append(record)
        
        # Store in Redis
        history_key = f"tuning_history:{rule_name}:{int(time.time())}"
        self.redis_client.setex(history_key, 86400, json.dumps(record))  # 24 hours


# Main monitoring and auto-tuning system
class MonitoringSystem:
    """Complete monitoring and auto-tuning system"""
    
    def __init__(self, redis_connection: Optional[redis.Redis] = None):
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        
        # Initialize components
        self.metrics_collector = AdvancedMetricsCollector(redis_connection=self.redis_client)
        self.autotuner = AutoTuner(self.metrics_collector, redis_connection=self.redis_client)
        
        # Alerting (placeholder for integration with external systems)
        self.alert_handlers = []
    
    def start(self):
        """Start the complete monitoring system"""
        self.metrics_collector.start_collection()
        self.autotuner.start_autotuning()
        
        logger.info("Monitoring and auto-tuning system started")
    
    def stop(self):
        """Stop the monitoring system"""
        self.metrics_collector.stop_collection()
        self.autotuner.stop_autotuning()
        
        logger.info("Monitoring and auto-tuning system stopped")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get complete system status"""
        return {
            'metrics': self.metrics_collector.get_current_metrics(),
            'anomalies': self.metrics_collector.get_anomalies(hours_back=1),
            'tuning_history': list(self.autotuner.tuning_history)[-10:],  # Last 10 actions
            'system_health': self._assess_system_health()
        }
    
    def _assess_system_health(self) -> Dict[str, Any]:
        """Assess overall system health"""
        metrics = self.metrics_collector.get_current_metrics()
        anomalies = self.metrics_collector.get_anomalies(hours_back=1)
        
        # Simple health scoring
        health_score = 100.0
        
        # Deduct for high resource usage
        for name, data in metrics.items():
            if 'memory_util' in name and data['current'] > 90:
                health_score -= 10
            elif 'gpu_temp' in name and data['current'] > 85:
                health_score -= 5
        
        # Deduct for anomalies
        health_score -= len(anomalies) * 2
        
        health_score = max(0, health_score)
        
        if health_score >= 90:
            status = "excellent"
        elif health_score >= 70:
            status = "good"
        elif health_score >= 50:
            status = "fair"
        else:
            status = "poor"
        
        return {
            'health_score': health_score,
            'status': status,
            'active_alerts': len(anomalies),
            'last_updated': time.time()
        }


# Example usage
async def test_monitoring_system():
    """Test the monitoring and auto-tuning system"""
    
    # Initialize monitoring system
    monitoring = MonitoringSystem()
    monitoring.start()
    
    # Let it run for a bit
    await asyncio.sleep(60)
    
    # Get system status
    status = monitoring.get_system_status()
    print(f"System status: {json.dumps(status, indent=2, default=str)}")
    
    # Stop monitoring
    monitoring.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_monitoring_system())