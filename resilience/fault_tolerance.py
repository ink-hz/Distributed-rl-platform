#!/usr/bin/env python3

import asyncio
import logging
import time
import json
import pickle
from typing import Dict, List, Any, Optional, Tuple, Callable, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from collections import deque, defaultdict
import threading
import uuid
import hashlib

import ray
from ray.util.state import list_nodes, list_actors, list_tasks
import redis
import kubernetes
from kubernetes import client, config, watch
import requests
import socket

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FailureType(Enum):
    NODE_FAILURE = "node_failure"
    PROCESS_CRASH = "process_crash"
    NETWORK_PARTITION = "network_partition"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    STORAGE_FAILURE = "storage_failure"
    TRAINING_STALL = "training_stall"
    DATA_CORRUPTION = "data_corruption"
    SERVICE_UNAVAILABLE = "service_unavailable"


class RecoveryStrategy(Enum):
    RESTART = "restart"
    MIGRATE = "migrate"
    SCALE = "scale"
    ROLLBACK = "rollback"
    CHECKPOINT_RESTORE = "checkpoint_restore"
    GRACEFUL_DEGRADATION = "graceful_degradation"


@dataclass
class FailureEvent:
    failure_id: str
    failure_type: FailureType
    component: str
    node_id: Optional[str]
    timestamp: float
    severity: str  # "low", "medium", "high", "critical"
    description: str
    affected_resources: List[str] = field(default_factory=list)
    recovery_actions: List[str] = field(default_factory=list)
    resolved: bool = False
    resolution_time: Optional[float] = None


@dataclass
class CheckpointMetadata:
    checkpoint_id: str
    training_job_id: str
    iteration: int
    episode_reward: float
    timestamp: float
    file_path: str
    file_size: int
    checksum: str
    model_state_size: int
    optimizer_state_size: int


@dataclass
class HealthCheckConfig:
    component: str
    check_interval: float
    timeout: float
    retries: int
    health_check_func: Callable[[], bool]
    recovery_func: Optional[Callable[[], bool]] = None


class DistributedCheckpointManager:
    """Distributed checkpoint management with redundancy"""
    
    def __init__(self, 
                 storage_backends: List[str],
                 replication_factor: int = 3,
                 redis_connection: Optional[redis.Redis] = None):
        
        self.storage_backends = storage_backends
        self.replication_factor = replication_factor
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        
        # Checkpoint tracking
        self.active_checkpoints = {}  # job_id -> List[CheckpointMetadata]
        self.checkpoint_locks = defaultdict(threading.Lock)
        
        # Storage health
        self.backend_health = {backend: True for backend in storage_backends}
        
        self._setup_storage_backends()
    
    def _setup_storage_backends(self):
        """Setup and validate storage backends"""
        for backend in self.storage_backends:
            try:
                if backend.startswith('s3://'):
                    self._validate_s3_backend(backend)
                elif backend.startswith('/'):
                    self._validate_local_backend(backend)
                elif backend.startswith('nfs://'):
                    self._validate_nfs_backend(backend)
                
                logger.info(f"Storage backend validated: {backend}")
                
            except Exception as e:
                logger.error(f"Storage backend validation failed for {backend}: {e}")
                self.backend_health[backend] = False
    
    def _validate_s3_backend(self, backend: str):
        """Validate S3 storage backend"""
        # Implementation would check S3 connectivity and permissions
        pass
    
    def _validate_local_backend(self, backend: str):
        """Validate local filesystem backend"""
        import os
        if not os.path.exists(backend):
            os.makedirs(backend, exist_ok=True)
    
    def _validate_nfs_backend(self, backend: str):
        """Validate NFS storage backend"""
        # Implementation would check NFS mount availability
        pass
    
    def save_checkpoint(self, 
                       job_id: str,
                       checkpoint_data: Dict[str, Any],
                       metadata: Dict[str, Any]) -> CheckpointMetadata:
        """Save checkpoint with replication"""
        
        checkpoint_id = f"{job_id}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        
        with self.checkpoint_locks[job_id]:
            try:
                # Serialize checkpoint data
                serialized_data = pickle.dumps(checkpoint_data)
                checksum = hashlib.sha256(serialized_data).hexdigest()
                
                # Create checkpoint metadata
                checkpoint_meta = CheckpointMetadata(
                    checkpoint_id=checkpoint_id,
                    training_job_id=job_id,
                    iteration=metadata.get('iteration', 0),
                    episode_reward=metadata.get('episode_reward', 0.0),
                    timestamp=time.time(),
                    file_path=f"{checkpoint_id}.pkl",
                    file_size=len(serialized_data),
                    checksum=checksum,
                    model_state_size=len(pickle.dumps(checkpoint_data.get('model_state', {}))),
                    optimizer_state_size=len(pickle.dumps(checkpoint_data.get('optimizer_state', {})))
                )
                
                # Replicate across multiple backends
                successful_saves = 0
                save_locations = []
                
                healthy_backends = [b for b in self.storage_backends if self.backend_health[b]]
                
                for backend in healthy_backends[:self.replication_factor]:
                    try:
                        location = self._save_to_backend(backend, checkpoint_meta.file_path, serialized_data)
                        save_locations.append(location)
                        successful_saves += 1
                        
                    except Exception as e:
                        logger.error(f"Failed to save checkpoint to {backend}: {e}")
                        self.backend_health[backend] = False
                
                if successful_saves == 0:
                    raise RuntimeError("Failed to save checkpoint to any storage backend")
                
                # Store metadata in Redis
                self._store_checkpoint_metadata(checkpoint_meta, save_locations)
                
                # Update active checkpoints
                if job_id not in self.active_checkpoints:
                    self.active_checkpoints[job_id] = []
                
                self.active_checkpoints[job_id].append(checkpoint_meta)
                
                # Keep only recent checkpoints (configurable)
                max_checkpoints = 10
                if len(self.active_checkpoints[job_id]) > max_checkpoints:
                    old_checkpoint = self.active_checkpoints[job_id].pop(0)
                    self._cleanup_checkpoint(old_checkpoint)
                
                logger.info(f"Checkpoint saved: {checkpoint_id} to {successful_saves} locations")
                
                return checkpoint_meta
                
            except Exception as e:
                logger.error(f"Checkpoint save failed for {job_id}: {e}")
                raise
    
    def _save_to_backend(self, backend: str, file_path: str, data: bytes) -> str:
        """Save data to specific storage backend"""
        
        if backend.startswith('/'):
            # Local filesystem
            import os
            full_path = os.path.join(backend, file_path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            
            with open(full_path, 'wb') as f:
                f.write(data)
            
            return full_path
        
        elif backend.startswith('s3://'):
            # S3 storage (placeholder)
            # Implementation would use boto3
            return f"{backend}/{file_path}"
        
        elif backend.startswith('nfs://'):
            # NFS storage
            nfs_path = backend.replace('nfs://', '/mnt/nfs/')
            full_path = f"{nfs_path}/{file_path}"
            
            with open(full_path, 'wb') as f:
                f.write(data)
            
            return full_path
        
        else:
            raise ValueError(f"Unsupported storage backend: {backend}")
    
    def _store_checkpoint_metadata(self, metadata: CheckpointMetadata, locations: List[str]):
        """Store checkpoint metadata in Redis"""
        
        metadata_dict = {
            'checkpoint_id': metadata.checkpoint_id,
            'training_job_id': metadata.training_job_id,
            'iteration': metadata.iteration,
            'episode_reward': metadata.episode_reward,
            'timestamp': metadata.timestamp,
            'file_path': metadata.file_path,
            'file_size': metadata.file_size,
            'checksum': metadata.checksum,
            'model_state_size': metadata.model_state_size,
            'optimizer_state_size': metadata.optimizer_state_size,
            'storage_locations': locations
        }
        
        # Store in Redis with expiration
        checkpoint_key = f"checkpoint_metadata:{metadata.checkpoint_id}"
        self.redis_client.setex(
            checkpoint_key,
            86400 * 7,  # 7 days
            json.dumps(metadata_dict)
        )
        
        # Add to job's checkpoint list
        job_checkpoints_key = f"job_checkpoints:{metadata.training_job_id}"
        self.redis_client.lpush(job_checkpoints_key, metadata.checkpoint_id)
        self.redis_client.ltrim(job_checkpoints_key, 0, 99)  # Keep last 100
        self.redis_client.expire(job_checkpoints_key, 86400 * 7)
    
    def load_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        """Load checkpoint with fallback across storage backends"""
        
        try:
            # Get checkpoint metadata
            checkpoint_key = f"checkpoint_metadata:{checkpoint_id}"
            metadata_json = self.redis_client.get(checkpoint_key)
            
            if not metadata_json:
                logger.error(f"Checkpoint metadata not found: {checkpoint_id}")
                return None
            
            metadata = json.loads(metadata_json)
            storage_locations = metadata['storage_locations']
            expected_checksum = metadata['checksum']
            
            # Try to load from each location until successful
            for location in storage_locations:
                try:
                    data = self._load_from_location(location)
                    
                    # Verify checksum
                    actual_checksum = hashlib.sha256(data).hexdigest()
                    if actual_checksum != expected_checksum:
                        logger.warning(f"Checksum mismatch for {location}")
                        continue
                    
                    # Deserialize and return
                    checkpoint_data = pickle.loads(data)
                    logger.info(f"Checkpoint loaded from {location}")
                    
                    return checkpoint_data
                    
                except Exception as e:
                    logger.warning(f"Failed to load checkpoint from {location}: {e}")
                    continue
            
            logger.error(f"Failed to load checkpoint from all locations: {checkpoint_id}")
            return None
            
        except Exception as e:
            logger.error(f"Checkpoint load error: {e}")
            return None
    
    def _load_from_location(self, location: str) -> bytes:
        """Load data from storage location"""
        
        if location.startswith('/'):
            # Local filesystem
            with open(location, 'rb') as f:
                return f.read()
        
        elif location.startswith('s3://'):
            # S3 storage (placeholder)
            raise NotImplementedError("S3 loading not implemented")
        
        elif location.startswith('/mnt/nfs/'):
            # NFS storage
            with open(location, 'rb') as f:
                return f.read()
        
        else:
            raise ValueError(f"Unsupported storage location: {location}")
    
    def get_latest_checkpoint(self, job_id: str) -> Optional[CheckpointMetadata]:
        """Get latest checkpoint for a training job"""
        
        if job_id in self.active_checkpoints and self.active_checkpoints[job_id]:
            return self.active_checkpoints[job_id][-1]
        
        # Fallback to Redis
        job_checkpoints_key = f"job_checkpoints:{job_id}"
        checkpoint_ids = self.redis_client.lrange(job_checkpoints_key, 0, 0)  # Get latest
        
        if checkpoint_ids:
            checkpoint_id = checkpoint_ids[0].decode('utf-8')
            checkpoint_key = f"checkpoint_metadata:{checkpoint_id}"
            metadata_json = self.redis_client.get(checkpoint_key)
            
            if metadata_json:
                metadata_dict = json.loads(metadata_json)
                return CheckpointMetadata(**metadata_dict)
        
        return None
    
    def _cleanup_checkpoint(self, metadata: CheckpointMetadata):
        """Clean up old checkpoint files"""
        try:
            # Remove from Redis
            checkpoint_key = f"checkpoint_metadata:{metadata.checkpoint_id}"
            self.redis_client.delete(checkpoint_key)
            
            # Remove from storage backends (implementation depends on backend)
            logger.info(f"Cleaned up checkpoint: {metadata.checkpoint_id}")
            
        except Exception as e:
            logger.error(f"Checkpoint cleanup failed: {e}")


class HealthMonitor:
    """Comprehensive health monitoring with failure detection"""
    
    def __init__(self, 
                 check_interval: float = 30.0,
                 redis_connection: Optional[redis.Redis] = None):
        
        self.check_interval = check_interval
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        
        # Health check configurations
        self.health_checks = {}
        self.health_status = defaultdict(bool)
        self.failure_history = deque(maxlen=1000)
        
        # Kubernetes client
        try:
            config.load_incluster_config()
        except:
            config.load_kube_config()
        self.k8s_client = client.CoreV1Api()
        
        # Background monitoring
        self._running = False
        self._monitor_task = None
        
        self._setup_default_health_checks()
    
    def _setup_default_health_checks(self):
        """Setup default health checks"""
        
        # Ray cluster health
        self.add_health_check(HealthCheckConfig(
            component="ray_cluster",
            check_interval=30.0,
            timeout=10.0,
            retries=3,
            health_check_func=self._check_ray_cluster_health,
            recovery_func=self._recover_ray_cluster
        ))
        
        # Redis connectivity
        self.add_health_check(HealthCheckConfig(
            component="redis",
            check_interval=20.0,
            timeout=5.0,
            retries=3,
            health_check_func=self._check_redis_health,
            recovery_func=self._recover_redis
        ))
        
        # Training job health
        self.add_health_check(HealthCheckConfig(
            component="training_jobs",
            check_interval=60.0,
            timeout=15.0,
            retries=2,
            health_check_func=self._check_training_jobs_health,
            recovery_func=self._recover_training_jobs
        ))
        
        # Environment health
        self.add_health_check(HealthCheckConfig(
            component="simulation_environments",
            check_interval=45.0,
            timeout=10.0,
            retries=2,
            health_check_func=self._check_environments_health,
            recovery_func=self._recover_environments
        ))
        
        # Network connectivity
        self.add_health_check(HealthCheckConfig(
            component="network",
            check_interval=20.0,
            timeout=5.0,
            retries=3,
            health_check_func=self._check_network_health
        ))
    
    def add_health_check(self, config: HealthCheckConfig):
        """Add a health check configuration"""
        self.health_checks[config.component] = config
        self.health_status[config.component] = True
    
    def start_monitoring(self):
        """Start health monitoring"""
        if self._running:
            return
        
        self._running = True
        
        # Start monitoring loop
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        self._monitor_task = loop.create_task(self._monitoring_loop())
        
        # Start event loop in background
        self._monitor_thread = threading.Thread(
            target=lambda: loop.run_forever(),
            daemon=True
        )
        self._monitor_thread.start()
        
        logger.info("Health monitoring started")
    
    def stop_monitoring(self):
        """Stop health monitoring"""
        self._running = False
        
        if self._monitor_task:
            self._monitor_task.cancel()
    
    async def _monitoring_loop(self):
        """Main health monitoring loop"""
        last_check_times = defaultdict(float)
        
        while self._running:
            try:
                current_time = time.time()
                
                # Check each component based on its interval
                for component, config in self.health_checks.items():
                    if current_time - last_check_times[component] >= config.check_interval:
                        
                        # Perform health check
                        is_healthy = await self._perform_health_check(config)
                        
                        # Update status
                        was_healthy = self.health_status[component]
                        self.health_status[component] = is_healthy
                        
                        # Handle status changes
                        if was_healthy and not is_healthy:
                            await self._handle_failure(component, config)
                        elif not was_healthy and is_healthy:
                            await self._handle_recovery(component)
                        
                        last_check_times[component] = current_time
                
                await asyncio.sleep(5.0)  # Check every 5 seconds
                
            except Exception as e:
                logger.error(f"Health monitoring error: {e}")
                await asyncio.sleep(10.0)
    
    async def _perform_health_check(self, config: HealthCheckConfig) -> bool:
        """Perform a single health check with retries"""
        
        for attempt in range(config.retries + 1):
            try:
                # Run health check with timeout
                result = await asyncio.wait_for(
                    asyncio.create_task(
                        asyncio.to_thread(config.health_check_func)
                    ),
                    timeout=config.timeout
                )
                
                if result:
                    return True
                
            except asyncio.TimeoutError:
                logger.warning(f"Health check timeout for {config.component} (attempt {attempt + 1})")
            except Exception as e:
                logger.warning(f"Health check error for {config.component}: {e} (attempt {attempt + 1})")
            
            if attempt < config.retries:
                await asyncio.sleep(2.0)  # Wait before retry
        
        return False
    
    async def _handle_failure(self, component: str, config: HealthCheckConfig):
        """Handle component failure"""
        
        failure_event = FailureEvent(
            failure_id=f"{component}_{uuid.uuid4().hex[:8]}",
            failure_type=self._determine_failure_type(component),
            component=component,
            node_id=None,
            timestamp=time.time(),
            severity=self._determine_severity(component),
            description=f"{component} health check failed",
            affected_resources=[component]
        )
        
        self.failure_history.append(failure_event)
        
        logger.error(f"Component failure detected: {component}")
        
        # Store failure event in Redis
        failure_key = f"failure_event:{failure_event.failure_id}"
        self.redis_client.setex(
            failure_key,
            3600,  # 1 hour
            json.dumps({
                'failure_id': failure_event.failure_id,
                'failure_type': failure_event.failure_type.value,
                'component': failure_event.component,
                'timestamp': failure_event.timestamp,
                'severity': failure_event.severity,
                'description': failure_event.description
            })
        )
        
        # Add to failures list
        self.redis_client.lpush("active_failures", failure_event.failure_id)
        self.redis_client.ltrim("active_failures", 0, 99)  # Keep last 100
        
        # Attempt recovery if configured
        if config.recovery_func:
            try:
                logger.info(f"Attempting recovery for {component}")
                
                recovery_success = await asyncio.to_thread(config.recovery_func)
                
                if recovery_success:
                    failure_event.recovery_actions.append("automatic_recovery_successful")
                    logger.info(f"Automatic recovery successful for {component}")
                else:
                    failure_event.recovery_actions.append("automatic_recovery_failed")
                    logger.error(f"Automatic recovery failed for {component}")
                
            except Exception as e:
                logger.error(f"Recovery attempt failed for {component}: {e}")
                failure_event.recovery_actions.append(f"recovery_exception_{str(e)[:100]}")
    
    async def _handle_recovery(self, component: str):
        """Handle component recovery"""
        
        logger.info(f"Component recovery detected: {component}")
        
        # Mark recent failures as resolved
        for failure in reversed(self.failure_history):
            if failure.component == component and not failure.resolved:
                failure.resolved = True
                failure.resolution_time = time.time()
                
                # Update Redis
                failure_key = f"failure_event:{failure.failure_id}"
                failure_data = self.redis_client.get(failure_key)
                if failure_data:
                    failure_dict = json.loads(failure_data)
                    failure_dict['resolved'] = True
                    failure_dict['resolution_time'] = failure.resolution_time
                    self.redis_client.setex(failure_key, 3600, json.dumps(failure_dict))
                
                break
    
    def _determine_failure_type(self, component: str) -> FailureType:
        """Determine failure type based on component"""
        mapping = {
            'ray_cluster': FailureType.NODE_FAILURE,
            'redis': FailureType.SERVICE_UNAVAILABLE,
            'training_jobs': FailureType.PROCESS_CRASH,
            'simulation_environments': FailureType.PROCESS_CRASH,
            'network': FailureType.NETWORK_PARTITION
        }
        
        return mapping.get(component, FailureType.SERVICE_UNAVAILABLE)
    
    def _determine_severity(self, component: str) -> str:
        """Determine failure severity based on component"""
        critical_components = ['ray_cluster', 'redis']
        
        if component in critical_components:
            return "critical"
        else:
            return "high"
    
    # Health check implementations
    def _check_ray_cluster_health(self) -> bool:
        """Check Ray cluster health"""
        try:
            nodes = list_nodes()
            alive_nodes = sum(1 for node in nodes if node['alive'])
            
            return alive_nodes > 0
            
        except Exception as e:
            logger.debug(f"Ray cluster health check failed: {e}")
            return False
    
    def _recover_ray_cluster(self) -> bool:
        """Attempt to recover Ray cluster"""
        try:
            # Try to reinitialize Ray connection
            ray.shutdown()
            time.sleep(2)
            
            ray_address = "ray://ray-head-service:10001"
            ray.init(address=ray_address, ignore_reinit_error=True)
            
            # Verify connection
            nodes = list_nodes()
            return len(nodes) > 0
            
        except Exception as e:
            logger.error(f"Ray cluster recovery failed: {e}")
            return False
    
    def _check_redis_health(self) -> bool:
        """Check Redis connectivity"""
        try:
            self.redis_client.ping()
            return True
        except Exception as e:
            logger.debug(f"Redis health check failed: {e}")
            return False
    
    def _recover_redis(self) -> bool:
        """Attempt to recover Redis connection"""
        try:
            # Create new Redis connection
            self.redis_client = redis.Redis(host='redis-service', port=6379, db=0)
            self.redis_client.ping()
            return True
        except Exception as e:
            logger.error(f"Redis recovery failed: {e}")
            return False
    
    def _check_training_jobs_health(self) -> bool:
        """Check training jobs health"""
        try:
            active_jobs = self.redis_client.smembers('active_training_jobs')
            
            if not active_jobs:
                return True  # No jobs is not a failure
            
            healthy_jobs = 0
            for job_id_bytes in active_jobs:
                job_id = job_id_bytes.decode('utf-8')
                
                # Check last heartbeat
                heartbeat_key = f"training_heartbeat:{job_id}"
                last_heartbeat = self.redis_client.get(heartbeat_key)
                
                if last_heartbeat:
                    last_time = float(last_heartbeat)
                    if time.time() - last_time < 300:  # 5 minutes
                        healthy_jobs += 1
            
            return healthy_jobs == len(active_jobs)
            
        except Exception as e:
            logger.debug(f"Training jobs health check failed: {e}")
            return False
    
    def _recover_training_jobs(self) -> bool:
        """Attempt to recover failed training jobs"""
        try:
            # Implementation would restart failed training jobs
            # This is a placeholder
            logger.info("Training jobs recovery triggered")
            return True
        except Exception as e:
            logger.error(f"Training jobs recovery failed: {e}")
            return False
    
    def _check_environments_health(self) -> bool:
        """Check simulation environments health"""
        try:
            env_stats_key = "environment_pool_stats"
            env_data = self.redis_client.get(env_stats_key)
            
            if not env_data:
                return False
            
            env_stats = json.loads(env_data)
            active_envs = env_stats.get('active_environments', 0)
            failed_envs = env_stats.get('failed_environments', 0)
            
            # Consider healthy if less than 20% of environments have failed
            total_envs = active_envs + failed_envs
            if total_envs == 0:
                return True
            
            failure_rate = failed_envs / total_envs
            return failure_rate < 0.2
            
        except Exception as e:
            logger.debug(f"Environments health check failed: {e}")
            return False
    
    def _recover_environments(self) -> bool:
        """Attempt to recover failed environments"""
        try:
            # Send recovery command to environment manager
            recovery_command = {
                'action': 'recover_failed_environments',
                'timestamp': time.time()
            }
            
            self.redis_client.publish('environment_recovery', json.dumps(recovery_command))
            return True
            
        except Exception as e:
            logger.error(f"Environment recovery failed: {e}")
            return False
    
    def _check_network_health(self) -> bool:
        """Check network connectivity"""
        try:
            # Test connectivity to key services
            services = [
                ('ray-head-service', 8265),
                ('redis-service', 6379),
                ('prometheus-service', 9090)
            ]
            
            for service, port in services:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2.0)
                
                try:
                    result = sock.connect_ex((service, port))
                    if result != 0:
                        return False
                finally:
                    sock.close()
            
            return True
            
        except Exception as e:
            logger.debug(f"Network health check failed: {e}")
            return False
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get overall health summary"""
        
        healthy_components = sum(1 for status in self.health_status.values() if status)
        total_components = len(self.health_status)
        
        recent_failures = [
            f for f in self.failure_history
            if time.time() - f.timestamp <= 3600 and not f.resolved  # Last hour, unresolved
        ]
        
        return {
            'overall_health': healthy_components / max(total_components, 1),
            'healthy_components': healthy_components,
            'total_components': total_components,
            'component_status': dict(self.health_status),
            'active_failures': len(recent_failures),
            'recent_failures': [
                {
                    'failure_id': f.failure_id,
                    'component': f.component,
                    'failure_type': f.failure_type.value,
                    'severity': f.severity,
                    'timestamp': f.timestamp,
                    'description': f.description
                }
                for f in recent_failures
            ]
        }


class FaultToleranceOrchestrator:
    """Main fault tolerance and recovery orchestrator"""
    
    def __init__(self, redis_connection: Optional[redis.Redis] = None):
        self.redis_client = redis_connection or redis.Redis(host='redis-service', port=6379, db=0)
        
        # Initialize components
        storage_backends = ['/checkpoints', '/mnt/nfs/checkpoints']
        self.checkpoint_manager = DistributedCheckpointManager(
            storage_backends=storage_backends,
            redis_connection=self.redis_client
        )
        
        self.health_monitor = HealthMonitor(
            redis_connection=self.redis_client
        )
        
        # Recovery strategies
        self.recovery_strategies = {
            FailureType.NODE_FAILURE: self._handle_node_failure,
            FailureType.PROCESS_CRASH: self._handle_process_crash,
            FailureType.NETWORK_PARTITION: self._handle_network_partition,
            FailureType.RESOURCE_EXHAUSTION: self._handle_resource_exhaustion,
            FailureType.TRAINING_STALL: self._handle_training_stall,
            FailureType.DATA_CORRUPTION: self._handle_data_corruption,
            FailureType.SERVICE_UNAVAILABLE: self._handle_service_unavailable
        }
        
        # Running state
        self._running = False
        self._recovery_task = None
        
    def start(self):
        """Start fault tolerance system"""
        if self._running:
            return
        
        self._running = True
        
        # Start health monitoring
        self.health_monitor.start_monitoring()
        
        # Start recovery orchestrator
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        self._recovery_task = loop.create_task(self._recovery_orchestrator_loop())
        
        # Start event loop in background
        self._recovery_thread = threading.Thread(
            target=lambda: loop.run_forever(),
            daemon=True
        )
        self._recovery_thread.start()
        
        logger.info("Fault tolerance orchestrator started")
    
    def stop(self):
        """Stop fault tolerance system"""
        self._running = False
        
        self.health_monitor.stop_monitoring()
        
        if self._recovery_task:
            self._recovery_task.cancel()
    
    async def _recovery_orchestrator_loop(self):
        """Main recovery orchestration loop"""
        
        while self._running:
            try:
                # Check for active failures
                failure_ids = self.redis_client.lrange("active_failures", 0, -1)
                
                for failure_id_bytes in failure_ids:
                    failure_id = failure_id_bytes.decode('utf-8')
                    
                    # Get failure details
                    failure_key = f"failure_event:{failure_id}"
                    failure_data = self.redis_client.get(failure_key)
                    
                    if failure_data:
                        failure_dict = json.loads(failure_data)
                        
                        if not failure_dict.get('resolved', False):
                            await self._orchestrate_recovery(failure_dict)
                
                await asyncio.sleep(30.0)  # Check every 30 seconds
                
            except Exception as e:
                logger.error(f"Recovery orchestrator error: {e}")
                await asyncio.sleep(10.0)
    
    async def _orchestrate_recovery(self, failure_dict: Dict[str, Any]):
        """Orchestrate recovery for a specific failure"""
        
        failure_type = FailureType(failure_dict['failure_type'])
        component = failure_dict['component']
        
        logger.info(f"Orchestrating recovery for {component} ({failure_type.value})")
        
        # Get appropriate recovery strategy
        recovery_func = self.recovery_strategies.get(failure_type)
        
        if recovery_func:
            try:
                success = await recovery_func(failure_dict)
                
                if success:
                    # Mark failure as resolved
                    failure_dict['resolved'] = True
                    failure_dict['resolution_time'] = time.time()
                    
                    failure_key = f"failure_event:{failure_dict['failure_id']}"
                    self.redis_client.setex(failure_key, 3600, json.dumps(failure_dict))
                    
                    logger.info(f"Recovery successful for {component}")
                else:
                    logger.warning(f"Recovery failed for {component}")
                    
            except Exception as e:
                logger.error(f"Recovery orchestration failed for {component}: {e}")
        else:
            logger.warning(f"No recovery strategy for failure type: {failure_type.value}")
    
    # Recovery strategy implementations
    async def _handle_node_failure(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle node failure"""
        try:
            component = failure_dict['component']
            
            # Check if Ray cluster can be recovered
            if component == 'ray_cluster':
                # Attempt to restart Ray workers
                recovery_command = {
                    'action': 'restart_ray_workers',
                    'component': component,
                    'timestamp': time.time()
                }
                
                self.redis_client.publish('cluster_recovery', json.dumps(recovery_command))
                
                # Wait for recovery
                await asyncio.sleep(60)
                
                # Verify recovery
                return self.health_monitor._check_ray_cluster_health()
            
            return False
            
        except Exception as e:
            logger.error(f"Node failure recovery error: {e}")
            return False
    
    async def _handle_process_crash(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle process crash"""
        try:
            component = failure_dict['component']
            
            if component == 'training_jobs':
                # Restart training jobs from latest checkpoint
                await self._restart_training_from_checkpoint()
                return True
            
            elif component == 'simulation_environments':
                # Restart failed environments
                recovery_command = {
                    'action': 'restart_environments',
                    'timestamp': time.time()
                }
                
                self.redis_client.publish('environment_recovery', json.dumps(recovery_command))
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Process crash recovery error: {e}")
            return False
    
    async def _handle_network_partition(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle network partition"""
        try:
            # Wait for network to recover (passive strategy)
            await asyncio.sleep(30)
            
            # Test connectivity
            network_healthy = self.health_monitor._check_network_health()
            
            if network_healthy:
                # Reconnect distributed components
                reconnect_command = {
                    'action': 'reconnect_components',
                    'timestamp': time.time()
                }
                
                self.redis_client.publish('network_recovery', json.dumps(reconnect_command))
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Network partition recovery error: {e}")
            return False
    
    async def _handle_resource_exhaustion(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle resource exhaustion"""
        try:
            # Trigger resource optimization
            optimization_command = {
                'action': 'emergency_resource_optimization',
                'timestamp': time.time()
            }
            
            self.redis_client.publish('resource_management', json.dumps(optimization_command))
            
            # Scale down non-critical components
            scaling_command = {
                'action': 'emergency_scale_down',
                'timestamp': time.time()
            }
            
            self.redis_client.publish('emergency_scaling', json.dumps(scaling_command))
            
            return True
            
        except Exception as e:
            logger.error(f"Resource exhaustion recovery error: {e}")
            return False
    
    async def _handle_training_stall(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle training stall"""
        try:
            # Restart training with different hyperparameters
            stall_recovery_command = {
                'action': 'recover_stalled_training',
                'adjustments': {
                    'lr': 'reduce',
                    'batch_size': 'increase',
                    'exploration': 'increase'
                },
                'timestamp': time.time()
            }
            
            self.redis_client.publish('training_recovery', json.dumps(stall_recovery_command))
            
            return True
            
        except Exception as e:
            logger.error(f"Training stall recovery error: {e}")
            return False
    
    async def _handle_data_corruption(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle data corruption"""
        try:
            # Clear corrupted data and restore from backup
            data_recovery_command = {
                'action': 'restore_from_backup',
                'timestamp': time.time()
            }
            
            self.redis_client.publish('data_recovery', json.dumps(data_recovery_command))
            
            return True
            
        except Exception as e:
            logger.error(f"Data corruption recovery error: {e}")
            return False
    
    async def _handle_service_unavailable(self, failure_dict: Dict[str, Any]) -> bool:
        """Handle service unavailability"""
        try:
            component = failure_dict['component']
            
            # Restart service
            service_recovery_command = {
                'action': 'restart_service',
                'service': component,
                'timestamp': time.time()
            }
            
            self.redis_client.publish('service_recovery', json.dumps(service_recovery_command))
            
            # Wait for restart
            await asyncio.sleep(30)
            
            return True
            
        except Exception as e:
            logger.error(f"Service recovery error: {e}")
            return False
    
    async def _restart_training_from_checkpoint(self) -> bool:
        """Restart training jobs from latest checkpoints"""
        try:
            active_jobs = self.redis_client.smembers('active_training_jobs')
            
            for job_id_bytes in active_jobs:
                job_id = job_id_bytes.decode('utf-8')
                
                # Get latest checkpoint
                latest_checkpoint = self.checkpoint_manager.get_latest_checkpoint(job_id)
                
                if latest_checkpoint:
                    # Send restart command
                    restart_command = {
                        'action': 'restart_from_checkpoint',
                        'job_id': job_id,
                        'checkpoint_id': latest_checkpoint.checkpoint_id,
                        'timestamp': time.time()
                    }
                    
                    self.redis_client.publish(f'job_recovery:{job_id}', json.dumps(restart_command))
                    
                    logger.info(f"Restarting job {job_id} from checkpoint {latest_checkpoint.checkpoint_id}")
            
            return True
            
        except Exception as e:
            logger.error(f"Training restart from checkpoint failed: {e}")
            return False
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        
        health_summary = self.health_monitor.get_health_summary()
        
        # Get checkpoint statistics
        checkpoint_stats = {
            'active_jobs_with_checkpoints': len(self.checkpoint_manager.active_checkpoints),
            'total_checkpoints': sum(
                len(checkpoints) for checkpoints in self.checkpoint_manager.active_checkpoints.values()
            ),
            'storage_backend_health': self.checkpoint_manager.backend_health
        }
        
        # Get recent recovery actions
        recent_failures = self.redis_client.lrange("active_failures", 0, 9)  # Last 10
        recovery_stats = {
            'active_failures': len(recent_failures),
            'recovery_success_rate': self._calculate_recovery_success_rate()
        }
        
        return {
            'health': health_summary,
            'checkpoints': checkpoint_stats,
            'recovery': recovery_stats,
            'fault_tolerance_active': self._running,
            'last_updated': time.time()
        }
    
    def _calculate_recovery_success_rate(self) -> float:
        """Calculate recovery success rate"""
        try:
            recent_failures = [
                f for f in self.health_monitor.failure_history
                if time.time() - f.timestamp <= 3600  # Last hour
            ]
            
            if not recent_failures:
                return 1.0
            
            resolved_failures = sum(1 for f in recent_failures if f.resolved)
            return resolved_failures / len(recent_failures)
            
        except Exception:
            return 0.5  # Default fallback


# Example usage and testing
async def test_fault_tolerance():
    """Test the fault tolerance system"""
    
    # Initialize fault tolerance orchestrator
    ft_orchestrator = FaultToleranceOrchestrator()
    ft_orchestrator.start()
    
    # Let it run for monitoring
    await asyncio.sleep(60)
    
    # Get system status
    status = ft_orchestrator.get_system_status()
    print(f"Fault tolerance status: {json.dumps(status, indent=2, default=str)}")
    
    # Test checkpoint functionality
    test_checkpoint_data = {
        'model_state': {'layer1': np.random.rand(100, 100)},
        'optimizer_state': {'lr': 0.001, 'momentum': 0.9}
    }
    
    test_metadata = {
        'iteration': 100,
        'episode_reward': 150.5
    }
    
    checkpoint_meta = ft_orchestrator.checkpoint_manager.save_checkpoint(
        job_id="test_job",
        checkpoint_data=test_checkpoint_data,
        metadata=test_metadata
    )
    
    print(f"Test checkpoint saved: {checkpoint_meta.checkpoint_id}")
    
    # Test loading
    loaded_data = ft_orchestrator.checkpoint_manager.load_checkpoint(checkpoint_meta.checkpoint_id)
    print(f"Checkpoint loaded successfully: {loaded_data is not None}")
    
    # Stop system
    ft_orchestrator.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_fault_tolerance())