#!/usr/bin/env python3

import asyncio
import logging
import time
import math
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from collections import deque, defaultdict
import threading
import queue
import json

import kubernetes
from kubernetes import client, config, watch
import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from ray.util.placement_group import placement_group, remove_placement_group
from ray import tune
from ray.tune.schedulers import ASHAScheduler, PopulationBasedTraining

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ScalingDirection(Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    MAINTAIN = "maintain"


class TrainingPhase(Enum):
    INITIALIZATION = "initialization"
    EXPLORATION = "exploration"  
    LEARNING = "learning"
    OPTIMIZATION = "optimization"
    CONVERGENCE = "convergence"


@dataclass
class ElasticConfig:
    min_workers: int = 1
    max_workers: int = 20
    target_workers: int = 4
    scale_up_threshold: float = 0.8
    scale_down_threshold: float = 0.3
    scale_up_cooldown: float = 300.0  # 5 minutes
    scale_down_cooldown: float = 600.0  # 10 minutes
    performance_window: int = 50  # Episodes to consider
    resource_utilization_target: float = 0.75
    
    # Advanced scaling parameters  
    adaptive_batch_size: bool = True
    dynamic_lr_scaling: bool = True
    workload_prediction: bool = True
    preemptible_workers: bool = True


@dataclass
class WorkerMetrics:
    worker_id: str
    cpu_utilization: float
    memory_utilization: float
    gpu_utilization: float
    samples_per_second: float
    episode_reward: float
    episodes_completed: int
    training_loss: float
    last_update: float = field(default_factory=time.time)
    is_healthy: bool = True


@dataclass  
class ScalingDecision:
    timestamp: float
    direction: ScalingDirection
    current_workers: int
    target_workers: int
    reason: str
    confidence: float
    expected_improvement: float
    estimated_cost: float


class WorkloadPredictor:
    """Predict future workload patterns for proactive scaling"""
    
    def __init__(self, history_size: int = 1000):
        self.history_size = history_size
        self.reward_history = deque(maxlen=history_size)
        self.throughput_history = deque(maxlen=history_size)
        self.resource_history = deque(maxlen=history_size)
        
        # Training phase detection
        self.phase_detector = TrainingPhaseDetector()
        
        # Simple prediction models (can be replaced with ML models)
        self.trend_window = 100
        self.seasonal_period = 200  # Episodes
    
    def update_metrics(self, 
                      episode_reward: float,
                      samples_per_second: float,
                      resource_utilization: float):
        """Update workload metrics"""
        timestamp = time.time()
        
        self.reward_history.append((timestamp, episode_reward))
        self.throughput_history.append((timestamp, samples_per_second))
        self.resource_history.append((timestamp, resource_utilization))
        
        # Update phase detector
        self.phase_detector.update(episode_reward, samples_per_second)
    
    def predict_resource_demand(self, future_episodes: int = 50) -> Dict[str, float]:
        """Predict future resource demand"""
        if len(self.resource_history) < 10:
            return {'cpu': 0.5, 'memory': 0.5, 'gpu': 0.5, 'samples_per_second': 100.0}
        
        # Extract recent trends
        recent_resources = [util for _, util in list(self.resource_history)[-self.trend_window:]]
        recent_throughput = [tput for _, tput in list(self.throughput_history)[-self.trend_window:]]
        
        # Calculate trend
        if len(recent_resources) >= 20:
            resource_trend = np.polyfit(range(len(recent_resources)), recent_resources, 1)[0]
            throughput_trend = np.polyfit(range(len(recent_throughput)), recent_throughput, 1)[0]
        else:
            resource_trend = 0.0
            throughput_trend = 0.0
        
        # Current phase influences prediction
        current_phase = self.phase_detector.get_current_phase()
        phase_multipliers = {
            TrainingPhase.INITIALIZATION: {'cpu': 0.3, 'memory': 0.4, 'samples': 0.2},
            TrainingPhase.EXPLORATION: {'cpu': 0.8, 'memory': 0.7, 'samples': 1.2},
            TrainingPhase.LEARNING: {'cpu': 1.0, 'memory': 1.0, 'samples': 1.0},
            TrainingPhase.OPTIMIZATION: {'cpu': 1.2, 'memory': 0.9, 'samples': 1.1},
            TrainingPhase.CONVERGENCE: {'cpu': 0.6, 'memory': 0.5, 'samples': 0.8}
        }
        
        multiplier = phase_multipliers.get(current_phase, {'cpu': 1.0, 'memory': 1.0, 'samples': 1.0})
        
        # Predict future values
        current_resource = recent_resources[-1] if recent_resources else 0.5
        current_throughput = recent_throughput[-1] if recent_throughput else 100.0
        
        # Project trend forward
        future_resource = current_resource + (resource_trend * future_episodes)
        future_throughput = current_throughput + (throughput_trend * future_episodes)
        
        # Apply phase multipliers and bounds
        predicted = {
            'cpu': np.clip(future_resource * multiplier['cpu'], 0.1, 1.0),
            'memory': np.clip(future_resource * multiplier['cpu'], 0.1, 1.0),
            'gpu': np.clip(future_resource * multiplier['cpu'], 0.1, 1.0),
            'samples_per_second': max(10.0, future_throughput * multiplier['samples'])
        }
        
        return predicted
    
    def get_scaling_recommendation(self, current_workers: int) -> Tuple[int, str, float]:
        """Get scaling recommendation based on predictions"""
        if len(self.resource_history) < 10:
            return current_workers, "insufficient_data", 0.5
        
        predicted = self.predict_resource_demand()
        current_phase = self.phase_detector.get_current_phase()
        
        # Phase-based scaling logic
        if current_phase == TrainingPhase.INITIALIZATION:
            # Conservative scaling during initialization
            recommended = max(1, current_workers)
            reason = "initialization_phase"
            confidence = 0.9
        
        elif current_phase == TrainingPhase.EXPLORATION:
            # Aggressive scaling during exploration
            if predicted['cpu'] > 0.7 or predicted['samples_per_second'] < 50.0:
                recommended = min(current_workers + 2, 20)
                reason = "exploration_scale_up"
                confidence = 0.8
            else:
                recommended = current_workers
                reason = "exploration_maintain"
                confidence = 0.7
        
        elif current_phase == TrainingPhase.LEARNING:
            # Adaptive scaling during main learning
            target_util = 0.75
            if predicted['cpu'] > target_util + 0.1:
                recommended = min(current_workers + 1, 20)
                reason = "learning_scale_up"
                confidence = 0.85
            elif predicted['cpu'] < target_util - 0.2:
                recommended = max(current_workers - 1, 1)
                reason = "learning_scale_down"
                confidence = 0.75
            else:
                recommended = current_workers
                reason = "learning_maintain"
                confidence = 0.9
        
        elif current_phase == TrainingPhase.CONVERGENCE:
            # Scale down during convergence
            recommended = max(current_workers - 1, 1)
            reason = "convergence_scale_down"
            confidence = 0.8
        
        else:
            # Default maintain
            recommended = current_workers
            reason = "default_maintain"
            confidence = 0.5
        
        return recommended, reason, confidence


class TrainingPhaseDetector:
    """Detect current training phase based on metrics"""
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.reward_history = deque(maxlen=window_size)
        self.throughput_history = deque(maxlen=window_size)
        self.loss_history = deque(maxlen=window_size)
        
        self.current_phase = TrainingPhase.INITIALIZATION
        self.phase_confidence = 1.0
        self.phase_duration = 0
    
    def update(self, reward: float, throughput: float, loss: float = 0.0):
        """Update phase detection with new metrics"""
        self.reward_history.append(reward)
        self.throughput_history.append(throughput)
        if loss > 0:
            self.loss_history.append(loss)
        
        self.phase_duration += 1
        
        # Detect phase transitions
        new_phase = self._detect_phase()
        if new_phase != self.current_phase:
            logger.info(f"Training phase transition: {self.current_phase.value} -> {new_phase.value}")
            self.current_phase = new_phase
            self.phase_duration = 0
    
    def _detect_phase(self) -> TrainingPhase:
        """Detect current training phase"""
        if len(self.reward_history) < 10:
            return TrainingPhase.INITIALIZATION
        
        rewards = list(self.reward_history)
        
        # Calculate reward statistics
        recent_rewards = rewards[-20:] if len(rewards) >= 20 else rewards
        reward_mean = np.mean(recent_rewards)
        reward_std = np.std(recent_rewards)
        reward_trend = self._calculate_trend(rewards)
        
        # Phase detection logic
        if self.phase_duration < 100:
            return TrainingPhase.INITIALIZATION
        
        elif reward_std > abs(reward_mean) * 0.5:
            # High variance indicates exploration
            return TrainingPhase.EXPLORATION
        
        elif reward_trend > 0.1:
            # Strong positive trend indicates active learning
            return TrainingPhase.LEARNING
        
        elif abs(reward_trend) < 0.05 and reward_std < abs(reward_mean) * 0.2:
            # Low variance and trend indicates convergence
            return TrainingPhase.CONVERGENCE
        
        else:
            # Default to optimization phase
            return TrainingPhase.OPTIMIZATION
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate trend in values"""
        if len(values) < 5:
            return 0.0
        
        x = np.arange(len(values))
        try:
            coeffs = np.polyfit(x, values, 1)
            return coeffs[0]  # Slope
        except:
            return 0.0
    
    def get_current_phase(self) -> TrainingPhase:
        """Get current training phase"""
        return self.current_phase


class ElasticTrainingScheduler:
    """Main elastic scheduling system"""
    
    def __init__(self, config: ElasticConfig):
        self.config = config
        self.workload_predictor = WorkloadPredictor()
        
        # Worker management
        self.active_workers = {}  # worker_id -> WorkerMetrics
        self.pending_workers = set()
        self.terminating_workers = set()
        
        # Scaling state
        self.last_scale_up_time = 0.0
        self.last_scale_down_time = 0.0
        self.scaling_decisions = deque(maxlen=1000)
        
        # Performance tracking
        self.performance_metrics = {
            'total_samples': 0,
            'episodes_completed': 0,
            'average_reward': 0.0,
            'scaling_events': 0,
            'cost_efficiency': 0.0
        }
        
        # Ray and Kubernetes clients
        self._setup_clients()
        
        # Background tasks
        self._running = False
        self._scheduler_task = None
        self._metrics_task = None
    
    def _setup_clients(self):
        """Setup Ray and Kubernetes clients"""
        try:
            # Ray setup
            ray_address = os.environ.get('RAY_ADDRESS', 'ray://ray-head-service:10001')
            ray.init(address=ray_address, ignore_reinit_error=True)
            
            # Kubernetes setup
            try:
                config.load_incluster_config()
            except:
                config.load_kube_config()
                
            self.k8s_client = client.CoreV1Api()
            self.apps_v1_client = client.AppsV1Api()
            
            logger.info("Elastic scheduler clients initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize clients: {e}")
            raise
    
    def start_scheduler(self):
        """Start the elastic scheduler"""
        if self._running:
            return
        
        self._running = True
        
        # Start async tasks
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        self._scheduler_task = loop.create_task(self._scheduling_loop())
        self._metrics_task = loop.create_task(self._metrics_collection_loop())
        
        # Run event loop in background thread
        self._event_loop_thread = threading.Thread(
            target=lambda: loop.run_forever(),
            daemon=True
        )
        self._event_loop_thread.start()
        
        logger.info("Elastic training scheduler started")
    
    def stop_scheduler(self):
        """Stop the elastic scheduler"""
        self._running = False
        
        if self._scheduler_task:
            self._scheduler_task.cancel()
        if self._metrics_task:
            self._metrics_task.cancel()
    
    async def _scheduling_loop(self):
        """Main scheduling loop"""
        while self._running:
            try:
                # Collect current metrics
                await self._collect_worker_metrics()
                
                # Make scaling decisions
                decision = await self._make_scaling_decision()
                
                if decision.direction != ScalingDirection.MAINTAIN:
                    await self._execute_scaling_decision(decision)
                    self.scaling_decisions.append(decision)
                    self.performance_metrics['scaling_events'] += 1
                
                # Adaptive batch size adjustment
                if self.config.adaptive_batch_size:
                    await self._adjust_batch_size()
                
                # Dynamic learning rate scaling
                if self.config.dynamic_lr_scaling:
                    await self._adjust_learning_rate()
                
                await asyncio.sleep(30.0)  # Check every 30 seconds
                
            except Exception as e:
                logger.error(f"Scheduling loop error: {e}")
                await asyncio.sleep(5.0)
    
    async def _collect_worker_metrics(self):
        """Collect metrics from all active workers"""
        try:
            # Get Ray worker information
            nodes = list_nodes(filters=[("node_id", "!=", "")])
            
            current_time = time.time()
            
            for node in nodes:
                if node['alive']:
                    node_id = node['node_id']
                    
                    # Extract resource usage (simplified)
                    cpu_usage = node['resources_total'].get('CPU', 0) - node['resources_used'].get('CPU', 0)
                    memory_usage = node['resources_total'].get('memory', 0) - node['resources_used'].get('memory', 0)
                    gpu_usage = node['resources_total'].get('GPU', 0) - node['resources_used'].get('GPU', 0)
                    
                    # Create or update worker metrics
                    if node_id not in self.active_workers:
                        self.active_workers[node_id] = WorkerMetrics(
                            worker_id=node_id,
                            cpu_utilization=cpu_usage,
                            memory_utilization=memory_usage,
                            gpu_utilization=gpu_usage,
                            samples_per_second=0.0,
                            episode_reward=0.0,
                            episodes_completed=0,
                            training_loss=0.0
                        )
                    
                    worker = self.active_workers[node_id]
                    worker.cpu_utilization = cpu_usage
                    worker.memory_utilization = memory_usage
                    worker.gpu_utilization = gpu_usage
                    worker.last_update = current_time
                    worker.is_healthy = True
            
            # Remove stale workers
            stale_workers = [
                w_id for w_id, worker in self.active_workers.items()
                if current_time - worker.last_update > 60.0
            ]
            
            for w_id in stale_workers:
                del self.active_workers[w_id]
                
        except Exception as e:
            logger.error(f"Failed to collect worker metrics: {e}")
    
    async def _make_scaling_decision(self) -> ScalingDecision:
        """Make intelligent scaling decisions"""
        current_workers = len(self.active_workers)
        current_time = time.time()
        
        # Check cooldown periods
        can_scale_up = (current_time - self.last_scale_up_time) > self.config.scale_up_cooldown
        can_scale_down = (current_time - self.last_scale_down_time) > self.config.scale_down_cooldown
        
        if not can_scale_up and not can_scale_down:
            return ScalingDecision(
                timestamp=current_time,
                direction=ScalingDirection.MAINTAIN,
                current_workers=current_workers,
                target_workers=current_workers,
                reason="cooldown_period",
                confidence=1.0,
                expected_improvement=0.0,
                estimated_cost=0.0
            )
        
        # Calculate current resource utilization
        if self.active_workers:
            avg_cpu = np.mean([w.cpu_utilization for w in self.active_workers.values()])
            avg_memory = np.mean([w.memory_utilization for w in self.active_workers.values()])
            avg_gpu = np.mean([w.gpu_utilization for w in self.active_workers.values() if w.gpu_utilization > 0])
            
            overall_utilization = np.mean([avg_cpu, avg_memory, avg_gpu if avg_gpu > 0 else avg_cpu])
        else:
            overall_utilization = 0.0
        
        # Get workload prediction
        if self.config.workload_prediction:
            target_workers, prediction_reason, confidence = self.workload_predictor.get_scaling_recommendation(current_workers)
        else:
            target_workers = current_workers
            prediction_reason = "prediction_disabled"
            confidence = 0.5
        
        # Determine scaling direction based on multiple factors
        reasons = []
        
        # Resource utilization based scaling
        if overall_utilization > self.config.scale_up_threshold and can_scale_up:
            if target_workers <= current_workers:
                target_workers = min(current_workers + 1, self.config.max_workers)
            reasons.append(f"high_utilization_{overall_utilization:.2f}")
        
        elif overall_utilization < self.config.scale_down_threshold and can_scale_down:
            if target_workers >= current_workers:
                target_workers = max(current_workers - 1, self.config.min_workers)
            reasons.append(f"low_utilization_{overall_utilization:.2f}")
        
        # Performance based scaling
        if self.active_workers:
            avg_samples_per_sec = np.mean([w.samples_per_second for w in self.active_workers.values()])
            
            if avg_samples_per_sec < 50.0 and can_scale_up:  # Low throughput
                target_workers = min(target_workers + 1, self.config.max_workers)
                reasons.append(f"low_throughput_{avg_samples_per_sec:.1f}")
        
        # Add prediction reason
        if prediction_reason != "prediction_disabled":
            reasons.append(f"prediction_{prediction_reason}")
        
        # Determine final direction
        if target_workers > current_workers:
            direction = ScalingDirection.SCALE_UP
        elif target_workers < current_workers:
            direction = ScalingDirection.SCALE_DOWN
        else:
            direction = ScalingDirection.MAINTAIN
        
        # Calculate expected improvement and cost
        expected_improvement = abs(target_workers - current_workers) * 0.1  # Simplified
        estimated_cost = (target_workers - current_workers) * 1.0  # $1/hour per worker
        
        return ScalingDecision(
            timestamp=current_time,
            direction=direction,
            current_workers=current_workers,
            target_workers=target_workers,
            reason="; ".join(reasons) if reasons else "maintain",
            confidence=confidence,
            expected_improvement=expected_improvement,
            estimated_cost=estimated_cost
        )
    
    async def _execute_scaling_decision(self, decision: ScalingDecision):
        """Execute a scaling decision"""
        try:
            current_workers = decision.current_workers
            target_workers = decision.target_workers
            
            if decision.direction == ScalingDirection.SCALE_UP:
                workers_to_add = target_workers - current_workers
                await self._scale_up_workers(workers_to_add)
                self.last_scale_up_time = decision.timestamp
                
            elif decision.direction == ScalingDirection.SCALE_DOWN:
                workers_to_remove = current_workers - target_workers
                await self._scale_down_workers(workers_to_remove)
                self.last_scale_down_time = decision.timestamp
            
            logger.info(f"Executed scaling decision: {decision.direction.value} "
                       f"({current_workers} -> {target_workers}) - {decision.reason}")
            
        except Exception as e:
            logger.error(f"Failed to execute scaling decision: {e}")
    
    async def _scale_up_workers(self, count: int):
        """Scale up workers"""
        for i in range(count):
            worker_id = f"elastic-worker-{int(time.time())}-{i}"
            
            # Add to pending set
            self.pending_workers.add(worker_id)
            
            # Create Ray worker
            await self._create_ray_worker(worker_id)
            
            # Create Kubernetes resources if needed
            await self._create_k8s_worker(worker_id)
    
    async def _scale_down_workers(self, count: int):
        """Scale down workers intelligently"""
        # Select workers to terminate (prefer preemptible, lowest utilization)
        workers_to_remove = []
        
        for worker_id, worker in self.active_workers.items():
            if len(workers_to_remove) >= count:
                break
            
            # Prefer removing workers with low utilization
            if worker.cpu_utilization < 0.3 and worker.memory_utilization < 0.3:
                workers_to_remove.append(worker_id)
        
        # Remove additional workers if needed (by lowest utilization)
        remaining_needed = count - len(workers_to_remove)
        if remaining_needed > 0:
            sorted_workers = sorted(
                self.active_workers.items(),
                key=lambda x: (x[1].cpu_utilization + x[1].memory_utilization) / 2
            )
            
            for worker_id, _ in sorted_workers[:remaining_needed]:
                if worker_id not in workers_to_remove:
                    workers_to_remove.append(worker_id)
        
        # Terminate selected workers
        for worker_id in workers_to_remove:
            self.terminating_workers.add(worker_id)
            await self._terminate_worker(worker_id)
    
    async def _create_ray_worker(self, worker_id: str):
        """Create a Ray worker"""
        try:
            # Create placement group for the worker
            pg = placement_group([
                {"CPU": 2, "GPU": 0.5},  # Resource bundle
            ], strategy="SPREAD")
            
            ray.get(pg.ready())
            
            # Create worker actor
            @ray.remote(num_cpus=2, num_gpus=0.5)
            class ElasticWorker:
                def __init__(self, worker_id):
                    self.worker_id = worker_id
                    self.samples_processed = 0
                
                def process_samples(self, samples):
                    self.samples_processed += len(samples)
                    return f"Worker {self.worker_id} processed {len(samples)} samples"
                
                def get_stats(self):
                    return {
                        'worker_id': self.worker_id,
                        'samples_processed': self.samples_processed
                    }
            
            worker_actor = ElasticWorker.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg
                )
            ).remote(worker_id)
            
            # Store references
            self.active_workers[worker_id].ray_actor = worker_actor
            self.active_workers[worker_id].placement_group = pg
            
            logger.info(f"Created Ray worker: {worker_id}")
            
        except Exception as e:
            logger.error(f"Failed to create Ray worker {worker_id}: {e}")
            self.pending_workers.discard(worker_id)
    
    async def _create_k8s_worker(self, worker_id: str):
        """Create Kubernetes resources for worker"""
        # This would create additional K8s resources if needed
        # For Ray workers, this might not be necessary as Ray handles the pods
        pass
    
    async def _terminate_worker(self, worker_id: str):
        """Terminate a worker gracefully"""
        try:
            if worker_id in self.active_workers:
                worker = self.active_workers[worker_id]
                
                # Terminate Ray actor
                if hasattr(worker, 'ray_actor'):
                    ray.kill(worker.ray_actor)
                
                # Remove placement group
                if hasattr(worker, 'placement_group'):
                    remove_placement_group(worker.placement_group)
                
                # Remove from active workers
                del self.active_workers[worker_id]
            
            self.terminating_workers.discard(worker_id)
            
            logger.info(f"Terminated worker: {worker_id}")
            
        except Exception as e:
            logger.error(f"Failed to terminate worker {worker_id}: {e}")
    
    async def _adjust_batch_size(self):
        """Dynamically adjust batch size based on cluster size"""
        if not self.config.adaptive_batch_size:
            return
        
        num_workers = len(self.active_workers)
        base_batch_size = 4096
        
        # Scale batch size with number of workers
        new_batch_size = base_batch_size * max(1, num_workers // 2)
        
        # Update training configuration
        # This would interface with the actual training loop
        logger.debug(f"Adjusted batch size to {new_batch_size} for {num_workers} workers")
    
    async def _adjust_learning_rate(self):
        """Dynamically adjust learning rate based on cluster size"""
        if not self.config.dynamic_lr_scaling:
            return
        
        num_workers = len(self.active_workers)
        base_lr = 3e-4
        
        # Apply square root scaling rule
        lr_scale_factor = math.sqrt(num_workers)
        new_lr = base_lr * lr_scale_factor
        
        logger.debug(f"Adjusted learning rate to {new_lr} for {num_workers} workers")
    
    async def _metrics_collection_loop(self):
        """Collect and update performance metrics"""
        while self._running:
            try:
                # Update workload predictor with latest metrics
                if self.active_workers:
                    avg_reward = np.mean([
                        w.episode_reward for w in self.active_workers.values()
                        if w.episode_reward > 0
                    ])
                    
                    total_throughput = sum([
                        w.samples_per_second for w in self.active_workers.values()
                    ])
                    
                    avg_utilization = np.mean([
                        (w.cpu_utilization + w.memory_utilization) / 2
                        for w in self.active_workers.values()
                    ])
                    
                    self.workload_predictor.update_metrics(
                        avg_reward if not np.isnan(avg_reward) else 0.0,
                        total_throughput,
                        avg_utilization
                    )
                    
                    # Update performance metrics
                    self.performance_metrics['average_reward'] = avg_reward
                    self.performance_metrics['total_samples'] += total_throughput * 30  # 30 second interval
                
                await asyncio.sleep(30.0)
                
            except Exception as e:
                logger.error(f"Metrics collection error: {e}")
                await asyncio.sleep(5.0)
    
    def get_scheduler_stats(self) -> Dict[str, Any]:
        """Get comprehensive scheduler statistics"""
        current_time = time.time()
        
        # Recent scaling decisions
        recent_decisions = [
            d for d in self.scaling_decisions
            if current_time - d.timestamp <= 3600  # Last hour
        ]
        
        return {
            'cluster_state': {
                'active_workers': len(self.active_workers),
                'pending_workers': len(self.pending_workers),
                'terminating_workers': len(self.terminating_workers),
                'target_workers': self.config.target_workers
            },
            'resource_utilization': {
                'avg_cpu': np.mean([w.cpu_utilization for w in self.active_workers.values()]) if self.active_workers else 0,
                'avg_memory': np.mean([w.memory_utilization for w in self.active_workers.values()]) if self.active_workers else 0,
                'avg_gpu': np.mean([w.gpu_utilization for w in self.active_workers.values()]) if self.active_workers else 0
            },
            'performance_metrics': self.performance_metrics.copy(),
            'scaling_history': {
                'total_decisions': len(self.scaling_decisions),
                'recent_decisions': len(recent_decisions),
                'scale_up_events': sum(1 for d in recent_decisions if d.direction == ScalingDirection.SCALE_UP),
                'scale_down_events': sum(1 for d in recent_decisions if d.direction == ScalingDirection.SCALE_DOWN)
            },
            'training_phase': self.workload_predictor.phase_detector.get_current_phase().value,
            'cost_efficiency': self.performance_metrics.get('cost_efficiency', 0.0)
        }


# Example usage and testing
async def test_elastic_scheduler():
    """Test the elastic training scheduler"""
    
    config = ElasticConfig(
        min_workers=1,
        max_workers=10,
        target_workers=4,
        scale_up_threshold=0.8,
        scale_down_threshold=0.3,
        adaptive_batch_size=True,
        dynamic_lr_scaling=True,
        workload_prediction=True
    )
    
    scheduler = ElasticTrainingScheduler(config)
    scheduler.start_scheduler()
    
    # Simulate some workload
    await asyncio.sleep(60)
    
    # Get stats
    stats = scheduler.get_scheduler_stats()
    print(f"Elastic scheduler stats: {stats}")
    
    scheduler.stop_scheduler()


if __name__ == "__main__":
    import os
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_elastic_scheduler())