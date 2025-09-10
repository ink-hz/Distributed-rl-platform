#!/usr/bin/env python3

import asyncio
import logging
import time
from typing import Dict, List, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from collections import defaultdict, deque
import threading
import queue
import heapq

import kubernetes
from kubernetes import client, config
import ray
from ray.util.state import list_nodes, list_tasks, list_actors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResourceType(Enum):
    CPU = "cpu"
    GPU = "gpu"
    MEMORY = "memory"
    NETWORK = "network"
    STORAGE = "storage"


class PriorityLevel(Enum):
    CRITICAL = 1    # System critical tasks
    HIGH = 2        # Training tasks
    MEDIUM = 3      # Data collection tasks
    LOW = 4         # Monitoring, logging
    BACKGROUND = 5  # Cleanup, maintenance


@dataclass
class ResourceRequest:
    task_id: str
    priority: PriorityLevel
    cpu_cores: float
    memory_gb: float
    gpu_count: int
    gpu_memory_gb: float
    network_bandwidth_mbps: float
    storage_gb: float
    deadline: Optional[float] = None
    estimated_duration: Optional[float] = None
    dependencies: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    preemptible: bool = True
    affinity: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResourceOffer:
    node_id: str
    available_cpu: float
    available_memory: float
    available_gpu: int
    available_gpu_memory: float
    available_network: float
    available_storage: float
    cost_per_hour: float
    performance_score: float
    location: str = ""
    node_labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class SchedulingDecision:
    task_id: str
    assigned_node: str
    allocated_resources: ResourceRequest
    estimated_start_time: float
    estimated_completion_time: float
    preemption_decisions: List[str] = field(default_factory=list)


class ResourcePredictor:
    """Predict future resource usage patterns"""
    
    def __init__(self, history_size: int = 1000):
        self.history_size = history_size
        self.usage_history = defaultdict(lambda: deque(maxlen=history_size))
        self.prediction_models = {}
        
        # Simple moving average for now, can be replaced with ML models
        self.window_sizes = {
            ResourceType.CPU: 20,
            ResourceType.GPU: 15,
            ResourceType.MEMORY: 25,
            ResourceType.NETWORK: 10,
            ResourceType.STORAGE: 30
        }
    
    def update_usage(self, node_id: str, resource_type: ResourceType, usage: float):
        """Update resource usage history"""
        key = (node_id, resource_type)
        self.usage_history[key].append((time.time(), usage))
    
    def predict_future_usage(self, 
                           node_id: str,
                           resource_type: ResourceType,
                           future_minutes: int = 30) -> float:
        """Predict resource usage in the future"""
        key = (node_id, resource_type)
        history = self.usage_history[key]
        
        if len(history) < 5:
            return 0.5  # Default assumption
        
        # Extract recent usage patterns
        current_time = time.time()
        recent_usage = [
            usage for timestamp, usage in history
            if current_time - timestamp <= 1800  # Last 30 minutes
        ]
        
        if not recent_usage:
            return 0.5
        
        # Simple prediction using moving average and trend
        window_size = self.window_sizes[resource_type]
        if len(recent_usage) >= window_size:
            recent_avg = np.mean(recent_usage[-window_size:])
            
            # Calculate trend
            if len(recent_usage) >= window_size * 2:
                older_avg = np.mean(recent_usage[-window_size*2:-window_size])
                trend = recent_avg - older_avg
                
                # Project trend forward
                predicted = recent_avg + (trend * future_minutes / 30.0)
                return np.clip(predicted, 0.0, 1.0)
            
            return recent_avg
        
        return np.mean(recent_usage)
    
    def get_utilization_patterns(self, node_id: str) -> Dict[ResourceType, Dict[str, float]]:
        """Get utilization patterns for a node"""
        patterns = {}
        
        for resource_type in ResourceType:
            key = (node_id, resource_type)
            history = self.usage_history[key]
            
            if not history:
                continue
            
            values = [usage for _, usage in history]
            
            patterns[resource_type] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'p95': np.percentile(values, 95),
                'p99': np.percentile(values, 99),
                'trend': self._calculate_trend(values)
            }
        
        return patterns
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate trend in resource usage"""
        if len(values) < 10:
            return 0.0
        
        x = np.arange(len(values))
        coeffs = np.polyfit(x, values, 1)
        return coeffs[0]  # Slope of the trend line


class IntelligentResourceScheduler:
    """Advanced resource scheduler with ML-based optimization"""
    
    def __init__(self):
        self.predictor = ResourcePredictor()
        self.pending_requests = []  # Priority queue
        self.running_tasks = {}
        self.node_resources = {}
        self.scheduling_history = deque(maxlen=10000)
        
        # Scheduling parameters
        self.scheduling_interval = 5.0  # seconds
        self.preemption_enabled = True
        self.load_balancing_factor = 0.3
        self.deadline_weight = 0.4
        
        # Performance tracking
        self.metrics = {
            'tasks_scheduled': 0,
            'tasks_preempted': 0,
            'scheduling_latency': deque(maxlen=1000),
            'resource_utilization': defaultdict(lambda: deque(maxlen=1000)),
            'deadline_violations': 0
        }
        
        self._running = False
        self._scheduler_thread = None
        self._resource_monitor_thread = None
        
        # Initialize Kubernetes client
        try:
            config.load_incluster_config()
        except:
            config.load_kube_config()
        
        self.k8s_client = client.CoreV1Api()
        self.apps_v1_client = client.AppsV1Api()
    
    def start_scheduler(self):
        """Start the intelligent scheduler"""
        if self._running:
            return
        
        self._running = True
        
        # Start scheduler thread
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._scheduler_thread.start()
        
        # Start resource monitoring thread
        self._resource_monitor_thread = threading.Thread(target=self._resource_monitor_loop, daemon=True)
        self._resource_monitor_thread.start()
        
        logger.info("Intelligent resource scheduler started")
    
    def stop_scheduler(self):
        """Stop the scheduler"""
        self._running = False
        
        if self._scheduler_thread:
            self._scheduler_thread.join(timeout=5.0)
        
        if self._resource_monitor_thread:
            self._resource_monitor_thread.join(timeout=5.0)
    
    def submit_request(self, request: ResourceRequest) -> str:
        """Submit a resource request for scheduling"""
        # Add to priority queue based on priority and deadline
        priority_score = self._calculate_priority_score(request)
        heapq.heappush(self.pending_requests, (priority_score, time.time(), request))
        
        logger.info(f"Resource request submitted: {request.task_id} "
                   f"(priority: {request.priority.name}, score: {priority_score:.3f})")
        
        return request.task_id
    
    def _calculate_priority_score(self, request: ResourceRequest) -> float:
        """Calculate priority score for scheduling order"""
        base_score = request.priority.value
        
        # Deadline urgency
        if request.deadline:
            time_to_deadline = request.deadline - time.time()
            if time_to_deadline > 0:
                urgency_factor = 1.0 / (time_to_deadline / 3600.0)  # Hours
                base_score -= urgency_factor * self.deadline_weight
        
        return base_score
    
    def _scheduler_loop(self):
        """Main scheduling loop"""
        while self._running:
            try:
                start_time = time.time()
                
                # Process pending requests
                scheduled_count = self._process_pending_requests()
                
                # Check for preemption opportunities
                if self.preemption_enabled:
                    preemption_count = self._check_preemption_opportunities()
                else:
                    preemption_count = 0
                
                # Update metrics
                scheduling_latency = time.time() - start_time
                self.metrics['scheduling_latency'].append(scheduling_latency)
                
                if scheduled_count > 0 or preemption_count > 0:
                    logger.info(f"Scheduling cycle: {scheduled_count} scheduled, "
                               f"{preemption_count} preempted, "
                               f"{scheduling_latency*1000:.1f}ms")
                
                time.sleep(self.scheduling_interval)
                
            except Exception as e:
                logger.error(f"Scheduler loop error: {e}")
                time.sleep(1.0)
    
    def _process_pending_requests(self) -> int:
        """Process pending resource requests"""
        scheduled_count = 0
        
        # Get current cluster state
        self._update_cluster_state()
        
        # Process requests in priority order
        temp_queue = []
        
        while self.pending_requests:
            priority_score, submit_time, request = heapq.heappop(self.pending_requests)
            
            # Find best node for this request
            decision = self._find_optimal_placement(request)
            
            if decision:
                # Schedule the task
                success = self._schedule_task(decision)
                if success:
                    scheduled_count += 1
                    self.metrics['tasks_scheduled'] += 1
                    
                    # Record scheduling decision
                    self.scheduling_history.append({
                        'timestamp': time.time(),
                        'decision': decision,
                        'queue_time': time.time() - submit_time
                    })
                else:
                    # Failed to schedule, put back in queue
                    temp_queue.append((priority_score, submit_time, request))
            else:
                # No suitable placement found, keep in queue
                temp_queue.append((priority_score, submit_time, request))
        
        # Put unscheduled requests back
        for item in temp_queue:
            heapq.heappush(self.pending_requests, item)
        
        return scheduled_count
    
    def _find_optimal_placement(self, request: ResourceRequest) -> Optional[SchedulingDecision]:
        """Find optimal node placement for a request"""
        best_node = None
        best_score = -1.0
        
        for node_id, node_info in self.node_resources.items():
            # Check if node can satisfy resource requirements
            if not self._can_node_satisfy_request(node_id, request):
                continue
            
            # Calculate placement score
            score = self._calculate_placement_score(node_id, request)
            
            if score > best_score:
                best_score = score
                best_node = node_id
        
        if best_node:
            return SchedulingDecision(
                task_id=request.task_id,
                assigned_node=best_node,
                allocated_resources=request,
                estimated_start_time=time.time(),
                estimated_completion_time=time.time() + (request.estimated_duration or 3600)
            )
        
        return None
    
    def _can_node_satisfy_request(self, node_id: str, request: ResourceRequest) -> bool:
        """Check if a node can satisfy a resource request"""
        node_info = self.node_resources.get(node_id, {})
        
        if not node_info:
            return False
        
        # Check hard constraints
        checks = [
            node_info.get('available_cpu', 0) >= request.cpu_cores,
            node_info.get('available_memory', 0) >= request.memory_gb,
            node_info.get('available_gpu', 0) >= request.gpu_count,
            node_info.get('available_gpu_memory', 0) >= request.gpu_memory_gb
        ]
        
        # Check soft constraints (network, storage)
        if request.network_bandwidth_mbps > 0:
            checks.append(node_info.get('available_network', 100) >= request.network_bandwidth_mbps)
        
        if request.storage_gb > 0:
            checks.append(node_info.get('available_storage', 100) >= request.storage_gb)
        
        # Check node constraints
        if request.constraints:
            node_labels = node_info.get('labels', {})
            for key, value in request.constraints.items():
                if key not in node_labels or node_labels[key] != value:
                    checks.append(False)
        
        return all(checks)
    
    def _calculate_placement_score(self, node_id: str, request: ResourceRequest) -> float:
        """Calculate placement score for a node-request pair"""
        node_info = self.node_resources.get(node_id, {})
        
        scores = []
        
        # Resource fit score (how well resources match)
        cpu_fit = 1.0 - abs(node_info.get('available_cpu', 0) - request.cpu_cores) / max(node_info.get('total_cpu', 1), 1)
        memory_fit = 1.0 - abs(node_info.get('available_memory', 0) - request.memory_gb) / max(node_info.get('total_memory', 1), 1)
        gpu_fit = 1.0 if request.gpu_count == 0 else (node_info.get('available_gpu', 0) >= request.gpu_count)
        
        scores.extend([cpu_fit, memory_fit, gpu_fit])
        
        # Load balancing score
        cpu_utilization = 1.0 - (node_info.get('available_cpu', 0) / max(node_info.get('total_cpu', 1), 1))
        memory_utilization = 1.0 - (node_info.get('available_memory', 0) / max(node_info.get('total_memory', 1), 1))
        
        load_balance_score = 1.0 - max(cpu_utilization, memory_utilization)
        scores.append(load_balance_score * self.load_balancing_factor)
        
        # Performance prediction score
        predicted_cpu = self.predictor.predict_future_usage(node_id, ResourceType.CPU)
        predicted_memory = self.predictor.predict_future_usage(node_id, ResourceType.MEMORY)
        
        future_availability = 1.0 - max(predicted_cpu, predicted_memory)
        scores.append(future_availability * 0.2)
        
        # Cost efficiency score (if available)
        if 'cost_per_hour' in node_info:
            cost_efficiency = 1.0 / max(node_info['cost_per_hour'], 0.01)
            scores.append(cost_efficiency * 0.1)
        
        # Affinity/anti-affinity score
        if request.affinity:
            affinity_score = self._calculate_affinity_score(node_id, request.affinity)
            scores.append(affinity_score * 0.3)
        
        return np.mean(scores)
    
    def _calculate_affinity_score(self, node_id: str, affinity: Dict[str, Any]) -> float:
        """Calculate affinity score for node placement"""
        # Simplified affinity calculation
        node_info = self.node_resources.get(node_id, {})
        node_labels = node_info.get('labels', {})
        
        score = 0.0
        weight_sum = 0.0
        
        for rule, weight in affinity.items():
            if rule in node_labels:
                score += weight
            weight_sum += abs(weight)
        
        return score / max(weight_sum, 1.0)
    
    def _schedule_task(self, decision: SchedulingDecision) -> bool:
        """Actually schedule a task on a node"""
        try:
            # Reserve resources
            self._reserve_resources(decision.assigned_node, decision.allocated_resources)
            
            # Create Kubernetes job/pod
            success = self._create_k8s_workload(decision)
            
            if success:
                self.running_tasks[decision.task_id] = {
                    'decision': decision,
                    'start_time': time.time(),
                    'status': 'running'
                }
                
                logger.info(f"Task {decision.task_id} scheduled on {decision.assigned_node}")
                return True
            else:
                # Release reserved resources
                self._release_resources(decision.assigned_node, decision.allocated_resources)
                return False
                
        except Exception as e:
            logger.error(f"Failed to schedule task {decision.task_id}: {e}")
            return False
    
    def _reserve_resources(self, node_id: str, request: ResourceRequest):
        """Reserve resources on a node"""
        if node_id not in self.node_resources:
            return
        
        node = self.node_resources[node_id]
        node['available_cpu'] = max(0, node.get('available_cpu', 0) - request.cpu_cores)
        node['available_memory'] = max(0, node.get('available_memory', 0) - request.memory_gb)
        node['available_gpu'] = max(0, node.get('available_gpu', 0) - request.gpu_count)
        node['available_gpu_memory'] = max(0, node.get('available_gpu_memory', 0) - request.gpu_memory_gb)
    
    def _release_resources(self, node_id: str, request: ResourceRequest):
        """Release resources on a node"""
        if node_id not in self.node_resources:
            return
        
        node = self.node_resources[node_id]
        node['available_cpu'] = min(node.get('total_cpu', 0), 
                                   node.get('available_cpu', 0) + request.cpu_cores)
        node['available_memory'] = min(node.get('total_memory', 0),
                                      node.get('available_memory', 0) + request.memory_gb)
        node['available_gpu'] = min(node.get('total_gpu', 0),
                                   node.get('available_gpu', 0) + request.gpu_count)
        node['available_gpu_memory'] = min(node.get('total_gpu_memory', 0),
                                          node.get('available_gpu_memory', 0) + request.gpu_memory_gb)
    
    def _create_k8s_workload(self, decision: SchedulingDecision) -> bool:
        """Create Kubernetes workload for the scheduled task"""
        try:
            # This is a simplified example - in practice, you'd create
            # appropriate Kubernetes resources based on task type
            
            pod_manifest = {
                'apiVersion': 'v1',
                'kind': 'Pod',
                'metadata': {
                    'name': f"rl-task-{decision.task_id}",
                    'namespace': 'rl-training',
                    'labels': {
                        'task-id': decision.task_id,
                        'scheduled-by': 'intelligent-scheduler'
                    }
                },
                'spec': {
                    'nodeName': decision.assigned_node,
                    'containers': [{
                        'name': 'rl-worker',
                        'image': 'distributed-rl-platform:latest',
                        'resources': {
                            'requests': {
                                'cpu': str(decision.allocated_resources.cpu_cores),
                                'memory': f"{decision.allocated_resources.memory_gb}Gi"
                            },
                            'limits': {
                                'cpu': str(decision.allocated_resources.cpu_cores * 1.2),
                                'memory': f"{decision.allocated_resources.memory_gb * 1.2}Gi"
                            }
                        }
                    }],
                    'restartPolicy': 'OnFailure'
                }
            }
            
            # Add GPU resources if needed
            if decision.allocated_resources.gpu_count > 0:
                gpu_requests = {'nvidia.com/gpu': str(decision.allocated_resources.gpu_count)}
                pod_manifest['spec']['containers'][0]['resources']['requests'].update(gpu_requests)
                pod_manifest['spec']['containers'][0]['resources']['limits'].update(gpu_requests)
            
            # Create the pod
            self.k8s_client.create_namespaced_pod(
                namespace='rl-training',
                body=pod_manifest
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to create Kubernetes workload: {e}")
            return False
    
    def _check_preemption_opportunities(self) -> int:
        """Check for preemption opportunities to schedule higher priority tasks"""
        if not self.pending_requests:
            return 0
        
        preemption_count = 0
        
        # Get highest priority pending request
        highest_priority_request = min(self.pending_requests)[2]
        
        # Look for lower priority running tasks that can be preempted
        preemption_candidates = []
        
        for task_id, task_info in self.running_tasks.items():
            running_request = task_info['decision'].allocated_resources
            
            # Can only preempt lower priority tasks
            if (running_request.priority.value > highest_priority_request.priority.value and
                running_request.preemptible):
                
                preemption_candidates.append((task_id, task_info))
        
        # Sort by priority (lowest first) and runtime (shortest first)
        preemption_candidates.sort(
            key=lambda x: (x[1]['decision'].allocated_resources.priority.value,
                          time.time() - x[1]['start_time'])
        )
        
        # Try preemption
        for task_id, task_info in preemption_candidates:
            if self._preempt_task(task_id, task_info):
                preemption_count += 1
                # Try to schedule the waiting task
                if self._process_pending_requests() > 0:
                    break
        
        return preemption_count
    
    def _preempt_task(self, task_id: str, task_info: Dict[str, Any]) -> bool:
        """Preempt a running task"""
        try:
            # Delete Kubernetes pod
            self.k8s_client.delete_namespaced_pod(
                name=f"rl-task-{task_id}",
                namespace='rl-training'
            )
            
            # Release resources
            decision = task_info['decision']
            self._release_resources(decision.assigned_node, decision.allocated_resources)
            
            # Remove from running tasks
            del self.running_tasks[task_id]
            
            # Update metrics
            self.metrics['tasks_preempted'] += 1
            
            logger.info(f"Task {task_id} preempted")
            return True
            
        except Exception as e:
            logger.error(f"Failed to preempt task {task_id}: {e}")
            return False
    
    def _resource_monitor_loop(self):
        """Monitor cluster resource usage"""
        while self._running:
            try:
                self._update_cluster_state()
                self._update_resource_predictions()
                time.sleep(10.0)  # Update every 10 seconds
                
            except Exception as e:
                logger.error(f"Resource monitoring error: {e}")
                time.sleep(5.0)
    
    def _update_cluster_state(self):
        """Update current cluster resource state"""
        try:
            # Get node information
            nodes = self.k8s_client.list_node()
            
            for node in nodes.items:
                node_name = node.metadata.name
                
                # Extract resource information
                allocatable = node.status.allocatable or {}
                capacity = node.status.capacity or {}
                
                # Get current usage (simplified - in practice, use metrics server)
                cpu_allocatable = float(allocatable.get('cpu', '0').rstrip('m')) / 1000.0
                memory_allocatable = float(allocatable.get('memory', '0').rstrip('Ki')) / (1024**2)
                gpu_allocatable = int(allocatable.get('nvidia.com/gpu', '0'))
                
                # Update node resources
                self.node_resources[node_name] = {
                    'total_cpu': cpu_allocatable,
                    'total_memory': memory_allocatable,
                    'total_gpu': gpu_allocatable,
                    'available_cpu': cpu_allocatable * 0.8,  # Simplified
                    'available_memory': memory_allocatable * 0.8,
                    'available_gpu': gpu_allocatable,
                    'available_gpu_memory': gpu_allocatable * 16,  # Assume 16GB per GPU
                    'available_network': 1000,  # 1Gbps
                    'available_storage': 100,   # 100GB
                    'labels': node.metadata.labels or {},
                    'cost_per_hour': 1.0  # Default cost
                }
        
        except Exception as e:
            logger.error(f"Failed to update cluster state: {e}")
    
    def _update_resource_predictions(self):
        """Update resource usage predictions"""
        current_time = time.time()
        
        for node_id, node_info in self.node_resources.items():
            # Simulate resource usage updates
            # In practice, get from monitoring system
            
            cpu_usage = 1.0 - (node_info.get('available_cpu', 0) / 
                              max(node_info.get('total_cpu', 1), 1))
            memory_usage = 1.0 - (node_info.get('available_memory', 0) / 
                                 max(node_info.get('total_memory', 1), 1))
            
            self.predictor.update_usage(node_id, ResourceType.CPU, cpu_usage)
            self.predictor.update_usage(node_id, ResourceType.MEMORY, memory_usage)
            
            # Update metrics
            self.metrics['resource_utilization']['cpu'].append(cpu_usage)
            self.metrics['resource_utilization']['memory'].append(memory_usage)
    
    def get_scheduler_stats(self) -> Dict[str, Any]:
        """Get scheduler performance statistics"""
        return {
            'tasks_scheduled': self.metrics['tasks_scheduled'],
            'tasks_preempted': self.metrics['tasks_preempted'],
            'pending_requests': len(self.pending_requests),
            'running_tasks': len(self.running_tasks),
            'average_scheduling_latency_ms': (
                np.mean(self.metrics['scheduling_latency']) * 1000
                if self.metrics['scheduling_latency'] else 0
            ),
            'resource_utilization': {
                resource: {
                    'current': values[-1] if values else 0,
                    'average': np.mean(values) if values else 0,
                    'p95': np.percentile(values, 95) if values else 0
                }
                for resource, values in self.metrics['resource_utilization'].items()
            },
            'deadline_violations': self.metrics['deadline_violations']
        }


# Example usage
async def test_intelligent_scheduler():
    """Test the intelligent resource scheduler"""
    
    scheduler = IntelligentResourceScheduler()
    scheduler.start_scheduler()
    
    # Submit some test requests
    test_requests = [
        ResourceRequest(
            task_id="training-high-priority",
            priority=PriorityLevel.HIGH,
            cpu_cores=4.0,
            memory_gb=16.0,
            gpu_count=2,
            gpu_memory_gb=24.0,
            network_bandwidth_mbps=100.0,
            storage_gb=50.0,
            estimated_duration=3600,
            deadline=time.time() + 7200
        ),
        ResourceRequest(
            task_id="data-collection-medium",
            priority=PriorityLevel.MEDIUM,
            cpu_cores=2.0,
            memory_gb=8.0,
            gpu_count=0,
            gpu_memory_gb=0.0,
            network_bandwidth_mbps=50.0,
            storage_gb=20.0,
            estimated_duration=1800
        ),
        ResourceRequest(
            task_id="monitoring-low",
            priority=PriorityLevel.LOW,
            cpu_cores=1.0,
            memory_gb=2.0,
            gpu_count=0,
            gpu_memory_gb=0.0,
            network_bandwidth_mbps=10.0,
            storage_gb=5.0,
            estimated_duration=3600
        )
    ]
    
    for request in test_requests:
        scheduler.submit_request(request)
    
    # Wait for scheduling
    await asyncio.sleep(10)
    
    # Get stats
    stats = scheduler.get_scheduler_stats()
    print(f"Scheduler stats: {stats}")
    
    scheduler.stop_scheduler()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_intelligent_scheduler())