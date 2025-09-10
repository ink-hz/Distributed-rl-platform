import asyncio
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import kubernetes
from kubernetes import client, config, watch
import yaml
import json
import redis
import pickle
from prometheus_client import Counter, Gauge, Histogram, start_http_server
import ray
from ray.util.state import list_actors, list_tasks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingJob:
    job_id: str
    name: str
    status: str
    config: Dict[str, Any]
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    checkpoints: List[str] = field(default_factory=list)
    error_message: Optional[str] = None


class DistributedTrainingManager:
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.jobs: Dict[str, TrainingJob] = {}
        self.k8s_client = None
        self.redis_client = None
        self.ray_address = None
        
        self._setup_metrics()
        self._initialize_clients()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _setup_metrics(self):
        self.job_counter = Counter('training_jobs_total', 'Total number of training jobs')
        self.active_jobs = Gauge('training_jobs_active', 'Number of active training jobs')
        self.job_duration = Histogram('training_job_duration_seconds', 'Training job duration')
        self.resource_utilization = Gauge('resource_utilization', 'Resource utilization', ['resource_type'])
        self.training_loss = Gauge('training_loss', 'Current training loss', ['job_id'])
        self.episode_reward = Gauge('episode_reward_mean', 'Mean episode reward', ['job_id'])
        
        start_http_server(self.config.get('prometheus_port', 9090))
    
    def _initialize_clients(self):
        try:
            config.load_incluster_config()
        except:
            config.load_kube_config()
        
        self.k8s_client = client.ApiClient()
        self.v1 = client.CoreV1Api(self.k8s_client)
        self.apps_v1 = client.AppsV1Api(self.k8s_client)
        self.batch_v1 = client.BatchV1Api(self.k8s_client)
        
        redis_host = self.config.get('redis_host', 'redis-service')
        redis_port = self.config.get('redis_port', 6379)
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, db=0)
        
        self.ray_address = self.config.get('ray_address', 'ray://ray-head-service:10001')
        
        logger.info("Initialized Kubernetes and Redis clients")
    
    async def create_training_job(self, job_config: Dict[str, Any]) -> TrainingJob:
        job_id = f"rl-training-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
        job = TrainingJob(
            job_id=job_id,
            name=job_config.get('name', 'unnamed'),
            status='pending',
            config=job_config,
            created_at=datetime.now()
        )
        
        self.jobs[job_id] = job
        self.job_counter.inc()
        
        await self._deploy_training_resources(job)
        
        return job
    
    async def _deploy_training_resources(self, job: TrainingJob):
        try:
            job.status = 'deploying'
            job.started_at = datetime.now()
            
            await self._create_config_map(job)
            
            await self._scale_ray_workers(job.config.get('num_workers', 3))
            
            await self._deploy_simulation_environments(job)
            
            await self._start_training_process(job)
            
            job.status = 'running'
            self.active_jobs.inc()
            
            logger.info(f"Successfully deployed training job {job.job_id}")
            
        except Exception as e:
            job.status = 'failed'
            job.error_message = str(e)
            logger.error(f"Failed to deploy training job {job.job_id}: {e}")
            raise
    
    async def _create_config_map(self, job: TrainingJob):
        config_map = client.V1ConfigMap(
            metadata=client.V1ObjectMeta(
                name=f"{job.job_id}-config",
                namespace="rl-training"
            ),
            data={
                'training_config.yaml': yaml.dump(job.config),
                'job_id': job.job_id
            }
        )
        
        try:
            self.v1.create_namespaced_config_map(
                namespace="rl-training",
                body=config_map
            )
        except client.exceptions.ApiException as e:
            if e.status != 409:
                raise
    
    async def _scale_ray_workers(self, num_workers: int):
        patch_body = {
            'spec': {
                'workerGroupSpecs': [{
                    'replicas': num_workers,
                    'minReplicas': 1,
                    'maxReplicas': num_workers * 2
                }]
            }
        }
        
        try:
            self.apps_v1.patch_namespaced_deployment_scale(
                name='ray-cluster-worker',
                namespace='rl-training',
                body=patch_body
            )
            
            await self._wait_for_workers(num_workers)
            
        except client.exceptions.ApiException as e:
            logger.warning(f"Could not scale Ray workers: {e}")
    
    async def _wait_for_workers(self, expected_count: int, timeout: int = 300):
        start_time = asyncio.get_event_loop().time()
        
        while asyncio.get_event_loop().time() - start_time < timeout:
            try:
                ray.init(address=self.ray_address, ignore_reinit_error=True)
                resources = ray.available_resources()
                
                current_workers = resources.get('CPU', 0) // 2
                
                if current_workers >= expected_count:
                    logger.info(f"Ray cluster has {current_workers} workers available")
                    return
                
            except Exception as e:
                logger.warning(f"Waiting for Ray workers: {e}")
            
            await asyncio.sleep(5)
        
        raise TimeoutError(f"Ray workers did not scale to {expected_count} within {timeout} seconds")
    
    async def _deploy_simulation_environments(self, job: TrainingJob):
        num_envs = job.config.get('num_simulation_envs', 4)
        
        for i in range(num_envs):
            deployment = client.V1Deployment(
                metadata=client.V1ObjectMeta(
                    name=f"{job.job_id}-sim-{i}",
                    namespace="rl-training"
                ),
                spec=client.V1DeploymentSpec(
                    replicas=1,
                    selector=client.V1LabelSelector(
                        match_labels={"app": f"{job.job_id}-sim-{i}"}
                    ),
                    template=client.V1PodTemplateSpec(
                        metadata=client.V1ObjectMeta(
                            labels={"app": f"{job.job_id}-sim-{i}"}
                        ),
                        spec=client.V1PodSpec(
                            containers=[
                                client.V1Container(
                                    name="simulation",
                                    image=job.config.get('simulation_image', 'osrf/ros:humble-desktop'),
                                    command=["/bin/bash", "-c"],
                                    args=[f"python3 /app/simulation/adapters/gazebo_adapter.py"],
                                    env=[
                                        client.V1EnvVar(name="JOB_ID", value=job.job_id),
                                        client.V1EnvVar(name="SIM_ID", value=str(i)),
                                        client.V1EnvVar(name="ROS_DOMAIN_ID", value=str(42 + i))
                                    ],
                                    resources=client.V1ResourceRequirements(
                                        requests={"cpu": "2", "memory": "4Gi"},
                                        limits={"cpu": "4", "memory": "8Gi"}
                                    ),
                                    volume_mounts=[
                                        client.V1VolumeMount(
                                            name="app-code",
                                            mount_path="/app"
                                        )
                                    ]
                                )
                            ],
                            volumes=[
                                client.V1Volume(
                                    name="app-code",
                                    persistent_volume_claim=client.V1PersistentVolumeClaimVolumeSource(
                                        claim_name="rl-code-pvc"
                                    )
                                )
                            ]
                        )
                    )
                )
            )
            
            try:
                self.apps_v1.create_namespaced_deployment(
                    namespace="rl-training",
                    body=deployment
                )
            except client.exceptions.ApiException as e:
                if e.status != 409:
                    raise
    
    async def _start_training_process(self, job: TrainingJob):
        training_job = client.V1Job(
            metadata=client.V1ObjectMeta(
                name=f"{job.job_id}-trainer",
                namespace="rl-training"
            ),
            spec=client.V1JobSpec(
                template=client.V1PodTemplateSpec(
                    spec=client.V1PodSpec(
                        restart_policy="OnFailure",
                        containers=[
                            client.V1Container(
                                name="trainer",
                                image="rayproject/ray:2.9.0-py310-gpu",
                                command=["python"],
                                args=["/app/ray/training/distributed_trainer.py"],
                                env=[
                                    client.V1EnvVar(name="JOB_ID", value=job.job_id),
                                    client.V1EnvVar(
                                        name="CONFIG_PATH",
                                        value=f"/config/training_config.yaml"
                                    ),
                                    client.V1EnvVar(
                                        name="RAY_ADDRESS",
                                        value=self.ray_address
                                    )
                                ],
                                resources=client.V1ResourceRequirements(
                                    requests={
                                        "cpu": "4",
                                        "memory": "8Gi",
                                        "nvidia.com/gpu": "1"
                                    },
                                    limits={
                                        "cpu": "8",
                                        "memory": "16Gi",
                                        "nvidia.com/gpu": "1"
                                    }
                                ),
                                volume_mounts=[
                                    client.V1VolumeMount(
                                        name="app-code",
                                        mount_path="/app"
                                    ),
                                    client.V1VolumeMount(
                                        name="config",
                                        mount_path="/config"
                                    )
                                ]
                            )
                        ],
                        volumes=[
                            client.V1Volume(
                                name="app-code",
                                persistent_volume_claim=client.V1PersistentVolumeClaimVolumeSource(
                                    claim_name="rl-code-pvc"
                                )
                            ),
                            client.V1Volume(
                                name="config",
                                config_map=client.V1ConfigMapVolumeSource(
                                    name=f"{job.job_id}-config"
                                )
                            )
                        ]
                    )
                )
            )
        )
        
        self.batch_v1.create_namespaced_job(
            namespace="rl-training",
            body=training_job
        )
    
    async def monitor_jobs(self):
        while True:
            for job_id, job in self.jobs.items():
                if job.status == 'running':
                    await self._update_job_metrics(job)
                    await self._check_job_status(job)
            
            await self._update_cluster_metrics()
            await asyncio.sleep(30)
    
    async def _update_job_metrics(self, job: TrainingJob):
        try:
            metrics_key = f"metrics:{job.job_id}"
            metrics_data = self.redis_client.get(metrics_key)
            
            if metrics_data:
                metrics = pickle.loads(metrics_data)
                job.metrics.update(metrics)
                
                if 'loss' in metrics:
                    self.training_loss.labels(job_id=job.job_id).set(metrics['loss'])
                
                if 'episode_reward_mean' in metrics:
                    self.episode_reward.labels(job_id=job.job_id).set(metrics['episode_reward_mean'])
        
        except Exception as e:
            logger.error(f"Failed to update metrics for job {job.job_id}: {e}")
    
    async def _check_job_status(self, job: TrainingJob):
        try:
            k8s_job = self.batch_v1.read_namespaced_job_status(
                name=f"{job.job_id}-trainer",
                namespace="rl-training"
            )
            
            if k8s_job.status.succeeded:
                job.status = 'completed'
                job.completed_at = datetime.now()
                self.active_jobs.dec()
                
                duration = (job.completed_at - job.started_at).total_seconds()
                self.job_duration.observe(duration)
                
                logger.info(f"Job {job.job_id} completed successfully")
            
            elif k8s_job.status.failed:
                job.status = 'failed'
                job.completed_at = datetime.now()
                self.active_jobs.dec()
                
                if k8s_job.status.conditions:
                    job.error_message = k8s_job.status.conditions[-1].message
                
                logger.error(f"Job {job.job_id} failed: {job.error_message}")
        
        except client.exceptions.ApiException as e:
            if e.status != 404:
                logger.error(f"Failed to check job status: {e}")
    
    async def _update_cluster_metrics(self):
        try:
            ray.init(address=self.ray_address, ignore_reinit_error=True)
            resources = ray.available_resources()
            
            self.resource_utilization.labels(resource_type='cpu').set(
                resources.get('CPU', 0)
            )
            self.resource_utilization.labels(resource_type='gpu').set(
                resources.get('GPU', 0)
            )
            self.resource_utilization.labels(resource_type='memory').set(
                resources.get('memory', 0) / (1024**3)
            )
            
        except Exception as e:
            logger.error(f"Failed to update cluster metrics: {e}")
    
    async def cleanup_job(self, job_id: str):
        if job_id not in self.jobs:
            return
        
        job = self.jobs[job_id]
        
        try:
            self.batch_v1.delete_namespaced_job(
                name=f"{job.job_id}-trainer",
                namespace="rl-training"
            )
        except:
            pass
        
        num_envs = job.config.get('num_simulation_envs', 4)
        for i in range(num_envs):
            try:
                self.apps_v1.delete_namespaced_deployment(
                    name=f"{job.job_id}-sim-{i}",
                    namespace="rl-training"
                )
            except:
                pass
        
        try:
            self.v1.delete_namespaced_config_map(
                name=f"{job.job_id}-config",
                namespace="rl-training"
            )
        except:
            pass
        
        del self.jobs[job_id]
        logger.info(f"Cleaned up resources for job {job_id}")


async def main():
    manager = DistributedTrainingManager("/config/manager_config.yaml")
    
    monitor_task = asyncio.create_task(manager.monitor_jobs())
    
    await asyncio.gather(monitor_task)


if __name__ == "__main__":
    asyncio.run(main())