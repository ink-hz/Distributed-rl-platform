#!/usr/bin/env python3

import os
import argparse
import logging
import socket
import time
from typing import Dict, Any, Optional
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.elastic.utils.data import ElasticDistributedSampler

import ray
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.env.env_context import EnvContext
from ray.air.callbacks.keras import Callback

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DistributedPyTorchTrainer:
    def __init__(self, args):
        self.args = args
        self.world_size = int(os.environ.get('WORLD_SIZE', 1))
        self.rank = int(os.environ.get('RANK', 0))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.master_addr = os.environ.get('MASTER_ADDR', 'localhost')
        self.master_port = os.environ.get('MASTER_PORT', '29500')
        
        self.device = torch.device(f'cuda:{self.local_rank}')
        torch.cuda.set_device(self.device)
        
        self._setup_distributed()
        self._setup_ray()
        
    def _setup_distributed(self):
        """Initialize distributed training process group"""
        try:
            dist.init_process_group(
                backend=self.args.backend,
                init_method=f'tcp://{self.master_addr}:{self.master_port}',
                world_size=self.world_size,
                rank=self.rank,
                timeout=torch.distributed.timedelta(seconds=60)
            )
            
            logger.info(f"Initialized process group - Rank: {self.rank}, World Size: {self.world_size}")
            
        except Exception as e:
            logger.error(f"Failed to initialize process group: {e}")
            raise
    
    def _setup_ray(self):
        """Setup Ray cluster connection optimized for distributed training"""
        ray_address = os.environ.get('RAY_ADDRESS', 'ray://ray-head-service:10001')
        
        runtime_env = {
            "pip": [
                "torch>=2.1.0",
                "torchvision>=0.16.0", 
                "ray[rllib]>=2.9.0",
                "gymnasium>=0.29.1"
            ],
            "env_vars": {
                "NCCL_ASYNC_ERROR_HANDLING": "1",
                "NCCL_TIMEOUT": "1800",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "CUDA_LAUNCH_BLOCKING": "1" if self.rank == 0 else "0"
            }
        }
        
        try:
            ray.init(
                address=ray_address,
                namespace="kubeflow-pytorch",
                runtime_env=runtime_env,
                logging_level=logging.INFO if self.rank == 0 else logging.ERROR,
                local_mode=False,
                ignore_reinit_error=True
            )
            
            if self.rank == 0:
                logger.info(f"Ray cluster connected: {ray.cluster_resources()}")
                
        except Exception as e:
            logger.error(f"Failed to connect to Ray cluster: {e}")
            # Fallback to local mode for development
            ray.init(local_mode=True, ignore_reinit_error=True)


class OptimizedPPOTrainer:
    def __init__(self, config: Dict[str, Any], distributed_trainer: DistributedPyTorchTrainer):
        self.config = config
        self.dt = distributed_trainer
        self.algorithm = None
        self.checkpoint_manager = CheckpointManager(self.dt.rank)
        
    def setup_algorithm(self):
        """Setup PPO algorithm with distributed optimization"""
        
        # Calculate optimal batch sizes based on world size
        global_batch_size = self.config.get('train_batch_size', 32768)
        local_batch_size = global_batch_size // self.dt.world_size
        
        # Adjust learning rate for distributed training
        base_lr = self.config.get('lr', 3e-4)
        scaled_lr = base_lr * (self.dt.world_size ** 0.5)  # Square root scaling
        
        ppo_config = (
            PPOConfig()
            .framework("torch")
            .training(
                train_batch_size=local_batch_size,
                sgd_minibatch_size=max(256, local_batch_size // 32),
                num_sgd_iter=self.config.get('num_sgd_iter', 30),
                lr=scaled_lr,
                lr_schedule=[
                    [0, scaled_lr],
                    [self.config.get('total_timesteps', 10000000), 0]
                ],
                gamma=self.config.get('gamma', 0.99),
                lambda_=self.config.get('lambda', 0.95),
                clip_param=self.config.get('clip_param', 0.2),
                entropy_coeff=self.config.get('entropy_coeff', 0.01),
                vf_loss_coeff=self.config.get('vf_loss_coeff', 1.0),
                grad_clip=self.config.get('grad_clip', 0.5),
                kl_target=self.config.get('kl_target', 0.01),
                model={
                    "fcnet_hiddens": [512, 512, 256],
                    "fcnet_activation": "relu",
                    "vf_share_layers": False,
                    "use_lstm": False,
                    "max_seq_len": 20,
                    "custom_model_config": {
                        "use_attention": True,
                        "attention_dim": 64
                    }
                }
            )
            .resources(
                num_gpus=1 if torch.cuda.is_available() else 0,
                num_cpus_per_worker=max(1, os.cpu_count() // 4),
                num_gpus_per_worker=0.25,
                placement_strategy="SPREAD"
            )
            .rollouts(
                num_rollout_workers=max(1, self.dt.world_size * 2),
                num_envs_per_worker=self.config.get('num_envs_per_worker', 8),
                rollout_fragment_length=self.config.get('rollout_fragment_length', 200),
                batch_mode="complete_episodes",
                enable_connectors=True,
                remote_worker_envs=True,
                remote_env_batch_wait_ms=10,  # Reduce latency
                sample_collector=DQNReplayBuffer,  # Use optimized buffer
            )
            .environment(
                env="MultiAgentSimulationEnv",
                env_config={
                    "num_envs": self.config.get('num_simulation_envs', 8),
                    "distributed": True,
                    "rank": self.dt.rank,
                    "world_size": self.dt.world_size,
                    "optimization": {
                        "async_sampling": True,
                        "prioritized_replay": True,
                        "compress_observations": True,
                        "lazy_eval": True
                    }
                }
            )
            .debugging(
                log_level="INFO" if self.dt.rank == 0 else "ERROR",
                seed=42 + self.dt.rank
            )
            .fault_tolerance(
                max_num_worker_restarts=5,
                delay_between_worker_restarts_s=1.0,
                restart_failed_sub_environments=True
            )
            .callbacks(DistributedTrainingCallbacks)
        )
        
        self.algorithm = ppo_config.build()
        logger.info(f"PPO algorithm initialized on rank {self.dt.rank}")
    
    def train_distributed(self, num_iterations: int = 1000):
        """Main distributed training loop"""
        if not self.algorithm:
            self.setup_algorithm()
        
        best_reward = float('-inf')
        
        for iteration in range(num_iterations):
            try:
                # Synchronize before each iteration
                if dist.is_initialized():
                    dist.barrier()
                
                # Train step
                result = self.algorithm.train()
                
                # Log metrics (only master)
                if self.dt.rank == 0:
                    episode_reward = result.get('episode_reward_mean', 0)
                    logger.info(
                        f"Iteration {iteration}: "
                        f"Reward: {episode_reward:.3f}, "
                        f"Loss: {result.get('info', {}).get('learner', {}).get('default_policy', {}).get('total_loss', 0):.6f}, "
                        f"Time: {result.get('time_total_s', 0):.2f}s"
                    )
                    
                    # Save best checkpoint
                    if episode_reward > best_reward:
                        best_reward = episode_reward
                        checkpoint = self.algorithm.save()
                        self.checkpoint_manager.save_best_checkpoint(checkpoint, episode_reward, iteration)
                
                # Periodic checkpoint (all workers)
                if iteration % 100 == 0:
                    checkpoint = self.algorithm.save()
                    self.checkpoint_manager.save_checkpoint(checkpoint, iteration)
                
                # Early stopping condition
                if result.get('episode_reward_mean', 0) > self.config.get('target_reward', 1000):
                    logger.info(f"Target reward achieved on rank {self.dt.rank}!")
                    break
                
            except Exception as e:
                logger.error(f"Training error on rank {self.dt.rank}: {e}")
                if iteration > 10:  # Allow some failures at start
                    break
        
        if self.dt.rank == 0:
            logger.info("Training completed!")
        
        # Cleanup
        self.algorithm.stop()


class CheckpointManager:
    def __init__(self, rank: int):
        self.rank = rank
        self.checkpoint_dir = "/checkpoints"
        os.makedirs(self.checkpoint_dir, exist_ok=True)
    
    def save_checkpoint(self, checkpoint_path: str, iteration: int):
        """Save regular checkpoint"""
        if self.rank == 0:  # Only master saves checkpoints
            import shutil
            dest = os.path.join(self.checkpoint_dir, f"checkpoint_{iteration}")
            shutil.copytree(checkpoint_path, dest, dirs_exist_ok=True)
            logger.info(f"Checkpoint saved: {dest}")
    
    def save_best_checkpoint(self, checkpoint_path: str, reward: float, iteration: int):
        """Save best performing checkpoint"""
        if self.rank == 0:
            import shutil
            dest = os.path.join(self.checkpoint_dir, "best_checkpoint")
            shutil.copytree(checkpoint_path, dest, dirs_exist_ok=True)
            
            # Save metadata
            metadata = {
                'reward': reward,
                'iteration': iteration,
                'timestamp': time.time()
            }
            with open(os.path.join(dest, 'metadata.json'), 'w') as f:
                import json
                json.dump(metadata, f)
            
            logger.info(f"Best checkpoint updated: {dest} (reward: {reward:.3f})")


class DistributedTrainingCallbacks(Callback):
    def on_train_result(self, *, algorithm, result, **kwargs):
        """Custom callback for distributed training metrics"""
        if dist.is_initialized():
            # Gather metrics from all workers
            metrics = {
                'episode_reward_mean': result.get('episode_reward_mean', 0),
                'episodes_this_iter': result.get('episodes_this_iter', 0),
                'timesteps_this_iter': result.get('timesteps_this_iter', 0)
            }
            
            # Average metrics across workers
            for key, value in metrics.items():
                tensor = torch.tensor([value], dtype=torch.float32, device=torch.device('cuda'))
                dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
                result[f'distributed_{key}'] = tensor.item()


def main():
    parser = argparse.ArgumentParser(description="Distributed RL Training with PyTorch")
    parser.add_argument('--backend', default='nccl', help='Distributed backend')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size per worker')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--config', type=str, help='Training configuration file')
    
    args = parser.parse_args()
    
    # Initialize distributed trainer
    distributed_trainer = DistributedPyTorchTrainer(args)
    
    # Load configuration
    config = {
        'train_batch_size': args.batch_size * distributed_trainer.world_size,
        'lr': args.lr,
        'num_sgd_iter': 30,
        'gamma': 0.99,
        'lambda': 0.95,
        'clip_param': 0.2,
        'entropy_coeff': 0.01,
        'vf_loss_coeff': 1.0,
        'grad_clip': 0.5,
        'kl_target': 0.01,
        'num_envs_per_worker': 8,
        'rollout_fragment_length': 200,
        'num_simulation_envs': 8,
        'target_reward': 1000,
        'total_timesteps': 10000000
    }
    
    if args.config:
        import yaml
        with open(args.config, 'r') as f:
            file_config = yaml.safe_load(f)
        config.update(file_config.get('training', {}))
    
    # Initialize and start training
    trainer = OptimizedPPOTrainer(config, distributed_trainer)
    trainer.train_distributed(args.epochs)
    
    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()
    
    ray.shutdown()


if __name__ == "__main__":
    main()