import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.env_context import EnvContext
from ray.rllib.utils.framework import try_import_torch
from ray.air.integrations.wandb import WandbLoggerCallback
from typing import Dict, Any, Optional
import yaml
import logging
import os
from datetime import datetime

torch, nn = try_import_torch()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DistributedRLTrainer:
    def __init__(self, config_path: str):
        self.config = self._load_config(config_path)
        self.ray_address = self.config['ray']['head_node']
        self.algorithm_config = None
        self.trainer = None
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def initialize_ray(self):
        try:
            ray.init(
                address=self.ray_address,
                namespace="rl-training",
                runtime_env={
                    "pip": ["gymnasium", "torch", "tensorflow"],
                    "env_vars": {
                        "OMP_NUM_THREADS": "1",
                        "CUDA_VISIBLE_DEVICES": "0,1,2,3"
                    }
                }
            )
            logger.info(f"Connected to Ray cluster at {self.ray_address}")
            logger.info(f"Available resources: {ray.available_resources()}")
        except Exception as e:
            logger.error(f"Failed to connect to Ray cluster: {e}")
            raise
    
    def setup_training(self):
        train_config = self.config['training']
        
        self.algorithm_config = (
            PPOConfig()
            .framework(train_config['framework'])
            .training(
                train_batch_size=train_config['train_batch_size'],
                sgd_minibatch_size=train_config['sgd_minibatch_size'],
                num_sgd_iter=train_config['num_sgd_iter'],
                lr=train_config['lr'],
                gamma=train_config['gamma'],
                lambda_=train_config['lambda'],
                clip_param=train_config['clip_param'],
                vf_loss_coeff=train_config['vf_loss_coeff'],
                entropy_coeff=train_config['entropy_coeff'],
            )
            .rollouts(
                num_rollout_workers=self.config['ray']['num_workers'],
                num_envs_per_worker=train_config['num_envs_per_worker'],
                rollout_fragment_length=train_config['rollout_fragment_length'],
                batch_mode="truncate_episodes",
            )
            .resources(
                num_gpus=self.config['ray']['num_gpus_per_worker'],
                num_cpus_per_worker=2,
                num_gpus_per_worker=1,
            )
            .environment(
                env="SimulationEnv",
                env_config={
                    "ros_config": self.config['simulation'],
                    "env_config": self.config['environment']
                }
            )
            .debugging(
                log_level=self.config['monitoring']['log_level'],
                seed=42
            )
            .callbacks(DistributedCallbacks)
        )
        
        logger.info("Training configuration setup complete")
    
    def train(self, num_iterations: int = 1000):
        checkpoint_dir = f"/checkpoints/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        result = tune.run(
            "PPO",
            config=self.algorithm_config.to_dict(),
            stop={"training_iteration": num_iterations},
            checkpoint_freq=self.config['monitoring']['checkpoint_freq'],
            checkpoint_at_end=True,
            local_dir=checkpoint_dir,
            callbacks=[
                WandbLoggerCallback(
                    project="distributed-rl-training",
                    api_key=os.getenv("WANDB_API_KEY"),
                    log_config=True
                )
            ],
            verbose=1,
            restore=os.getenv("RESTORE_CHECKPOINT"),
        )
        
        return result
    
    def distributed_training_loop(self):
        try:
            self.initialize_ray()
            self.setup_training()
            
            logger.info("Starting distributed training...")
            result = self.train()
            
            best_checkpoint = result.get_best_checkpoint(
                metric="episode_reward_mean",
                mode="max"
            )
            
            logger.info(f"Best checkpoint saved at: {best_checkpoint}")
            
            return best_checkpoint
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
        finally:
            ray.shutdown()


class DistributedCallbacks:
    def on_episode_start(self, *, worker, base_env, policies, episode, **kwargs):
        episode.user_data["ros_latency"] = []
        episode.user_data["simulation_steps"] = 0
    
    def on_episode_step(self, *, worker, base_env, policies, episode, **kwargs):
        episode.user_data["simulation_steps"] += 1
    
    def on_episode_end(self, *, worker, base_env, policies, episode, **kwargs):
        episode.custom_metrics["simulation_steps"] = episode.user_data["simulation_steps"]
        if episode.user_data["ros_latency"]:
            episode.custom_metrics["avg_ros_latency"] = sum(episode.user_data["ros_latency"]) / len(episode.user_data["ros_latency"])
    
    def on_train_result(self, *, algorithm, result, **kwargs):
        result["custom_metrics"]["cluster_utilization"] = ray.cluster_resources()
        result["custom_metrics"]["timestamp"] = datetime.now().isoformat()


if __name__ == "__main__":
    config_path = os.getenv("CONFIG_PATH", "/app/config/training_config.yaml")
    trainer = DistributedRLTrainer(config_path)
    trainer.distributed_training_loop()