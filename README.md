# Distributed RL Training Platform

基于 Kubernetes、Ray 和 ROS 的分布式强化学习训练平台

## 项目概述

本平台提供了一个完整的分布式强化学习训练解决方案，能够同时在多个仿真环境中采集数据，并进行大规模分布式模型训练。

### 核心特性

- **分布式训练**: 基于 Ray RLlib 的可扩展训练架构
- **多环境仿真**: 支持并行运行多个 Gazebo/ROS2 仿真实例
- **自动扩缩容**: Kubernetes 原生的资源管理和自动扩展
- **实时监控**: Prometheus + Grafana 的完整监控栈
- **高效通信**: ZMQ + MessagePack 优化的低延迟通信
- **容错设计**: 支持训练中断恢复和检查点管理

## 系统架构

```
┌─────────────────────────────────────────────────┐
│                 Kubernetes Cluster               │
├─────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐            │
│  │  Ray Head    │  │ Ray Workers  │            │
│  │   (Master)   │  │  (GPU/CPU)   │            │
│  └──────────────┘  └──────────────┘            │
│         │                 │                     │
│  ┌──────────────────────────────────┐          │
│  │      Training Orchestrator        │          │
│  └──────────────────────────────────┘          │
│         │                 │                     │
│  ┌──────────────┐  ┌──────────────┐            │
│  │  ROS Bridge  │  │  Simulation   │            │
│  │    Nodes     │  │ Environments  │            │
│  └──────────────┘  └──────────────┘            │
│         │                 │                     │
│  ┌──────────────────────────────────┐          │
│  │    Monitoring & Logging Stack     │          │
│  └──────────────────────────────────┘          │
└─────────────────────────────────────────────────┘
```

## 技术栈

- **容器编排**: Kubernetes 1.28+
- **分布式训练**: Ray 2.9.0, RLlib
- **深度学习**: PyTorch 2.1.0, TensorFlow 2.15.0
- **仿真环境**: ROS 2 Humble, Gazebo
- **通信**: ZMQ, gRPC, MessagePack
- **监控**: Prometheus, Grafana, Tensorboard
- **存储**: Redis, Persistent Volumes

## 快速开始

### 前置要求

- Kubernetes 集群 (支持 GPU)
- kubectl 和 helm 已安装
- Python 3.10+
- Docker

### 安装步骤

1. **克隆仓库**
```bash
git clone <repository>
cd distributed-rl-platform
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **部署平台**
```bash
chmod +x scripts/deploy.sh
./scripts/deploy.sh
```

4. **验证部署**
```bash
kubectl get pods -n rl-training
kubectl port-forward -n rl-training svc/ray-head-service 8265:8265
```

访问 http://localhost:8265 查看 Ray Dashboard

## 使用指南

### 启动训练任务

```python
from ray.training.distributed_trainer import DistributedRLTrainer

# 加载配置
trainer = DistributedRLTrainer("config/default_config.yaml")

# 启动分布式训练
trainer.distributed_training_loop()
```

### 自定义环境

在 `ray/environments/` 目录下创建新的环境类：

```python
class CustomEnv(SimulationEnv):
    def __init__(self, env_config):
        super().__init__(env_config)
        # 自定义初始化
    
    def step(self, action):
        # 实现环境步进逻辑
        pass
```

### 配置说明

主要配置文件位于 `config/default_config.yaml`：

- **训练参数**: 算法、批量大小、学习率等
- **环境设置**: 观察空间、动作空间、奖励设置
- **资源配置**: CPU、GPU、内存分配
- **通信设置**: 端口、超时、缓冲区大小

## 项目结构

```
distributed-rl-platform/
├── k8s/                    # Kubernetes 配置文件
│   ├── deployments/        # 部署配置
│   ├── services/           # 服务定义
│   └── configmaps/         # 配置映射
├── ray/                    # Ray/RLlib 相关代码
│   ├── training/           # 训练模块
│   ├── environments/       # 环境定义
│   └── policies/           # 策略实现
├── ros2/                   # ROS2 节点和接口
│   ├── nodes/              # ROS2 节点
│   └── interfaces/         # 消息定义
├── simulation/             # 仿真环境适配器
│   ├── adapters/           # Gazebo 适配器
│   └── environments/       # 环境配置
├── orchestrator/           # 训练编排器
│   ├── manager/            # 任务管理
│   └── monitor/            # 监控收集
├── config/                 # 配置文件
├── scripts/                # 部署和工具脚本
└── tests/                  # 测试代码
```

## 性能优化

### 网络优化
- 使用 MessagePack 进行高效序列化
- ZMQ 实现低延迟通信
- 批量消息处理减少网络开销

### 资源优化
- 动态 GPU 分配
- 共享内存优化
- 对象存储内存管理

### 训练优化
- 异步采样和训练
- 梯度累积
- 混合精度训练

## 监控和调试

### Prometheus 指标

- 训练损失和奖励
- 资源利用率
- 通信延迟
- 仿真步进时间

### 日志查看

```bash
# 查看训练日志
kubectl logs -n rl-training -l app=trainer -f

# 查看 Ray 日志
kubectl exec -n rl-training ray-head-xxxx -- ray logs
```

### Tensorboard

```bash
kubectl port-forward -n rl-training svc/tensorboard 6006:6006
```

访问 http://localhost:6006

## 故障排除

### Ray 集群连接失败
```bash
# 检查 Ray 服务状态
kubectl get pods -n rl-training | grep ray

# 查看 Ray head 日志
kubectl logs -n rl-training ray-head-xxxx
```

### ROS 通信问题
```bash
# 检查 ROS 域 ID
echo $ROS_DOMAIN_ID

# 验证 ROS 桥接节点
kubectl logs -n rl-training -l app=ros-bridge
```

## 贡献指南

欢迎提交 Issue 和 Pull Request！

## 许可证

MIT License