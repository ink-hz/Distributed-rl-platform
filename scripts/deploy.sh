#!/bin/bash

set -e

NAMESPACE="rl-training"
CLUSTER_NAME="distributed-rl-cluster"
CONFIG_FILE="${1:-config/default_config.yaml}"

echo "=========================================="
echo "Distributed RL Platform Deployment Script"
echo "=========================================="

check_prerequisites() {
    echo "Checking prerequisites..."
    
    if ! command -v kubectl &> /dev/null; then
        echo "Error: kubectl not found. Please install kubectl."
        exit 1
    fi
    
    if ! command -v helm &> /dev/null; then
        echo "Error: helm not found. Please install helm."
        exit 1
    fi
    
    if ! kubectl cluster-info &> /dev/null; then
        echo "Error: Cannot connect to Kubernetes cluster."
        exit 1
    fi
    
    echo "✓ All prerequisites met"
}

create_namespace() {
    echo "Creating namespace..."
    kubectl create namespace $NAMESPACE --dry-run=client -o yaml | kubectl apply -f -
    echo "✓ Namespace $NAMESPACE created/verified"
}

install_ray_operator() {
    echo "Installing Ray operator..."
    
    helm repo add kuberay https://ray-project.github.io/kuberay-helm/
    helm repo update
    
    helm upgrade --install kuberay-operator kuberay/kuberay-operator \
        --namespace $NAMESPACE \
        --version 1.0.0 \
        --wait
    
    echo "✓ Ray operator installed"
}

create_storage() {
    echo "Creating persistent volumes..."
    
    cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rl-code-pvc
  namespace: $NAMESPACE
spec:
  accessModes:
    - ReadWriteMany
  resources:
    requests:
      storage: 10Gi
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rl-checkpoints-pvc
  namespace: $NAMESPACE
spec:
  accessModes:
    - ReadWriteMany
  resources:
    requests:
      storage: 50Gi
EOF
    
    echo "✓ Storage volumes created"
}

deploy_redis() {
    echo "Deploying Redis..."
    
    cat <<EOF | kubectl apply -f -
apiVersion: apps/v1
kind: Deployment
metadata:
  name: redis
  namespace: $NAMESPACE
spec:
  replicas: 1
  selector:
    matchLabels:
      app: redis
  template:
    metadata:
      labels:
        app: redis
    spec:
      containers:
      - name: redis
        image: redis:7-alpine
        ports:
        - containerPort: 6379
        resources:
          requests:
            memory: "256Mi"
            cpu: "100m"
          limits:
            memory: "512Mi"
            cpu: "200m"
---
apiVersion: v1
kind: Service
metadata:
  name: redis-service
  namespace: $NAMESPACE
spec:
  selector:
    app: redis
  ports:
  - port: 6379
    targetPort: 6379
EOF
    
    echo "✓ Redis deployed"
}

deploy_prometheus() {
    echo "Deploying Prometheus..."
    
    cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-config
  namespace: $NAMESPACE
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
    scrape_configs:
    - job_name: 'ray-cluster'
      static_configs:
      - targets: ['ray-head-service:8265']
    - job_name: 'training-metrics'
      static_configs:
      - targets: ['localhost:9090']
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: prometheus
  namespace: $NAMESPACE
spec:
  replicas: 1
  selector:
    matchLabels:
      app: prometheus
  template:
    metadata:
      labels:
        app: prometheus
    spec:
      containers:
      - name: prometheus
        image: prom/prometheus:latest
        ports:
        - containerPort: 9090
        volumeMounts:
        - name: config
          mountPath: /etc/prometheus
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "1Gi"
            cpu: "500m"
      volumes:
      - name: config
        configMap:
          name: prometheus-config
---
apiVersion: v1
kind: Service
metadata:
  name: prometheus-service
  namespace: $NAMESPACE
spec:
  selector:
    app: prometheus
  ports:
  - port: 9090
    targetPort: 9090
  type: ClusterIP
EOF
    
    echo "✓ Prometheus deployed"
}

deploy_ray_cluster() {
    echo "Deploying Ray cluster..."
    kubectl apply -f k8s/deployments/ray-cluster.yaml
    echo "✓ Ray cluster deployment initiated"
}

deploy_ros_bridge() {
    echo "Deploying ROS bridge..."
    kubectl apply -f k8s/deployments/ros-bridge.yaml
    echo "✓ ROS bridge deployed"
}

apply_configs() {
    echo "Applying configuration maps..."
    kubectl apply -f k8s/configmaps/
    echo "✓ Configurations applied"
}

wait_for_deployments() {
    echo "Waiting for deployments to be ready..."
    
    kubectl wait --for=condition=available --timeout=300s \
        deployment/redis \
        deployment/prometheus \
        -n $NAMESPACE
    
    echo "✓ All deployments ready"
}

create_ingress() {
    echo "Creating ingress rules..."
    
    cat <<EOF | kubectl apply -f -
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: rl-platform-ingress
  namespace: $NAMESPACE
  annotations:
    nginx.ingress.kubernetes.io/rewrite-target: /
spec:
  rules:
  - host: ray-dashboard.local
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: ray-head-service
            port:
              number: 8265
  - host: prometheus.local
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: prometheus-service
            port:
              number: 9090
EOF
    
    echo "✓ Ingress rules created"
}

print_status() {
    echo ""
    echo "=========================================="
    echo "Deployment Status"
    echo "=========================================="
    
    kubectl get pods -n $NAMESPACE
    
    echo ""
    echo "Services:"
    kubectl get svc -n $NAMESPACE
    
    echo ""
    echo "Access Points:"
    echo "- Ray Dashboard: http://ray-dashboard.local"
    echo "- Prometheus: http://prometheus.local"
    echo ""
    echo "To access services locally, run:"
    echo "  kubectl port-forward -n $NAMESPACE svc/ray-head-service 8265:8265"
    echo "  kubectl port-forward -n $NAMESPACE svc/prometheus-service 9090:9090"
}

main() {
    check_prerequisites
    create_namespace
    install_ray_operator
    create_storage
    deploy_redis
    deploy_prometheus
    apply_configs
    deploy_ray_cluster
    deploy_ros_bridge
    wait_for_deployments
    create_ingress
    print_status
    
    echo ""
    echo "✅ Deployment complete!"
}

main