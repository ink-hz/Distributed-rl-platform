FROM rayproject/ray:2.9.0-py310-gpu

LABEL maintainer="Distributed RL Platform"
LABEL description="Distributed Reinforcement Learning Training Platform"

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble
ENV PYTHONPATH=/app:$PYTHONPATH

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    git \
    software-properties-common \
    lsb-release \
    gnupg2 \
    build-essential \
    cmake \
    pkg-config \
    libeigen3-dev \
    libboost-all-dev \
    libyaml-cpp-dev \
    libzmq3-dev \
    libprotobuf-dev \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

# Install ROS 2 Humble
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | tee /etc/apt/sources.list.d/ros2.list > /dev/null \
    && apt-get update \
    && apt-get install -y \
        ros-${ROS_DISTRO}-desktop \
        ros-${ROS_DISTRO}-gazebo-ros-pkgs \
        ros-${ROS_DISTRO}-cv-bridge \
        ros-${ROS_DISTRO}-sensor-msgs \
        ros-${ROS_DISTRO}-geometry-msgs \
        ros-${ROS_DISTRO}-std-msgs \
        ros-${ROS_DISTRO}-rmw-cyclonedx-cpp \
        python3-colcon-common-extensions \
        python3-rosdep \
    && rm -rf /var/lib/apt/lists/*

# Initialize rosdep
RUN rosdep init && rosdep update

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install additional dependencies for NVIDIA support
RUN pip install --no-cache-dir \
    pynvml==11.5.0 \
    nvidia-ml-py3==7.352.0

# Copy source code
COPY ray/ /app/ray/
COPY ros2/ /app/ros2/
COPY simulation/ /app/simulation/
COPY orchestrator/ /app/orchestrator/
COPY config/ /app/config/

# Setup ROS 2 environment
RUN echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >> ~/.bashrc
RUN echo "export ROS_DOMAIN_ID=42" >> ~/.bashrc
RUN echo "export RMW_IMPLEMENTATION=rmw_cyclonedx_cpp" >> ~/.bashrc

# Create directories for checkpoints and logs
RUN mkdir -p /checkpoints /logs /data

# Set permissions
RUN chmod +x /app/ros2/nodes/*.py
RUN chmod +x /app/orchestrator/manager/*.py

# Expose ports
EXPOSE 6379 8265 10001 5555 5556 9090 6006

# Default command
CMD ["bash", "-c", "source /opt/ros/humble/setup.bash && python -m ray.training.distributed_trainer"]