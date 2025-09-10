#!/usr/bin/env python3

import asyncio
import time
import numpy as np
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass, field
from collections import deque, defaultdict
import logging
import threading
import queue
from enum import Enum
import statistics

logger = logging.getLogger(__name__)


class NetworkCondition(Enum):
    EXCELLENT = "excellent"  # <1ms latency, >100Mbps
    GOOD = "good"           # <10ms latency, >10Mbps  
    FAIR = "fair"           # <50ms latency, >1Mbps
    POOR = "poor"           # >50ms latency, <1Mbps


@dataclass
class NetworkMetrics:
    latency_ms: float
    bandwidth_mbps: float
    packet_loss_rate: float
    jitter_ms: float
    condition: NetworkCondition
    timestamp: float = field(default_factory=time.time)


@dataclass
class AdaptationStrategy:
    compression_level: int
    batch_size: int
    send_frequency_hz: float
    quality_reduction: float
    use_prediction: bool
    priority_filtering: bool


class NetworkMonitor:
    """Continuous network condition monitoring"""
    
    def __init__(self, 
                 measurement_interval: float = 1.0,
                 history_size: int = 100):
        
        self.measurement_interval = measurement_interval
        self.history_size = history_size
        
        self.latency_history = deque(maxlen=history_size)
        self.bandwidth_history = deque(maxlen=history_size)
        self.loss_history = deque(maxlen=history_size)
        
        self.current_metrics = NetworkMetrics(0, 0, 0, 0, NetworkCondition.GOOD)
        self.callbacks = []
        
        self._running = False
        self._monitor_thread = None
    
    def start_monitoring(self):
        """Start continuous network monitoring"""
        if self._running:
            return
        
        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("Network monitoring started")
    
    def stop_monitoring(self):
        """Stop network monitoring"""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self._running:
            try:
                # Measure network conditions
                latency = self._measure_latency()
                bandwidth = self._measure_bandwidth()
                packet_loss = self._measure_packet_loss()
                jitter = self._calculate_jitter()
                
                # Update history
                self.latency_history.append(latency)
                self.bandwidth_history.append(bandwidth)
                self.loss_history.append(packet_loss)
                
                # Determine network condition
                condition = self._classify_condition(latency, bandwidth, packet_loss)
                
                # Update metrics
                self.current_metrics = NetworkMetrics(
                    latency_ms=latency,
                    bandwidth_mbps=bandwidth,
                    packet_loss_rate=packet_loss,
                    jitter_ms=jitter,
                    condition=condition
                )
                
                # Notify callbacks
                for callback in self.callbacks:
                    try:
                        callback(self.current_metrics)
                    except Exception as e:
                        logger.error(f"Callback error: {e}")
                
                time.sleep(self.measurement_interval)
                
            except Exception as e:
                logger.error(f"Network monitoring error: {e}")
                time.sleep(1.0)
    
    def _measure_latency(self) -> float:
        """Measure current network latency"""
        # Simple ping-like measurement
        # In production, use actual network probes
        return max(0.5, np.random.normal(5.0, 2.0))
    
    def _measure_bandwidth(self) -> float:
        """Measure current bandwidth"""
        # Simulate bandwidth measurement
        # In production, use actual throughput tests
        return max(10.0, np.random.normal(50.0, 15.0))
    
    def _measure_packet_loss(self) -> float:
        """Measure packet loss rate"""
        # Simulate packet loss measurement
        return max(0.0, min(1.0, np.random.exponential(0.01)))
    
    def _calculate_jitter(self) -> float:
        """Calculate network jitter"""
        if len(self.latency_history) < 2:
            return 0.0
        
        diffs = np.diff(list(self.latency_history)[-10:])  # Last 10 samples
        return float(np.std(diffs)) if len(diffs) > 0 else 0.0
    
    def _classify_condition(self, latency: float, bandwidth: float, loss: float) -> NetworkCondition:
        """Classify network condition based on metrics"""
        if latency < 1.0 and bandwidth > 100 and loss < 0.001:
            return NetworkCondition.EXCELLENT
        elif latency < 10.0 and bandwidth > 10 and loss < 0.01:
            return NetworkCondition.GOOD
        elif latency < 50.0 and bandwidth > 1 and loss < 0.05:
            return NetworkCondition.FAIR
        else:
            return NetworkCondition.POOR
    
    def add_callback(self, callback: Callable[[NetworkMetrics], None]):
        """Add callback for network condition changes"""
        self.callbacks.append(callback)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get network statistics"""
        if not self.latency_history:
            return {}
        
        return {
            'latency': {
                'current': self.current_metrics.latency_ms,
                'avg': statistics.mean(self.latency_history),
                'p95': np.percentile(self.latency_history, 95),
                'p99': np.percentile(self.latency_history, 99)
            },
            'bandwidth': {
                'current': self.current_metrics.bandwidth_mbps,
                'avg': statistics.mean(self.bandwidth_history),
                'min': min(self.bandwidth_history),
                'max': max(self.bandwidth_history)
            },
            'packet_loss': {
                'current': self.current_metrics.packet_loss_rate,
                'avg': statistics.mean(self.loss_history)
            },
            'jitter': self.current_metrics.jitter_ms,
            'condition': self.current_metrics.condition.value
        }


class AdaptiveCommunicationManager:
    """Manages adaptive communication based on network conditions"""
    
    def __init__(self):
        self.monitor = NetworkMonitor()
        self.strategies = self._define_strategies()
        self.current_strategy = self.strategies[NetworkCondition.GOOD]
        
        self.adaptation_history = deque(maxlen=1000)
        self.performance_metrics = defaultdict(list)
        
        # Setup monitoring callback
        self.monitor.add_callback(self._on_network_change)
        self.monitor.start_monitoring()
        
        logger.info("Adaptive communication manager initialized")
    
    def _define_strategies(self) -> Dict[NetworkCondition, AdaptationStrategy]:
        """Define adaptation strategies for different network conditions"""
        return {
            NetworkCondition.EXCELLENT: AdaptationStrategy(
                compression_level=1,      # Minimal compression
                batch_size=1,            # Send immediately
                send_frequency_hz=100.0, # High frequency
                quality_reduction=0.0,   # No quality reduction
                use_prediction=False,    # No need for prediction
                priority_filtering=False  # Send everything
            ),
            NetworkCondition.GOOD: AdaptationStrategy(
                compression_level=3,
                batch_size=4,
                send_frequency_hz=50.0,
                quality_reduction=0.1,
                use_prediction=True,
                priority_filtering=False
            ),
            NetworkCondition.FAIR: AdaptationStrategy(
                compression_level=6,
                batch_size=16,
                send_frequency_hz=20.0,
                quality_reduction=0.3,
                use_prediction=True,
                priority_filtering=True
            ),
            NetworkCondition.POOR: AdaptationStrategy(
                compression_level=9,      # Maximum compression
                batch_size=64,           # Large batches
                send_frequency_hz=5.0,   # Low frequency
                quality_reduction=0.5,   # Significant reduction
                use_prediction=True,     # Use prediction heavily
                priority_filtering=True   # Only send important data
            )
        }
    
    def _on_network_change(self, metrics: NetworkMetrics):
        """Handle network condition changes"""
        new_strategy = self.strategies[metrics.condition]
        
        if new_strategy != self.current_strategy:
            logger.info(f"Network condition changed to {metrics.condition.value}")
            logger.info(f"Adapting strategy: compression={new_strategy.compression_level}, "
                       f"batch_size={new_strategy.batch_size}, "
                       f"frequency={new_strategy.send_frequency_hz}Hz")
            
            self.current_strategy = new_strategy
            self.adaptation_history.append({
                'timestamp': time.time(),
                'condition': metrics.condition,
                'strategy': new_strategy,
                'metrics': metrics
            })
    
    def get_current_strategy(self) -> AdaptationStrategy:
        """Get current adaptation strategy"""
        return self.current_strategy
    
    def get_network_metrics(self) -> NetworkMetrics:
        """Get current network metrics"""
        return self.monitor.current_metrics
    
    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        return {
            'network': self.monitor.get_stats(),
            'current_strategy': {
                'compression_level': self.current_strategy.compression_level,
                'batch_size': self.current_strategy.batch_size,
                'send_frequency_hz': self.current_strategy.send_frequency_hz,
                'quality_reduction': self.current_strategy.quality_reduction
            },
            'adaptations_count': len(self.adaptation_history),
            'performance_metrics': dict(self.performance_metrics)
        }


class PredictiveDataCompressor:
    """Predictive data compression based on RL state patterns"""
    
    def __init__(self, prediction_window: int = 10):
        self.prediction_window = prediction_window
        self.state_history = deque(maxlen=1000)
        self.prediction_models = {}
        
        # Simple pattern detection
        self.patterns = defaultdict(int)
        self.pattern_predictions = {}
    
    def add_observation(self, observation: np.ndarray):
        """Add new observation for pattern learning"""
        self.state_history.append(observation)
        
        # Update patterns
        if len(self.state_history) >= 2:
            prev_obs = self.state_history[-2]
            diff = observation - prev_obs
            pattern_key = self._discretize_diff(diff)
            self.patterns[pattern_key] += 1
    
    def _discretize_diff(self, diff: np.ndarray, bins: int = 8) -> str:
        """Convert difference to discrete pattern"""
        # Simple quantization
        quantized = np.digitize(diff.flatten(), 
                               np.linspace(diff.min(), diff.max(), bins))
        return str(hash(tuple(quantized)))
    
    def predict_next_frame(self, current_obs: np.ndarray) -> Optional[np.ndarray]:
        """Predict next observation frame"""
        if len(self.state_history) < self.prediction_window:
            return None
        
        # Simple prediction based on recent patterns
        recent_states = list(self.state_history)[-self.prediction_window:]
        
        # Calculate average change
        changes = []
        for i in range(1, len(recent_states)):
            changes.append(recent_states[i] - recent_states[i-1])
        
        if changes:
            avg_change = np.mean(changes, axis=0)
            predicted = current_obs + avg_change
            return np.clip(predicted, 0, 255)
        
        return None
    
    def compress_with_prediction(self, 
                                current_obs: np.ndarray,
                                quality_reduction: float = 0.0) -> Tuple[bytes, Dict]:
        """Compress observation using prediction"""
        predicted = self.predict_next_frame(current_obs)
        
        if predicted is not None:
            # Compute residual
            residual = current_obs - predicted
            
            # Apply quality reduction
            if quality_reduction > 0:
                residual = self._reduce_quality(residual, quality_reduction)
            
            # Compress residual (usually much smaller)
            compressed_data = self._compress_array(residual)
            
            metadata = {
                'type': 'residual',
                'has_prediction': True,
                'quality_reduction': quality_reduction,
                'original_size': current_obs.nbytes,
                'compressed_size': len(compressed_data)
            }
            
            return compressed_data, metadata
        
        else:
            # No prediction available, compress full frame
            if quality_reduction > 0:
                current_obs = self._reduce_quality(current_obs, quality_reduction)
            
            compressed_data = self._compress_array(current_obs)
            
            metadata = {
                'type': 'full',
                'has_prediction': False,
                'quality_reduction': quality_reduction,
                'original_size': current_obs.nbytes,
                'compressed_size': len(compressed_data)
            }
            
            return compressed_data, metadata
    
    def _reduce_quality(self, data: np.ndarray, reduction: float) -> np.ndarray:
        """Reduce data quality to save bandwidth"""
        if reduction <= 0:
            return data
        
        # Reduce spatial resolution
        if len(data.shape) >= 2 and reduction > 0.3:
            h, w = data.shape[:2]
            new_h, new_w = int(h * (1 - reduction)), int(w * (1 - reduction))
            
            # Simple downsampling and upsampling
            import cv2
            downsampled = cv2.resize(data, (new_w, new_h))
            upsampled = cv2.resize(downsampled, (w, h))
            data = upsampled
        
        # Reduce bit depth
        if reduction > 0.1:
            bits_to_remove = int(reduction * 4)  # Up to 4 bits
            data = data >> bits_to_remove << bits_to_remove
        
        return data
    
    def _compress_array(self, array: np.ndarray) -> bytes:
        """Compress numpy array efficiently"""
        import lz4.frame
        return lz4.frame.compress(array.tobytes())
    
    def decompress_with_prediction(self, 
                                  compressed_data: bytes,
                                  metadata: Dict,
                                  predicted_frame: Optional[np.ndarray] = None) -> np.ndarray:
        """Decompress data using prediction"""
        import lz4.frame
        
        if metadata['type'] == 'residual' and predicted_frame is not None:
            # Decompress residual and add to prediction
            residual_data = lz4.frame.decompress(compressed_data)
            residual = np.frombuffer(residual_data, dtype=np.uint8)
            
            # Reshape to original shape (assuming 84x84x3 for RL)
            residual = residual.reshape(predicted_frame.shape)
            
            return predicted_frame + residual
        
        else:
            # Decompress full frame
            frame_data = lz4.frame.decompress(compressed_data)
            # Reconstruct shape based on typical RL observation
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            return frame.reshape((84, 84, 3))  # Adjust shape as needed


class PriorityBasedFiltering:
    """Filter messages based on importance for RL training"""
    
    def __init__(self):
        self.message_priorities = {
            'critical': 1.0,    # Game over, episode end
            'high': 0.8,        # Large reward changes
            'medium': 0.5,      # Regular state updates
            'low': 0.2,         # Status messages
            'debug': 0.1        # Debug information
        }
        
        self.filter_thresholds = {
            NetworkCondition.EXCELLENT: 0.0,  # Send everything
            NetworkCondition.GOOD: 0.1,       # Skip debug
            NetworkCondition.FAIR: 0.3,       # Skip low priority
            NetworkCondition.POOR: 0.6        # Only high/critical
        }
    
    def classify_message_priority(self, message: Dict[str, Any]) -> str:
        """Classify message priority based on content"""
        
        # Critical messages
        if message.get('done', False) or message.get('episode_end', False):
            return 'critical'
        
        # High priority for significant events
        reward = message.get('reward', 0)
        if abs(reward) > 10:  # Large reward
            return 'high'
        
        if 'error' in message or 'exception' in message:
            return 'critical'
        
        # Medium for regular state updates
        if 'observation' in message or 'action' in message:
            return 'medium'
        
        # Low for status
        if 'status' in message or 'info' in message:
            return 'low'
        
        # Debug for everything else
        return 'debug'
    
    def should_send_message(self, 
                           message: Dict[str, Any],
                           network_condition: NetworkCondition) -> bool:
        """Determine if message should be sent based on conditions"""
        
        priority_name = self.classify_message_priority(message)
        priority_value = self.message_priorities[priority_name]
        threshold = self.filter_thresholds[network_condition]
        
        return priority_value >= threshold
    
    def filter_batch(self, 
                    messages: List[Dict[str, Any]], 
                    network_condition: NetworkCondition) -> List[Dict[str, Any]]:
        """Filter a batch of messages"""
        return [
            msg for msg in messages
            if self.should_send_message(msg, network_condition)
        ]


# Example usage and testing
async def test_adaptive_communication():
    """Test the adaptive communication system"""
    
    # Initialize components
    comm_manager = AdaptiveCommunicationManager()
    compressor = PredictiveDataCompressor()
    filter_system = PriorityBasedFiltering()
    
    # Simulate different network conditions
    conditions = [NetworkCondition.EXCELLENT, NetworkCondition.GOOD, 
                  NetworkCondition.FAIR, NetworkCondition.POOR]
    
    for condition in conditions:
        print(f"\nTesting {condition.value} network condition:")
        
        strategy = comm_manager.strategies[condition]
        print(f"  Strategy: compression={strategy.compression_level}, "
              f"batch_size={strategy.batch_size}")
        
        # Test message filtering
        test_messages = [
            {'reward': 100, 'done': True},      # Critical
            {'reward': 1, 'observation': []},   # Medium
            {'status': 'running'},              # Low
            {'debug': 'info'}                   # Debug
        ]
        
        filtered = filter_system.filter_batch(test_messages, condition)
        print(f"  Messages filtered: {len(test_messages)} -> {len(filtered)}")
        
        # Test compression
        dummy_obs = np.random.randint(0, 255, (84, 84, 3), dtype=np.uint8)
        compressor.add_observation(dummy_obs)
        
        compressed, metadata = compressor.compress_with_prediction(
            dummy_obs, strategy.quality_reduction
        )
        
        print(f"  Compression ratio: {metadata['original_size'] / metadata['compressed_size']:.2f}x")
    
    # Get stats
    stats = comm_manager.get_stats()
    print(f"\nCommunication stats: {stats}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_adaptive_communication())