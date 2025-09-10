#!/usr/bin/env python3

import numpy as np
import torch
from typing import Any, Dict, List, Union, Optional, Tuple
import time
import asyncio
import logging
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import threading
import queue
from collections import deque
import multiprocessing as mp
import ctypes

# High-performance serialization libraries
try:
    import orjson as json  # 2-3x faster than standard json
except ImportError:
    import json

try:
    import lz4.frame as lz4  # Fast compression
except ImportError:
    import gzip as lz4

try:
    import msgpack_numpy
    import msgpack
    msgpack_numpy.patch()  # Enable numpy serialization
except ImportError:
    msgpack = None

try:
    import flatbuffers
    FLATBUFFERS_AVAILABLE = True
except ImportError:
    FLATBUFFERS_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class SerializationMetrics:
    serialization_time: float
    deserialization_time: float
    compressed_size: int
    original_size: int
    compression_ratio: float
    throughput_mbps: float


class BaseSerializer(ABC):
    """Abstract base class for optimized serializers"""
    
    @abstractmethod
    def serialize(self, data: Any) -> bytes:
        pass
    
    @abstractmethod
    def deserialize(self, data: bytes) -> Any:
        pass
    
    def benchmark(self, data: Any, iterations: int = 100) -> SerializationMetrics:
        """Benchmark serialization performance"""
        # Warmup
        for _ in range(10):
            serialized = self.serialize(data)
            self.deserialize(serialized)
        
        # Measure serialization
        start_time = time.time()
        for _ in range(iterations):
            serialized = self.serialize(data)
        ser_time = (time.time() - start_time) / iterations
        
        # Measure deserialization
        start_time = time.time()
        for _ in range(iterations):
            self.deserialize(serialized)
        deser_time = (time.time() - start_time) / iterations
        
        original_size = len(str(data).encode())
        compressed_size = len(serialized)
        
        return SerializationMetrics(
            serialization_time=ser_time,
            deserialization_time=deser_time,
            compressed_size=compressed_size,
            original_size=original_size,
            compression_ratio=original_size / compressed_size if compressed_size > 0 else 1.0,
            throughput_mbps=(original_size / (ser_time + deser_time)) / (1024 * 1024)
        )


class OptimizedMessagePackSerializer(BaseSerializer):
    """Ultra-fast MessagePack serializer with numpy support"""
    
    def __init__(self, use_compression: bool = True, compression_level: int = 1):
        self.use_compression = use_compression
        self.compression_level = compression_level
        
        if not msgpack:
            raise ImportError("msgpack-python required for MessagePack serialization")
    
    def serialize(self, data: Any) -> bytes:
        try:
            # Convert torch tensors to numpy for better serialization
            if hasattr(data, '__dict__'):
                data = self._convert_tensors_to_numpy(data)
            
            packed = msgpack.packb(
                data, 
                use_bin_type=True,
                strict_types=True,
                timestamp=3  # Use timestamp extension type
            )
            
            if self.use_compression:
                return lz4.compress(packed, compression_level=self.compression_level)
            return packed
            
        except Exception as e:
            logger.error(f"MessagePack serialization failed: {e}")
            raise
    
    def deserialize(self, data: bytes) -> Any:
        try:
            if self.use_compression:
                data = lz4.decompress(data)
            
            unpacked = msgpack.unpackb(
                data,
                raw=False,
                strict_map_key=False,
                timestamp=3
            )
            
            return self._convert_numpy_to_tensors(unpacked)
            
        except Exception as e:
            logger.error(f"MessagePack deserialization failed: {e}")
            raise
    
    def _convert_tensors_to_numpy(self, obj):
        """Recursively convert PyTorch tensors to numpy arrays"""
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy()
        elif isinstance(obj, dict):
            return {k: self._convert_tensors_to_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return type(obj)(self._convert_tensors_to_numpy(item) for item in obj)
        return obj
    
    def _convert_numpy_to_tensors(self, obj):
        """Recursively convert numpy arrays back to PyTorch tensors"""
        if isinstance(obj, np.ndarray):
            return torch.from_numpy(obj)
        elif isinstance(obj, dict):
            return {k: self._convert_numpy_to_tensors(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return type(obj)(self._convert_numpy_to_tensors(item) for item in obj)
        return obj


class ZeroMQOptimizedTransport:
    """Optimized ZeroMQ transport with advanced features"""
    
    def __init__(self, 
                 socket_type: int,
                 bind_address: Optional[str] = None,
                 connect_addresses: Optional[List[str]] = None,
                 serializer: Optional[BaseSerializer] = None,
                 high_water_mark: int = 10000,
                 use_multicast: bool = False,
                 enable_monitoring: bool = True):
        
        import zmq
        
        self.context = zmq.Context()
        self.socket = self.context.socket(socket_type)
        
        # Performance optimizations
        self.socket.setsockopt(zmq.SNDHWM, high_water_mark)
        self.socket.setsockopt(zmq.RCVHWM, high_water_mark)
        self.socket.setsockopt(zmq.LINGER, 0)  # Non-blocking close
        self.socket.setsockopt(zmq.TCP_KEEPALIVE, 1)
        self.socket.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 300)
        self.socket.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 300)
        self.socket.setsockopt(zmq.IMMEDIATE, 1)  # Send immediately
        
        # Enable monitoring if requested
        if enable_monitoring:
            self._setup_monitoring()
        
        # Setup multicast if enabled
        if use_multicast:
            self._setup_multicast()
        
        if bind_address:
            self.socket.bind(bind_address)
        
        if connect_addresses:
            for addr in connect_addresses:
                self.socket.connect(addr)
        
        self.serializer = serializer or OptimizedMessagePackSerializer()
        
        # Performance tracking
        self.message_count = 0
        self.bytes_sent = 0
        self.bytes_received = 0
        self.last_latency_check = time.time()
        self.latency_samples = deque(maxlen=1000)
        
        # Async support
        self.loop = None
        self._async_tasks = []
    
    def _setup_monitoring(self):
        """Setup ZeroMQ monitoring for connection health"""
        import zmq
        monitor_socket = self.socket.get_monitor_socket()
        if monitor_socket:
            threading.Thread(
                target=self._monitor_events,
                args=(monitor_socket,),
                daemon=True
            ).start()
    
    def _monitor_events(self, monitor_socket):
        """Monitor ZeroMQ events for debugging"""
        import zmq
        while True:
            try:
                event = monitor_socket.recv_multipart(zmq.NOBLOCK)
                # Log important events
                logger.debug(f"ZMQ Event: {event}")
            except zmq.Again:
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Monitor error: {e}")
                break
    
    def _setup_multicast(self):
        """Setup multicast support for broadcasting"""
        import zmq
        self.socket.setsockopt(zmq.MULTICAST_HOPS, 1)
        self.socket.setsockopt(zmq.RATE, 100000)  # 100 kbps
        self.socket.setsockopt(zmq.RECOVERY_IVL, 1000)  # 1 second
    
    def send_optimized(self, data: Any, flags: int = 0) -> float:
        """Send data with performance optimizations"""
        start_time = time.time()
        
        try:
            serialized = self.serializer.serialize(data)
            self.socket.send(serialized, flags)
            
            # Update statistics
            self.message_count += 1
            self.bytes_sent += len(serialized)
            
            latency = time.time() - start_time
            self.latency_samples.append(latency)
            
            return latency
            
        except Exception as e:
            logger.error(f"Send failed: {e}")
            raise
    
    def recv_optimized(self, flags: int = 0) -> Tuple[Any, float]:
        """Receive data with performance optimizations"""
        start_time = time.time()
        
        try:
            data = self.socket.recv(flags)
            deserialized = self.serializer.deserialize(data)
            
            # Update statistics
            self.bytes_received += len(data)
            latency = time.time() - start_time
            
            return deserialized, latency
            
        except Exception as e:
            logger.error(f"Receive failed: {e}")
            raise
    
    async def send_async(self, data: Any) -> float:
        """Async send with non-blocking operations"""
        import zmq.asyncio
        
        if not self.loop:
            self.loop = asyncio.get_event_loop()
        
        async_socket = zmq.asyncio.Socket(self.socket)
        
        start_time = time.time()
        serialized = self.serializer.serialize(data)
        await async_socket.send(serialized)
        
        return time.time() - start_time
    
    async def recv_async(self) -> Tuple[Any, float]:
        """Async receive with non-blocking operations"""
        import zmq.asyncio
        
        if not self.loop:
            self.loop = asyncio.get_event_loop()
        
        async_socket = zmq.asyncio.Socket(self.socket)
        
        start_time = time.time()
        data = await async_socket.recv()
        deserialized = self.serializer.deserialize(data)
        
        return deserialized, time.time() - start_time
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get current performance statistics"""
        current_time = time.time()
        time_elapsed = current_time - self.last_latency_check
        
        avg_latency = np.mean(self.latency_samples) if self.latency_samples else 0
        throughput_mbps = (self.bytes_sent + self.bytes_received) / (time_elapsed * 1024 * 1024)
        
        return {
            'messages_sent': self.message_count,
            'bytes_sent': self.bytes_sent,
            'bytes_received': self.bytes_received,
            'average_latency_ms': avg_latency * 1000,
            'throughput_mbps': throughput_mbps,
            'latency_p95_ms': np.percentile(self.latency_samples, 95) * 1000 if self.latency_samples else 0,
            'latency_p99_ms': np.percentile(self.latency_samples, 99) * 1000 if self.latency_samples else 0
        }
    
    def close(self):
        """Clean shutdown"""
        if self._async_tasks:
            for task in self._async_tasks:
                task.cancel()
        
        self.socket.close()
        self.context.term()


class BatchedMessageProcessor:
    """Batched message processing for improved throughput"""
    
    def __init__(self, 
                 batch_size: int = 32,
                 batch_timeout_ms: float = 10.0,
                 max_queue_size: int = 10000):
        
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout_ms / 1000.0
        self.max_queue_size = max_queue_size
        
        self.input_queue = queue.Queue(maxsize=max_queue_size)
        self.output_queue = queue.Queue(maxsize=max_queue_size)
        
        self.processing_thread = threading.Thread(target=self._batch_processor, daemon=True)
        self.processing_thread.start()
        
        self.stats = {
            'batches_processed': 0,
            'messages_processed': 0,
            'average_batch_size': 0,
            'processing_time_ms': 0
        }
    
    def _batch_processor(self):
        """Background thread for batch processing"""
        batch = []
        last_batch_time = time.time()
        
        while True:
            try:
                # Try to get a message with timeout
                try:
                    message = self.input_queue.get(timeout=self.batch_timeout)
                    batch.append(message)
                except queue.Empty:
                    pass
                
                current_time = time.time()
                should_process = (
                    len(batch) >= self.batch_size or
                    (batch and (current_time - last_batch_time) >= self.batch_timeout)
                )
                
                if should_process and batch:
                    start_time = time.time()
                    
                    # Process the batch
                    processed_batch = self._process_batch(batch)
                    
                    # Put results in output queue
                    for result in processed_batch:
                        self.output_queue.put(result)
                    
                    # Update statistics
                    processing_time = (time.time() - start_time) * 1000
                    self.stats['batches_processed'] += 1
                    self.stats['messages_processed'] += len(batch)
                    self.stats['average_batch_size'] = (
                        self.stats['messages_processed'] / self.stats['batches_processed']
                    )
                    self.stats['processing_time_ms'] = (
                        (self.stats['processing_time_ms'] * (self.stats['batches_processed'] - 1) + processing_time)
                        / self.stats['batches_processed']
                    )
                    
                    batch = []
                    last_batch_time = current_time
                
            except Exception as e:
                logger.error(f"Batch processing error: {e}")
    
    def _process_batch(self, batch: List[Any]) -> List[Any]:
        """Process a batch of messages - override in subclasses"""
        return batch  # Default: pass through
    
    def put_message(self, message: Any, timeout: Optional[float] = None):
        """Add message to processing queue"""
        try:
            self.input_queue.put(message, timeout=timeout)
        except queue.Full:
            logger.warning("Input queue full, dropping message")
    
    def get_result(self, timeout: Optional[float] = None) -> Any:
        """Get processed result"""
        return self.output_queue.get(timeout=timeout)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return self.stats.copy()


class SharedMemoryBuffer:
    """Shared memory buffer for zero-copy data exchange"""
    
    def __init__(self, size: int, name: str = None):
        self.size = size
        self.name = name or f"rl_buffer_{os.getpid()}"
        
        try:
            # Create or connect to shared memory
            from multiprocessing import shared_memory
            
            try:
                self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=size)
                logger.info(f"Created shared memory buffer: {self.name} ({size} bytes)")
            except FileExistsError:
                self.shm = shared_memory.SharedMemory(name=self.name, create=False)
                logger.info(f"Connected to existing shared memory buffer: {self.name}")
            
            self.buffer = np.frombuffer(self.shm.buf, dtype=np.uint8)
            self.lock = threading.RLock()
            
        except ImportError:
            # Fallback to regular memory
            logger.warning("Shared memory not available, using regular memory")
            self.buffer = np.zeros(size, dtype=np.uint8)
            self.lock = threading.RLock()
            self.shm = None
    
    def write(self, data: np.ndarray, offset: int = 0) -> int:
        """Write data to buffer, returns bytes written"""
        with self.lock:
            data_bytes = data.tobytes()
            bytes_to_write = min(len(data_bytes), len(self.buffer) - offset)
            
            if bytes_to_write > 0:
                self.buffer[offset:offset + bytes_to_write] = np.frombuffer(
                    data_bytes[:bytes_to_write], dtype=np.uint8
                )
            
            return bytes_to_write
    
    def read(self, size: int, offset: int = 0, dtype=np.float32) -> np.ndarray:
        """Read data from buffer"""
        with self.lock:
            end_pos = min(offset + size, len(self.buffer))
            data_bytes = self.buffer[offset:end_pos].tobytes()
            
            return np.frombuffer(data_bytes, dtype=dtype)
    
    def cleanup(self):
        """Clean up shared memory"""
        if self.shm:
            self.shm.close()
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


def benchmark_serializers():
    """Benchmark different serialization methods"""
    
    # Test data
    test_data = {
        'observations': np.random.rand(1000, 84, 84, 3).astype(np.float32),
        'actions': np.random.randint(0, 6, size=1000),
        'rewards': np.random.rand(1000).astype(np.float32),
        'dones': np.random.choice([True, False], size=1000),
        'metadata': {
            'episode_id': 12345,
            'timestamp': time.time(),
            'agent_ids': [f'agent_{i}' for i in range(4)]
        }
    }
    
    serializers = {
        'MessagePack (compressed)': OptimizedMessagePackSerializer(use_compression=True),
        'MessagePack (uncompressed)': OptimizedMessagePackSerializer(use_compression=False),
    }
    
    results = {}
    
    for name, serializer in serializers.items():
        logger.info(f"Benchmarking {name}...")
        metrics = serializer.benchmark(test_data, iterations=50)
        results[name] = metrics
        
        logger.info(f"  Serialization time: {metrics.serialization_time*1000:.2f} ms")
        logger.info(f"  Deserialization time: {metrics.deserialization_time*1000:.2f} ms")
        logger.info(f"  Compression ratio: {metrics.compression_ratio:.2f}x")
        logger.info(f"  Throughput: {metrics.throughput_mbps:.2f} MB/s")
    
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    benchmark_results = benchmark_serializers()
    
    # Print summary
    print("\n" + "="*50)
    print("SERIALIZATION BENCHMARK RESULTS")
    print("="*50)
    
    for name, metrics in benchmark_results.items():
        print(f"\n{name}:")
        print(f"  Total time: {(metrics.serialization_time + metrics.deserialization_time)*1000:.2f} ms")
        print(f"  Throughput: {metrics.throughput_mbps:.2f} MB/s")
        print(f"  Compression: {metrics.compression_ratio:.2f}x")