import os
import time
import psutil


from dataclasses import dataclass, field


@dataclass
class ProfileMetrics:
  wall_time_s: float = 0.0
  sim_time_s: float = 0.0
  rtf: float = 0.0
  peak_rss_mb: float = 0.0
  peak_sim_rss_mb: float = 0.0
  cpu_percent: float = 0.0
  step_latencies_ms: list[float] = field(default_factory=list)
  
  @property
  def p99_step_ms(self) -> float:
    if not self.step_latencies_ms:
      return 0.0
    
    sorted_lat = sorted(self.step_latencies_ms)
    idx = int(0.99 * (len(sorted_lat) - 1))
    return sorted_lat[idx]
  

class SimulationProfiler:
  
  def __init__(self):
    self.process = psutil.Process(os.getpid())
    self._start_wall = 0.0
    self._step_start = 0.0
    self.metrics = ProfileMetrics()
    self.model_rss_mb = 0.0
    
    
  def start(self) -> None:
    self.metrics = ProfileMetrics()
    self.process.cpu_percent(interval=None)
    self._start_wall = time.perf_counter()
    self.model_rss_mb = self.process.memory_info().rss / (1024 * 1024)
    
  
  def begin_step(self) -> None:
    self._step_start = time.perf_counter()
  
  
  def end_step(self) -> None:
    dt_ms = (time.perf_counter() - self._step_start) * 1000.0
    self.metrics.step_latencies_ms.append(dt_ms)
    rss_mb = self.process.memory_info().rss / (1024 * 1024)
    if rss_mb > self.metrics.peak_rss_mb:
      self.metrics.peak_rss_mb = rss_mb
      
    sim_rss_mb = rss_mb - self.model_rss_mb
    self.metrics.peak_sim_rss_mb = sim_rss_mb
    
  
  def stop(self, total_sim_time_s: float) -> ProfileMetrics:
    self.metrics.wall_time_s = time.perf_counter() - self._start_wall
    self.metrics.sim_time_s = total_sim_time_s
    self.metrics.rtf = (
      total_sim_time_s / self.metrics.wall_time_s
      if self.metrics.wall_time_s > 0 else 0.0
    )
    self.metrics.cpu_percent = self.process.cpu_percent(interval=None)
    return self.metrics