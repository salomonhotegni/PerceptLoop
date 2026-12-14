from types import ModuleType

import psutil


class Resources:
    """Sample process RSS and optional device-wide utilization, keeping constant space."""

    def __init__(self, cuda: bool) -> None:
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.nvml: ModuleType | None = None
        self.count = self.util_count = self.util_sum = 0
        self.peak = 0.0
        self.first = self.current = 0.0
        if cuda:
            try:
                import pynvml
            except ImportError:
                return
            try:
                pynvml.nvmlInit()
                self.nvml = pynvml
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except pynvml.NVMLError:
                self.close()

    def sample(self) -> dict[str, float]:
        self.current = self.process.memory_info().rss / 2**20
        if not self.count:
            self.first = self.current
        self.peak = max(self.peak, self.current)
        self.count += 1
        data = {"rss_mib": self.current, "process_cpu_pct": self.process.cpu_percent()}
        if self.nvml:
            try:
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu
                self.util_sum += util
                self.util_count += 1
                data["gpu_util_pct"] = util
                data["free_mib"] = self.nvml.nvmlDeviceGetMemoryInfo(self.handle).free / 2**20
            except self.nvml.NVMLError:
                self.close()
        return data

    def summary(self) -> dict[str, float | None]:
        return dict(
            samples=self.count,
            start_rss_mib=self.first,
            end_rss_mib=self.current,
            peak_sampled_rss_mib=self.peak,
            gpu_util_samples=self.util_count,
            mean_gpu_util_pct=self.util_sum / self.util_count if self.util_count else None,
        )

    def close(self) -> None:
        if self.nvml:
            self.nvml.nvmlShutdown()
            self.nvml = None
