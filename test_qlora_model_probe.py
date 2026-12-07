import threading, unittest
from unittest.mock import patch

from qlora_model_probe import monitor_gpu_memory


class GpuMemoryMonitorTest(unittest.TestCase):
    def test_records_physical_peak_and_total(self):
        stop = threading.Event()
        sampled = threading.Event()
        samples = {'peak_used_mib': 0, 'total_mib': None, 'count': 0, 'error': None}
        def read(*args, **kwargs):
            sampled.set()
            return '123, 8192'
        with patch('qlora_model_probe.subprocess.check_output', side_effect=read):
            monitor = threading.Thread(target=monitor_gpu_memory, args=(stop, samples))
            monitor.start()
            self.assertTrue(sampled.wait(timeout=1))
            stop.set()
            monitor.join(timeout=1)
        self.assertFalse(monitor.is_alive())
        self.assertEqual(samples, {'peak_used_mib': 123, 'total_mib': 8192, 'count': 1, 'error': None})

    def test_keeps_sampling_failure_as_diagnostic(self):
        stop = threading.Event()
        sampled = threading.Event()
        samples = {'peak_used_mib': 0, 'total_mib': None, 'count': 0, 'error': None}
        def read(*args, **kwargs):
            sampled.set()
            raise FileNotFoundError('nvidia-smi')
        with patch('qlora_model_probe.subprocess.check_output', side_effect=read):
            monitor = threading.Thread(target=monitor_gpu_memory, args=(stop, samples))
            monitor.start()
            self.assertTrue(sampled.wait(timeout=1))
            stop.set()
            monitor.join(timeout=1)
        self.assertFalse(monitor.is_alive())
        self.assertEqual(samples['count'], 0)
        self.assertEqual(samples['error'], 'FileNotFoundError: nvidia-smi')


if __name__ == '__main__':
    unittest.main()
