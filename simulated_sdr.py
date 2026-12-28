"""A stand-in for rtlsdr.RtlSdr, for running the software without hardware."""
import threading
import time

import numpy as np

HYDROGEN_LINE = 1420.405e6
LINE_WIDTH = 50e3               # Standard deviation in Hz
INTERFERENCE = 1420.705e6       # Narrow interference peak


class SimulatedSdr:
    """Noise with a hydrogen line and one narrow interference peak."""

    def __init__(self):
        self.sample_rate = 2.56e6
        self.center_freq = HYDROGEN_LINE
        self.gain = 50
        self._cancelled = threading.Event()

    def set_bias_tee(self, enabled):
        pass

    def _generate(self, num_blocks, num_samples):
        """Generate noise that is shaped in the frequency domain."""
        rng = np.random.default_rng()
        n = num_blocks * num_samples
        freqs = self.center_freq + np.fft.fftfreq(n, d=1 / self.sample_rate)

        power = 1 + 0.5 * np.exp(-0.5 * ((freqs - HYDROGEN_LINE) / LINE_WIDTH) ** 2)
        noise = rng.normal(size=n) + 1j * rng.normal(size=n)
        samples = np.fft.ifft(np.fft.fft(noise) * np.sqrt(power / 2))

        offset = INTERFERENCE - self.center_freq
        if abs(offset) < self.sample_rate / 2:
            samples += 0.1 * np.exp(2j * np.pi * offset * np.arange(n) / self.sample_rate)

        samples *= 0.1 * 10 ** ((self.gain - 50) / 20)
        return samples.reshape(num_blocks, num_samples)

    def read_samples_async(self, callback, num_samples=1024, context=None):
        num_blocks = 1000
        generated_for = None
        next_time = time.monotonic()

        while not self._cancelled.is_set():
            settings = (self.center_freq, self.gain)
            if settings != generated_for:
                blocks = self._generate(num_blocks, num_samples)
                generated_for = settings
                next_time = time.monotonic()

            # Deliver a few blocks at a time in random order, at the real data rate
            for i in np.random.randint(num_blocks, size=50):
                callback(blocks[i], context)
            next_time += 50 * num_samples / self.sample_rate
            time.sleep(max(0, next_time - time.monotonic()))

    def cancel_read_async(self):
        self._cancelled.set()

    def close(self):
        pass
