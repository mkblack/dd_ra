import os
import queue
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app

SAMPLE_RATE = 2.56e6


def noise(rows, seed=0):
    rng = np.random.default_rng(seed)
    shape = (rows, app.num_samples)
    return 0.1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


@pytest.mark.parametrize('sample_rate', [1.024e6, 2.4e6, 2.56e6])
@pytest.mark.parametrize('bin_offset', [-300, 0, 120])
def test_tone_appears_at_its_true_frequency(sample_rate, bin_offset):
    offset = bin_offset * sample_rate / app.fft_size
    tone = np.exp(2j * np.pi * offset * np.arange(app.num_samples) / sample_rate)
    spectrum = app.compute_spectrum(np.tile(tone, (4, 1)))
    axis = app.frequency_axis(sample_rate)
    assert len(axis) == len(spectrum)
    assert axis[np.argmax(spectrum)] == pytest.approx(offset)


def test_integration_time_is_at_least_one_average():
    assert app.cumulative_average_length(0, SAMPLE_RATE) == 1
    assert app.cumulative_average_length(3, SAMPLE_RATE) == 450


def test_peaks_are_removed_from_a_copy():
    spectrum = np.zeros(717)
    spectrum[300] = 5
    original = spectrum.copy()
    cleaned, peaks_x, peaks_y = app.find_and_remove_peaks(spectrum, 0.75)
    assert np.array_equal(spectrum, original)
    assert 300 in peaks_x and 5 in peaks_y
    assert cleaned.max() < 0.01


class Pipeline:
    """Runs process_samples in a thread, one matrix at a time."""

    def __init__(self, monkeypatch, **settings):
        monkeypatch.setattr(app, 'num_intermediate_avg', 10)
        self.shared = dict(app.DEFAULT_SETTINGS, **settings)
        self.inputs, self.outputs = queue.Queue(), queue.Queue()
        threading.Thread(target=app.process_samples,
                         args=(self.inputs, self.outputs, self.shared), daemon=True).start()

    def step(self, generation=0, frequency=1420.405e6, samples=None):
        samples = noise(10) if samples is None else samples
        self.inputs.put(((generation, SAMPLE_RATE, frequency), samples))
        return self.outputs.get(timeout=10)


def test_dark_frame_is_dropped_when_sdr_settings_change(monkeypatch):
    pipeline = Pipeline(monkeypatch, integration_minutes=0, dark_frame_state="Start Record")
    pipeline.step()
    pipeline.step()
    assert pipeline.shared['dark_frame_state'] == "Complete"
    pipeline.shared['integration_minutes'] = 1
    pipeline.step()
    assert pipeline.shared['dark_frame_state'] == "Complete"
    assert pipeline.step(generation=1)['dark_frame_status'] == "Dark Frame Empty"


def test_shortening_integration_restarts_dark_frame_recording(monkeypatch):
    pipeline = Pipeline(monkeypatch, integration_minutes=1, dark_frame_state="Start Record")
    for _ in range(5):
        pipeline.step()
    assert pipeline.shared['dark_frame_state'] == "Record"
    pipeline.shared['integration_minutes'] = 0
    pipeline.step()
    pipeline.step()
    assert pipeline.shared['dark_frame_state'] == "Complete"


def test_plotting_peaks_does_not_remove_them(monkeypatch):
    tone = np.exp(2j * np.pi * 100 * np.arange(app.num_samples) / app.fft_size)
    samples = noise(10) + tone
    pipeline = Pipeline(monkeypatch, remove_peaks=False, plot_peaks=True, peaks_prominence=10)
    result = pipeline.step(samples=samples)
    assert result['int_avg_y_data'] == app.compute_spectrum(samples).tolist()
    # The marker sits on the plotted line
    i = result['x_data'].index(100 * SAMPLE_RATE / app.fft_size)
    assert result['int_avg_y_data'][i] in result['peaks_y']
