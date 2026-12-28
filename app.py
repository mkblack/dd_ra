import argparse
import multiprocessing as mp
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks, peak_widths
from skyfield.api import Loader, Star, wgs84
from skyfield.data import hipparcos
from skyfield.projections import build_stereographic_projection

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Create Flask app
app = Flask(__name__)
socketio = SocketIO(app)

# Settings and status shared between the web server, the SDR thread and the
# worker processes. Replaced with a multiprocessing Manager dict in main().
shared_data = {}

DEFAULT_SETTINGS = {
    'sdr_sample_rate': 2.56e6,
    'sdr_frequency': 1420.405e6,
    'sdr_gain': 50.0,
    'sdr_bias_tee': True,
    'remove_peaks': True,
    'plot_peaks': False,
    'peaks_prominence': 0.75,
    'bilateral_filter': False,
    'sigma_spatial': 20,
    'sigma_intensity': 0.2,
    'integration_minutes': 3,
    'dark_frame_state': "Initial",
    'dark_frame_status': "Dark Frame Empty",
}

# Tuning range of the RTL-SDR
MIN_FREQUENCY = 24000000
MAX_FREQUENCY = 1766000000

MAX_INTEGRATION_MINUTES = 60

# Number of samples per read. This is also the FFT size.
num_samples = 1024
fft_size = num_samples

num_intermediate_avg = 1000  # Number of FFT frames for intermediate averaging

# Only the middle of the band is kept, as the tuner response rolls off at the edges
crop_start = int(0.15 * fft_size)
crop_end = int(0.85 * fft_size)

SKYMAP_UPDATE_SECONDS = 10


def frequency_axis(sample_rate):
    """Offset from the center frequency in Hz of each bin in the cropped spectrum."""
    offsets = np.fft.fftshift(np.fft.fftfreq(fft_size, d=1 / sample_rate))
    return offsets[crop_start:crop_end]


def compute_spectrum(samples_matrix):
    """Average the power spectra of all rows, returning the cropped result in dB."""
    fft_matrix = np.fft.fft(samples_matrix, n=fft_size, axis=1)
    Pxx_matrix = (np.abs(fft_matrix) ** 2) / fft_size
    Pxx_matrix = np.fft.fftshift(Pxx_matrix, axes=1)[:, crop_start:crop_end]
    return 10 * np.log10(np.mean(Pxx_matrix, axis=0) + 1e-5)


def cumulative_average_length(integration_minutes, sample_rate):
    """Number of intermediate averages that make up the integration time (at least 1)."""
    seconds_per_average = num_samples * num_intermediate_avg / sample_rate
    return max(1, int(integration_minutes * 60 / seconds_per_average))


def find_and_remove_peaks(spectrum, peaks_prominence):
    """Find narrow interference peaks and interpolate over them.

    Returns (cleaned copy of the spectrum, peak bin indices, peak values).
    The input is not modified.
    """
    cleaned = spectrum.copy()
    window_size = 32

    total_peaks_x = []
    total_peaks_y = []

    for start in range(len(cleaned) - window_size + 1):
        # This is a view, so changes to it are applied directly to cleaned
        window = cleaned[start:start + window_size]

        peaks, _ = find_peaks(window, prominence=peaks_prominence, width=(1, 2))
        if peaks.size == 0:
            continue

        # Collect indices of all points within the width of each peak
        _, _, lefts, rights = peak_widths(window, peaks, rel_height=0.5)
        peak_indices = set()
        for left, right in zip(lefts, rights):
            peak_indices.update(range(int(left), int(right) + 1))
        peak_indices = sorted(peak_indices)

        for idx in peak_indices:
            total_peaks_x.append(start + idx)
            total_peaks_y.append(window[idx])

        # Replace the peak points by interpolating between the other points
        mask = np.ones(window_size, dtype=bool)
        mask[peak_indices] = False
        if np.sum(mask) > 1:
            window[~mask] = np.interp(np.where(~mask)[0], np.where(mask)[0], window[mask])

    return cleaned, np.array(total_peaks_x, dtype=int), np.array(total_peaks_y, dtype=float)


def process_sample_matrix(sample_queue, matrix_sample_queue):
    """Collect num_intermediate_avg reads that share the same SDR settings into a matrix."""
    current_tuning = None
    samples_list = []

    while True:
        tuning, samples = sample_queue.get()

        # Never mix samples taken with different SDR settings
        if tuning != current_tuning:
            current_tuning = tuning
            samples_list = []

        samples_list.append(samples)
        if len(samples_list) < num_intermediate_avg:
            continue

        try:
            matrix_sample_queue.put((tuning, samples_list), block=False)
        except queue.Full:
            print("dropping sample matrix")
        samples_list = []


def process_samples(matrix_sample_queue, plot_queue, shared_data):
    """Turn sample matrices into averaged spectra for plotting."""
    current_tuning = None
    integration_minutes = None
    num_cumulative_avg = 1
    cumulate_buffer = deque(maxlen=num_cumulative_avg)
    dark_frame = None
    dark_frame_counter = 0

    while True:
        tuning, samples_matrix = matrix_sample_queue.get()
        _, sample_rate, center_freq = tuning

        tuning_changed = tuning != current_tuning
        integration_changed = shared_data['integration_minutes'] != integration_minutes

        if tuning_changed or integration_changed:
            current_tuning = tuning
            integration_minutes = shared_data['integration_minutes']
            num_cumulative_avg = cumulative_average_length(integration_minutes, sample_rate)
            cumulate_buffer = deque(maxlen=num_cumulative_avg)

            if shared_data['dark_frame_state'] == "Record":
                # The averages recorded so far are gone, so start again
                shared_data['dark_frame_state'] = "Start Record"
            elif shared_data['dark_frame_state'] == "Complete" and tuning_changed:
                # A dark frame is only valid for the SDR settings it was recorded with
                shared_data['dark_frame_state'] = "Initial"

        intermediate_avg = compute_spectrum(samples_matrix)

        peaks_x = np.array([])
        peaks_y = np.array([])
        remove_peaks = shared_data['remove_peaks']
        plot_peaks = shared_data['plot_peaks']

        if remove_peaks or plot_peaks:
            cleaned, peak_indices, peak_values = find_and_remove_peaks(
                intermediate_avg, shared_data['peaks_prominence'])
            if remove_peaks:
                intermediate_avg = cleaned
            if plot_peaks:
                peaks_x = frequency_axis(sample_rate)[peak_indices]
                peaks_y = peak_values

        cumulate_buffer.append(intermediate_avg)

        # Compute the cumulative average over the cumulative buffer
        avg_spectrum = np.mean(cumulate_buffer, axis=0)

        match shared_data['dark_frame_state']:
            case "Initial":
                dark_frame = None
                shared_data['dark_frame_status'] = "Dark Frame Empty"

            case "Start Record":
                dark_frame_counter = 0
                dark_frame = None
                shared_data['dark_frame_status'] = f"Recording Dark Frame: 0 / {num_cumulative_avg}"
                shared_data['dark_frame_state'] = "Record"

            case "Record":
                dark_frame_counter += 1
                shared_data['dark_frame_status'] = f"Recording Dark Frame: {dark_frame_counter} / {num_cumulative_avg}"

                if dark_frame_counter >= num_cumulative_avg:
                    dark_frame = avg_spectrum
                    shared_data['dark_frame_status'] = "Dark Frame Recording Complete"
                    shared_data['dark_frame_state'] = "Complete"

            case "Complete":
                avg_spectrum = avg_spectrum - dark_frame

        avg_spectrum = avg_spectrum - np.mean(avg_spectrum)

        if shared_data['bilateral_filter']:
            sigma_spatial = shared_data['sigma_spatial']       # Controls the size of the smoothing window
            sigma_intensity = shared_data['sigma_intensity']   # Controls how much of the original signal is kept

            smoothed_signal = gaussian_filter(avg_spectrum, sigma=sigma_spatial)
            avg_spectrum = smoothed_signal * (1 - sigma_intensity) + avg_spectrum * sigma_intensity

        # Everything for one plot update goes in one message, so it can't get out of step
        try:
            plot_queue.put({
                'x_data': frequency_axis(sample_rate).tolist(),
                'y_data': avg_spectrum.tolist(),
                'int_avg_y_data': intermediate_avg.tolist(),
                'peaks_x': peaks_x.tolist(),
                'peaks_y': peaks_y.tolist(),
                'dark_frame_status': shared_data['dark_frame_status'],
                'center_freq': center_freq,
            }, block=False)
        except queue.Full:
            print("dropping plot")


def sdr_process(open_sdr, sample_queue, shared_data):
    """Read samples from the SDR, applying settings whenever they change."""
    setting_names = ('sdr_sample_rate', 'sdr_frequency', 'sdr_gain', 'sdr_bias_tee')

    def read_settings():
        return {name: shared_data[name] for name in setting_names}

    def start(settings):
        sdr = open_sdr()
        sdr.sample_rate = settings['sdr_sample_rate']
        sdr.center_freq = settings['sdr_frequency']
        sdr.gain = settings['sdr_gain']
        sdr.set_bias_tee(settings['sdr_bias_tee'])
        thread = threading.Thread(target=sdr.read_samples_async, args=(callback, num_samples), daemon=True)
        return sdr, thread

    def callback(samples, context):
        # Tag the samples with the settings they were taken with
        try:
            sample_queue.put((tuning, samples), block=False)
        except queue.Full:
            print("dropping samples")

    # The first element increases with every change, so that gain and bias tee
    # changes are also noticed by the processing
    generation = 0
    applied = read_settings()
    tuning = (generation, applied['sdr_sample_rate'], applied['sdr_frequency'])
    sdr, async_thread = start(applied)
    async_thread.start()

    while True:
        time.sleep(0.1)  # Check for updates every 100ms

        wanted = read_settings()
        if wanted == applied:
            continue

        generation += 1
        new_tuning = (generation, wanted['sdr_sample_rate'], wanted['sdr_frequency'])

        if wanted['sdr_sample_rate'] != applied['sdr_sample_rate']:
            # The sample rate can't be changed while reading, so reopen the SDR
            print("Cancelling Read Async and updating settings...")
            sdr.cancel_read_async()
            async_thread.join()
            sdr.close()
            sdr, async_thread = start(wanted)
            tuning = new_tuning
            async_thread.start()
        else:
            if wanted['sdr_frequency'] != applied['sdr_frequency']:
                sdr.center_freq = wanted['sdr_frequency']
            if wanted['sdr_gain'] != applied['sdr_gain']:
                sdr.gain = wanted['sdr_gain']
            if wanted['sdr_bias_tee'] != applied['sdr_bias_tee']:
                sdr.set_bias_tee(wanted['sdr_bias_tee'])
            tuning = new_tuning

        applied = wanted


def skymap_process(stars_queue, latitude, longitude):
    load = Loader(BASE_DIR)
    eph = load('de421.bsp')
    ts = load.timescale()
    with load.open(hipparcos.URL) as f:
        stars = hipparcos.load_dataframe(f)
    bright_stars = stars[stars['magnitude'] <= 3]

    while True:
        data = generate_sky_data(eph, ts, bright_stars, latitude, longitude)
        try:
            stars_queue.put(data, block=False)
        except queue.Full:
            print("dropping stars plot")
        time.sleep(SKYMAP_UPDATE_SECONDS)


def generate_sky_data(eph, ts, bright_stars, latitude, longitude):
    # Observer setup and stereographic projection centered on the zenith
    t = ts.from_datetime(datetime.now(timezone.utc))
    ra, dec, _ = wgs84.latlon(latitude, longitude).at(t).radec()
    earth = eph['earth'].at(t)
    projection = build_stereographic_projection(earth.observe(Star(ra=ra, dec=dec)))

    # Calculate positions and sizes based on magnitude
    x, y = projection(earth.observe(Star.from_dataframe(bright_stars)))
    max_star_size = 10
    marker_sizes = max_star_size * 10 ** (bright_stars['magnitude'] / -2.5)

    return {'x': x.tolist(), 'y': y.tolist(), 'sizes': marker_sizes.tolist()}


# Serve the HTML page
@app.route('/')
def index():
    return render_template('index.html',
                           integration_minutes=shared_data['integration_minutes'],
                           sample_rate=shared_data['sdr_sample_rate'] / 10**6,
                           frequency=int(shared_data['sdr_frequency']),
                           gain=round(shared_data['sdr_gain']),
                           default_bias_tee=shared_data['sdr_bias_tee'],
                           default_remove_peaks=shared_data['remove_peaks'],
                           default_plot_peaks=shared_data['plot_peaks'],
                           default_bilateral_filter=shared_data['bilateral_filter'],
                           peaks_prominence=shared_data['peaks_prominence'],
                           sigma_spatial=shared_data['sigma_spatial'],
                           sigma_intensity=shared_data['sigma_intensity'])


latest_stars = None


def broadcast_data(plot_queue, stars_queue):
    """Send new data to all connected clients. Must only be started once."""
    global latest_stars

    while True:
        try:
            socketio.emit('spectrum_data', plot_queue.get_nowait())
        except queue.Empty:
            pass

        try:
            latest_stars = stars_queue.get_nowait()
            socketio.emit('star_data', {'stars': latest_stars})
        except queue.Empty:
            pass

        socketio.sleep(0.01)  # Yield control for 10 milliseconds


@socketio.on('connect')
def handle_connect():
    print("Client connected")
    if latest_stars is not None:
        emit('star_data', {'stars': latest_stars})


# WebSocket handler for button click event
@socketio.on('button_clicked')
def handle_button_click(message):
    if message['command'].strip() == "record_dark_frame_clicked":
        shared_data['dark_frame_state'] = "Start Record"
    elif message['command'].strip() == "clear_dark_frame_clicked":
        shared_data['dark_frame_state'] = "Initial"

    emit('server_response', {'response': 'Button click received!'})


def clamp(value, low, high):
    return max(low, min(high, value))


# WebSocket handler for processing settings
@socketio.on('program_settings')
def handle_program_settings(message):
    try:
        if 'integration_minutes' in message:
            shared_data['integration_minutes'] = clamp(float(message['integration_minutes']), 0, MAX_INTEGRATION_MINUTES)

        if 'remove_peaks_enabled' in message:
            shared_data['remove_peaks'] = bool(message['remove_peaks_enabled'])

        if 'plot_peaks_enabled' in message:
            shared_data['plot_peaks'] = bool(message['plot_peaks_enabled'])

        if 'bilateral_filter_enabled' in message:
            shared_data['bilateral_filter'] = bool(message['bilateral_filter_enabled'])

        if 'peaks_prominence' in message:
            shared_data['peaks_prominence'] = max(0.0, float(message['peaks_prominence']))

        if 'sigma_intensity' in message:
            shared_data['sigma_intensity'] = float(message['sigma_intensity'])

        if 'sigma_spatial' in message:
            shared_data['sigma_spatial'] = clamp(float(message['sigma_spatial']), 0, fft_size)

        emit('server_response', {'response': 'Input received and processed'})

    except (ValueError, TypeError) as e:
        print(f"Invalid number input: {message} - {e}")
        emit('server_response', {'response': 'Invalid number input'})


# WebSocket handler for SDR settings. The SDR thread picks up the changes.
@socketio.on('rtlsdr_settings')
def handle_core_settings(message):
    try:
        if 'rtlsdr_sample_rate' in message:
            shared_data['sdr_sample_rate'] = float(message['rtlsdr_sample_rate']) * 10**6

        if 'rtlsdr_gain' in message:
            shared_data['sdr_gain'] = float(message['rtlsdr_gain'])

        if 'rtlsdr_frequency' in message:
            shared_data['sdr_frequency'] = clamp(float(message['rtlsdr_frequency']), MIN_FREQUENCY, MAX_FREQUENCY)

        if 'bias_tee_enabled' in message:
            shared_data['sdr_bias_tee'] = bool(message['bias_tee_enabled'])

        emit('server_response', {'response': 'Input received and processed'})

    except (ValueError, TypeError) as e:
        print(f"Invalid number input: {message} - {e}")
        emit('server_response', {'response': 'Invalid number input'})


def parse_args():
    parser = argparse.ArgumentParser(description="Discovery Dish hydrogen line software")
    parser.add_argument('--simulate', action='store_true',
                        help="use a simulated hydrogen line signal instead of an RTL-SDR")
    parser.add_argument('--latitude', type=float, default=-36.9583,
                        help="observer latitude in degrees for the sky map (default: %(default)s)")
    parser.add_argument('--longitude', type=float, default=174.9322,
                        help="observer longitude in degrees for the sky map (default: %(default)s)")
    parser.add_argument('--port', type=int, default=5000,
                        help="web interface port (default: %(default)s)")
    return parser.parse_args()


def main():
    global shared_data

    args = parse_args()

    # Imported here so that simulation works without librtlsdr installed
    if args.simulate:
        from simulated_sdr import SimulatedSdr as open_sdr
    else:
        from rtlsdr import RtlSdr as open_sdr

    manager = mp.Manager()
    shared_data = manager.dict(DEFAULT_SETTINGS)

    sample_queue = mp.Queue(maxsize=1024)
    matrix_sample_queue = mp.Queue(maxsize=32)
    plot_queue = mp.Queue(maxsize=12)
    stars_queue = mp.Queue(maxsize=12)

    # Start the worker processes before any threads
    mp.Process(target=process_sample_matrix, args=(sample_queue, matrix_sample_queue), daemon=True).start()
    mp.Process(target=process_samples, args=(matrix_sample_queue, plot_queue, shared_data), daemon=True).start()
    mp.Process(target=skymap_process, args=(stars_queue, args.latitude, args.longitude), daemon=True).start()

    threading.Thread(target=sdr_process, args=(open_sdr, sample_queue, shared_data), daemon=True).start()

    socketio.start_background_task(broadcast_data, plot_queue, stars_queue)
    socketio.run(app, host='0.0.0.0', port=args.port, debug=False)


if __name__ == '__main__':
    main()
