# Discovery Dish Hydrogen Line

Easy to use Python based hydrogen line software for the Discovery Dish and Hydrogen Line feed.

## Setup

Requires Python 3.10 or newer, and an RTL-SDR with a working `librtlsdr` that supports the bias tee.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Debian or Ubuntu, librtlsdr can be installed with `sudo apt install rtl-sdr`.

## Running

```
python app.py --latitude 51.48 --longitude 0.0
```

Then open http://localhost:5000. The latitude and longitude are only used for the sky map.
The web interface is reachable by anyone on your network. The bias tee is switched on at startup.

To try the software without an RTL-SDR, use a simulated hydrogen line signal:

```
python app.py --simulate
```

Changing the frequency, bandwidth, gain or bias tee clears the dark frame, as it is only valid
for the settings it was recorded with.

## Tests

```
pip install pytest
pytest
```
