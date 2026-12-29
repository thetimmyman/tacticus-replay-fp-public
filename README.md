# Tacticus replay timeline

Turn a sequence of battle events into a timeline of positions, actions and
camera cues. The Python playback model samples the timeline at any timestamp.
The Godot project reads exported bundles and can use placeholder geometry.

## Run the offline tests

Use Python 3.10 or newer in a virtual environment.

```sh
python -m pip install -e '.[dev]'
python -m pytest tests/test_hexmap.py tests/test_timeline.py tests/test_tracks.py
```

Start with the synthetic events in `tests/test_timeline.py`. The reducer and
sampler work independently of the renderer and simulator.

## Optional inputs

Converting a raw replay requires a compatible simulator checkout identified
by `TACTICUS_ENGINE_PATH`. Set `TACTICUS_REPLAY_CORPUS` to a directory of
your own replays to run integration checks. Provide only material you have
permission to use. This source snapshot includes no player captures, game
assets, simulator, or generated bundles. Keep those files out of Git.
