# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
python main.py
# or
bash run.sh
```

**Prerequisites:** Python 3.9+ and `ffmpeg` (`brew install ffmpeg` on macOS).

## Architecture

Two-file project inside `lol_highlight/`:

**`analyzer.py`** — pure logic, no GUI dependency.
- `HighlightMoment` dataclass: holds `timestamp`, `score` (0–1), and `reasons` list.
- `HighlightAnalyzer(sensitivity: float)`: drives all detection.
  - `analyze()`: runs audio analysis (30% of progress) then video analysis (70%), merges results.
  - `extract_clips()`: shells out to `ffmpeg` to cut MP4 clips around each moment.
  - Audio path: ffmpeg decodes PCM → numpy computes windowed RMS → spike detection via z-score threshold.
  - Video path: OpenCV samples frames at ~5fps → per-frame scores for screen activity (frame diff), kill feed (HSV red/orange ROI top-right), multikill (HSV gold contour ROI top-center).
  - `_merge()`: clusters nearby moments (within 4s gap), keeps the highest-score peak per cluster.

**`main.py`** — PyQt6 desktop GUI.
- `App(QMainWindow)`: sidebar (controls) + main panel (status bar + results table).
- `AnalyzeWorker` / `ExtractWorker` (both `QThread`): run `HighlightAnalyzer` off the main thread; emit `progress(float, str)`, `finished(list)`, `error(str)` signals.
- Sensitivity slider value (10–90) is divided by 100 before passing to `HighlightAnalyzer`.
- Clip padding defaults: 5s before, 10s after.

## Key design notes

- `sensitivity` affects both the z-score multiplier `k` in audio/video thresholding and the `min_score` floor in `_merge()`.
- Score contributions are capped: audio spike ≤ 0.45, screen activity ≤ 0.35, kill feed ≤ 0.65, multikill ≤ 0.90; cluster totals are clamped to 1.0.
- ffmpeg is invoked via `subprocess.run` with `capture_output=True`; clip encoding uses `libx264 fast` + `aac 128k`.
