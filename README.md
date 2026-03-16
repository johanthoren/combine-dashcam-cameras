# combine-dashcam-cameras

Combine separate dashcam camera folders into VIOFO-style `F`, `T`, `I`, and `R` output files that tools like [Dashcam Export](https://dashcamexport.com) can ingest.

If you have not seen it before, Dashcam Export is here: https://dashcamexport.com

This is useful when you have independent cameras rather than a native multi-camera set, such as two separate VIOFO VS1 units mounted front and rear.

## What It Does

- scans `--front` and `--rear`, with optional `--interior` and `--telephoto`
- matches timestamped `.mp4` clips using an exclusive tolerance window
- pads missing overlap with black video and silent audio when one camera starts later
- rewrites the outputs into VIOFO-style names like `2026_0115_151015_000001F.MP4`
- shows a preflight summary before writing anything

The matching anchor is always the front camera. Other cameras are matched to front clips, then the script builds a shared output span for each moment.

## Requirements

- Python 3.9+
- `ffmpeg`
- `ffprobe`

Optional local install:

```bash
python3 -m pip install .
```

That exposes a `combine-dashcam-cameras` command in the current environment.

Examples:

- macOS: `brew install ffmpeg`
- Debian/Ubuntu: `sudo apt install ffmpeg`
- Windows: `winget install Gyan.FFmpeg`

## Basic Usage

```bash
python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out
```

Preview only:

```bash
python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out --dry-run
```

Skip the confirmation prompt:

```bash
python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out --non-interactive
```

Allow existing outputs to be replaced:

```bash
python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out --overwrite-mode replace
```

Include interior and telephoto clips:

```bash
python3 combine_dashcam_cameras.py \
  --front ./front \
  --rear ./rear \
  --interior ./interior \
  --telephoto ./telephoto \
  --output ./out \
  --tolerance-seconds 4 \
  --non-interactive
```

Verbose logging:

```bash
python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out -v
```

## Important Options

- `--tolerance-seconds`: exclusive maximum timestamp delta, default `5`, max `10`
- `--dry-run`: prints preflight and exits without writing files
- `--non-interactive`: skips the confirmation prompt after preflight
- `--overwrite-mode fail|replace`: default is `fail`
- `--max-depth`: limits scan depth relative to each camera root
- `--follow-symlinks`: off by default; enables symlink traversal when requested
- `--verbose`: shows accepted and ignored files, candidate matches, and padding decisions

## Notes And Limitations

- source files need recognizable timestamp-style `.mp4` names
- hidden files and hidden directories are ignored during scanning
- source files do not need to already be tagged with `F`, `T`, `I`, or `R`
- outputs are generated in VIOFO-style naming regardless of source suffixes
- matching tolerance is exclusive, so clips only match when `abs(delta) < tolerance`
- the script is tested on macOS; it should work on Linux and Windows if Python and FFmpeg are installed, but those platforms have not been manually tested yet
- it is designed for normal clip sets and customer troubleshooting, not huge archival workloads

## Testing

The test suite generates synthetic MP4 clips with `ffmpeg` during test setup. No committed video fixtures are required.

Run tests with:

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

## License

MIT
