import contextlib
import datetime as dt
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "combine_dashcam_cameras.py"
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def load_module():
    spec = importlib.util.spec_from_file_location(
        "combine_dashcam_cameras", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec for {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


combine = load_module()


def make_clip(name: str, timestamp: dt.datetime, sequence: int | None = None):
    return combine.Clip(
        path=Path(name),
        relative_dir=Path("Movie"),
        timestamp=timestamp,
        source_sequence=sequence,
        parking=False,
    )


def probe_duration(path: Path) -> float:
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    return float(payload["format"]["duration"])


def make_color_clip(path: Path, color: str, duration: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=160x90:r=30",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=mono:sample_rate=48000",
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(path),
        ],
        check=True,
    )


class ParseClipNameTests(unittest.TestCase):
    def test_parse_clip_name_accepts_common_timestamp_variants(self):
        expected_timestamp = dt.datetime(2026, 1, 15, 15, 10, 15)
        cases = [
            ("2026_0115_151015_000004.mp4", Path("Movie"), 4, False),
            ("2026_0115_151015_000004PF.MP4", Path("Movie"), 4, True),
            ("20260115_151015_5 cabin.mp4", Path("Movie"), 5, False),
            ("2026-01-15_15-10-15_6 tele.MP4", Path("Movie"), 6, False),
            ("20260115151015.mp4", Path("Movie"), None, False),
            ("2026_0115_151015_000004.mp4", Path("Parking"), 4, True),
        ]

        for filename, relative_dir, expected_sequence, expected_parking in cases:
            with self.subTest(filename=filename):
                outcome = combine.parse_clip_name(
                    filename, Path(filename), relative_dir
                )
                self.assertIsNotNone(outcome.clip)
                assert outcome.clip is not None
                self.assertEqual(outcome.clip.timestamp, expected_timestamp)
                self.assertEqual(outcome.clip.source_sequence, expected_sequence)
                self.assertEqual(outcome.clip.parking, expected_parking)

    def test_parse_clip_name_reports_ignored_reason(self):
        cases = [
            ("clip001.mp4", "filename does not contain a supported timestamp stamp"),
            (
                "2026_0230_151015_000004.mp4",
                "timestamp stamp matched a known shape but contained an invalid date/time",
            ),
            ("2026_0115_151015_000004.mov", "extension is not .mp4"),
        ]

        for filename, expected_reason in cases:
            with self.subTest(filename=filename):
                outcome = combine.parse_clip_name(
                    filename, Path(filename), Path("Movie")
                )
                self.assertIsNone(outcome.clip)
                self.assertEqual(outcome.reason, expected_reason)


class ArgumentAndDependencyTests(unittest.TestCase):
    def test_parse_args_rejects_invalid_tolerance_or_depth(self):
        invalid_cases = [
            [
                "--front",
                "front",
                "--rear",
                "rear",
                "--output",
                "out",
                "--tolerance-seconds",
                "10.1",
            ],
            [
                "--front",
                "front",
                "--rear",
                "rear",
                "--output",
                "out",
                "--tolerance-seconds",
                "0",
            ],
            [
                "--front",
                "front",
                "--rear",
                "rear",
                "--output",
                "out",
                "--max-depth",
                "-1",
            ],
        ]

        for argv in invalid_cases:
            with self.subTest(argv=argv[-2:]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        combine.parse_args(argv)

    def test_dependency_install_hint_varies_by_platform(self):
        cases = [
            ("Darwin", "brew install ffmpeg"),
            ("Linux", "apt install ffmpeg"),
            ("Windows", "winget install Gyan.FFmpeg"),
        ]

        for system_name, expected_fragment in cases:
            with self.subTest(system=system_name):
                with mock.patch.object(
                    combine.platform, "system", return_value=system_name
                ):
                    hint = combine.dependency_install_hint()
                self.assertIn(expected_fragment, hint)

    def test_ensure_runtime_dependencies_reports_missing_tools(self):
        lookup = {"ffmpeg": "/usr/local/bin/ffmpeg", "ffprobe": None}
        with mock.patch.object(
            combine.shutil, "which", side_effect=lambda name: lookup.get(name)
        ):
            with mock.patch.object(combine.platform, "system", return_value="Linux"):
                with self.assertRaises(combine.ScriptError) as context:
                    combine.ensure_runtime_dependencies()

        self.assertIn("ffprobe is required", str(context.exception))
        self.assertIn("apt install ffmpeg", str(context.exception))


class CollectionAndMatchingTests(unittest.TestCase):
    def test_collect_clips_verbose_logs_accept_and_ignore_decisions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            movie_dir = root / "Movie"
            movie_dir.mkdir()
            (movie_dir / "2026_0115_151015_000004.mp4").touch()
            (movie_dir / "clip001.mp4").touch()
            (movie_dir / "2026_0230_151015_000004.mp4").touch()
            (movie_dir / "ignore.txt").touch()

            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                groups = combine.collect_clips(
                    root, verbose=True, max_depth=None, follow_symlinks=False
                )

            self.assertEqual(len(groups[Path("Movie")]), 1)
            output = captured.getvalue()
            self.assertIn("accepted", output)
            self.assertIn("ignored", output)
            self.assertIn("invalid date/time", output)

    def test_match_role_to_front_prefers_smallest_delta(self):
        front_clips = [make_clip("front.mp4", dt.datetime(2026, 1, 15, 15, 10, 15), 1)]
        rear_clips = [
            make_clip("rear-close.mp4", dt.datetime(2026, 1, 15, 15, 10, 16), 2),
            make_clip("rear-far.mp4", dt.datetime(2026, 1, 15, 15, 10, 17), 3),
        ]

        pairs = combine.match_role_to_front(front_clips, rear_clips, 5.0, "rear", False)
        self.assertEqual(pairs, ((0, 0),))

    def test_match_role_to_front_excludes_exact_tolerance_boundary(self):
        front_clips = [make_clip("front.mp4", dt.datetime(2026, 1, 15, 15, 10, 15), 1)]
        rear_clips = [
            make_clip("rear-boundary.mp4", dt.datetime(2026, 1, 15, 15, 10, 20), 2)
        ]

        pairs = combine.match_role_to_front(front_clips, rear_clips, 5.0, "rear", False)
        self.assertEqual(pairs, ())


class HelpOutputTests(unittest.TestCase):
    def test_help_includes_examples_and_flags(self):
        output = subprocess.check_output(
            [sys.executable, str(SCRIPT_PATH), "--help"], text=True
        )
        self.assertIn("Examples:", output)
        self.assertIn("python3 combine_dashcam_cameras.py", output)
        self.assertIn("--dry-run", output)
        self.assertIn("--non-interactive", output)
        self.assertIn("--overwrite-mode", output)
        self.assertIn("--max-depth", output)
        self.assertIn("--follow-symlinks", output)


@unittest.skipUnless(
    HAS_FFMPEG, "ffmpeg and ffprobe are required for ffmpeg-based tests"
)
class WorkflowControlTests(unittest.TestCase):
    def make_fixture_tree(self, root: Path) -> tuple[Path, Path, Path]:
        front_root = root / "front"
        rear_root = root / "rear"
        output_root = root / "output"
        make_color_clip(front_root / "Movie" / "20260115_151016_1 front.mp4", "white")
        make_color_clip(rear_root / "Movie" / "2026-01-15_15-10-16_2 rear.MP4", "red")
        return front_root, rear_root, output_root

    def test_main_requires_non_interactive_when_not_a_tty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            front_root, rear_root, output_root = self.make_fixture_tree(Path(temp_dir))
            with mock.patch.object(combine.sys.stdin, "isatty", return_value=False):
                with self.assertRaises(combine.ScriptError) as context:
                    with contextlib.redirect_stdout(io.StringIO()):
                        combine.main(
                            [
                                "--front",
                                str(front_root),
                                "--rear",
                                str(rear_root),
                                "--output",
                                str(output_root),
                            ]
                        )

            self.assertIn("--non-interactive", str(context.exception))
            self.assertFalse(output_root.exists())

    def test_main_interactive_prompt_can_cancel(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            front_root, rear_root, output_root = self.make_fixture_tree(Path(temp_dir))
            with mock.patch.object(combine.sys.stdin, "isatty", return_value=True):
                with mock.patch("builtins.input", return_value="n"):
                    with self.assertRaises(combine.ScriptError) as context:
                        with contextlib.redirect_stdout(io.StringIO()):
                            combine.main(
                                [
                                    "--front",
                                    str(front_root),
                                    "--rear",
                                    str(rear_root),
                                    "--output",
                                    str(output_root),
                                ]
                            )

            self.assertEqual(str(context.exception), "Cancelled by user")
            self.assertFalse(output_root.exists())

    def test_main_dry_run_reports_preflight_without_writing_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            front_root, rear_root, output_root = self.make_fixture_tree(Path(temp_dir))
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                result = combine.main(
                    [
                        "--front",
                        str(front_root),
                        "--rear",
                        str(rear_root),
                        "--output",
                        str(output_root),
                        "--dry-run",
                    ]
                )

            self.assertEqual(result, 0)
            self.assertIn("Preflight", captured.getvalue())
            self.assertIn("Mode: dry-run", captured.getvalue())
            self.assertFalse(output_root.exists())

    def test_main_refuses_to_overwrite_without_replace_mode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            front_root, rear_root, output_root = self.make_fixture_tree(Path(temp_dir))
            existing_dir = output_root / "Movie"
            existing_dir.mkdir(parents=True)
            (existing_dir / "2026_0115_151016_000001F.MP4").touch()

            with self.assertRaises(combine.ScriptError) as context:
                with contextlib.redirect_stdout(io.StringIO()):
                    combine.main(
                        [
                            "--front",
                            str(front_root),
                            "--rear",
                            str(rear_root),
                            "--output",
                            str(output_root),
                            "--non-interactive",
                        ]
                    )

            self.assertIn("--overwrite-mode replace", str(context.exception))

    def test_collect_clips_respects_max_depth_and_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "root"
            root.mkdir()
            nested_dir = root / "nested" / "deeper"
            nested_dir.mkdir(parents=True)
            (nested_dir / "2026_0115_151015_000004.mp4").touch()

            shallow_groups = combine.collect_clips(
                root, verbose=False, max_depth=1, follow_symlinks=False
            )
            self.assertEqual(shallow_groups, {})

            deep_groups = combine.collect_clips(
                root, verbose=False, max_depth=2, follow_symlinks=False
            )
            self.assertEqual(len(deep_groups[Path("nested/deeper")]), 1)

            if hasattr(os, "symlink"):
                external_target = Path(temp_dir) / "external-linked"
                external_target.mkdir()
                (external_target / "2026_0115_151016_000005.mp4").touch()
                os.symlink(external_target, root / "linked")

                without_links = combine.collect_clips(
                    root, verbose=False, max_depth=None, follow_symlinks=False
                )
                with_links = combine.collect_clips(
                    root, verbose=False, max_depth=None, follow_symlinks=True
                )

                self.assertNotIn(Path("linked"), without_links)
                self.assertIn(Path("linked"), with_links)


@unittest.skipUnless(
    HAS_FFMPEG, "ffmpeg and ffprobe are required for ffmpeg-based tests"
)
class GeneratedClipIntegrationTests(unittest.TestCase):
    def test_main_combines_four_generated_cameras_with_padding(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            front_root = root / "front"
            tele_root = root / "tele"
            interior_root = root / "interior"
            rear_root = root / "rear"
            output_root = root / "output"

            make_color_clip(
                front_root / "Movie" / "2026_0115_151015_000004.mp4", "white"
            )
            make_color_clip(
                tele_root / "Movie" / "2026-01-15_15-10-15_4 tele.MP4", "blue"
            )
            make_color_clip(
                interior_root / "Movie" / "20260115_151015_5 cabin.mp4", "green"
            )
            make_color_clip(
                rear_root / "Movie" / "2026-01-15_15-10-18_6 rear.MP4", "red"
            )

            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                result = combine.main(
                    [
                        "--front",
                        str(front_root),
                        "--rear",
                        str(rear_root),
                        "--telephoto",
                        str(tele_root),
                        "--interior",
                        str(interior_root),
                        "--output",
                        str(output_root),
                        "--tolerance-seconds",
                        "4",
                        "--non-interactive",
                        "--verbose",
                    ]
                )

            self.assertEqual(result, 0)
            self.assertIn("selected telephoto match", captured.getvalue())
            self.assertIn("selected rear match", captured.getvalue())
            self.assertIn("prepend=3.000s", captured.getvalue())
            self.assertIn("append=3.000s", captured.getvalue())

            outputs = [
                output_root / "Movie" / "2026_0115_151015_000001F.MP4",
                output_root / "Movie" / "2026_0115_151015_000002T.MP4",
                output_root / "Movie" / "2026_0115_151015_000003I.MP4",
                output_root / "Movie" / "2026_0115_151015_000004R.MP4",
            ]
            for path in outputs:
                self.assertTrue(path.exists())
                self.assertAlmostEqual(probe_duration(path), 5.0, delta=0.3)

    def test_main_copies_aligned_generated_clips_without_padding(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            front_root = root / "front"
            rear_root = root / "rear"
            output_root = root / "output"
            front_source = front_root / "Movie" / "20260115_151016_1 front.mp4"
            rear_source = rear_root / "Movie" / "2026-01-15_15-10-16_2 rear.MP4"
            make_color_clip(front_source, "white")
            make_color_clip(rear_source, "red")

            with contextlib.redirect_stdout(io.StringIO()):
                result = combine.main(
                    [
                        "--front",
                        str(front_root),
                        "--rear",
                        str(rear_root),
                        "--output",
                        str(output_root),
                        "--non-interactive",
                    ]
                )

            self.assertEqual(result, 0)
            front_output = output_root / "Movie" / "2026_0115_151016_000001F.MP4"
            rear_output = output_root / "Movie" / "2026_0115_151016_000002R.MP4"
            self.assertEqual(front_output.stat().st_size, front_source.stat().st_size)
            self.assertEqual(rear_output.stat().st_size, rear_source.stat().st_size)
            self.assertAlmostEqual(probe_duration(front_output), 2.0, delta=0.3)
            self.assertAlmostEqual(probe_duration(rear_output), 2.0, delta=0.3)

    def test_main_reports_unmatched_counts_and_role_only_subdirectories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            front_root = root / "front"
            rear_root = root / "rear"
            output_root = root / "output"

            make_color_clip(
                front_root / "Movie" / "2026_0115_151015_000004.mp4", "white"
            )
            make_color_clip(
                front_root / "Movie" / "2026_0115_151016_000001 extra.mp4", "white"
            )
            make_color_clip(
                rear_root / "Movie" / "2026-01-15_15-10-15_6 rear.MP4", "red"
            )
            make_color_clip(
                rear_root / "Parking" / "2026_0115_191143_000615.mp4", "red"
            )

            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                result = combine.main(
                    [
                        "--front",
                        str(front_root),
                        "--rear",
                        str(rear_root),
                        "--output",
                        str(output_root),
                        "--non-interactive",
                    ]
                )

            self.assertEqual(result, 0)
            output = captured.getvalue()
            self.assertIn("Matched moments: 1", output)
            self.assertIn("Unmatched front clips: 1", output)
            self.assertIn("Unmatched rear clips: 1", output)
            self.assertIn("Rear-only subdirectories:", output)
            self.assertIn("Parking", output)

    def test_main_raises_when_generated_clips_fall_outside_tolerance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            front_root = root / "front"
            rear_root = root / "rear"
            output_root = root / "output"

            make_color_clip(
                front_root / "Movie" / "2026_0115_151015_000004.mp4", "white"
            )
            make_color_clip(
                rear_root / "Movie" / "2026_0115_151018_000006 rear.mp4", "red"
            )

            with self.assertRaises(combine.ScriptError) as context:
                combine.main(
                    [
                        "--front",
                        str(front_root),
                        "--rear",
                        str(rear_root),
                        "--output",
                        str(output_root),
                        "--tolerance-seconds",
                        "3",
                        "--non-interactive",
                    ]
                )

            self.assertIn(
                "No multi-camera moments matched within 3 seconds",
                str(context.exception),
            )


if __name__ == "__main__":
    unittest.main()
