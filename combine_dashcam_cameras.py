#!/usr/bin/env python3

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fractions
import json
import os
import platform
import pathlib
import re
import shutil
import subprocess
import sys

MIN_PYTHON_VERSION = (3, 9)
DEFAULT_MATCH_THRESHOLD_SECONDS = 5.0
MAX_MATCH_THRESHOLD_SECONDS = 10.0
PADDING_EPSILON_SECONDS = 0.05
DEFAULT_COPY_ESTIMATE_SECONDS = 0.5
DEFAULT_REENCODE_SPEED_FACTOR = 1.0
DEFAULT_AUDIO_LAYOUT = "stereo"
DEFAULT_AUDIO_SAMPLE_RATE = "48000"
FFMPEG_BIN: str | None = None
FFPROBE_BIN: str | None = None
ROLE_ORDER = ("front", "telephoto", "interior", "rear")
ROLE_CAMERA_CODES = {
    "front": "F",
    "telephoto": "T",
    "interior": "I",
    "rear": "R",
}
HELP_EPILOG = """Examples:
  python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out
  python3 combine_dashcam_cameras.py --front ./front --rear ./rear --interior ./interior --telephoto ./tele --output ./out --tolerance-seconds 4 -v
  python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out --dry-run
  python3 combine_dashcam_cameras.py --front ./front --rear ./rear --output ./out --non-interactive --overwrite-mode replace
  py -3 combine_dashcam_cameras.py --front C:\\front --rear C:\\rear --output C:\\out --non-interactive
"""
TIMESTAMP_PATTERNS = (
    re.compile(
        r"^(?P<year>\d{4})_(?P<month>\d{2})(?P<day>\d{2})_(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})_"
        r"(?P<sequence>\d{6})(?P<parking>p?)(?:[firt])?(?:[\s._-].*)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})[_-](?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})"
        r"(?:[_-](?P<sequence>\d{1,6}))?(?:[\s._-].*)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})[ _T-](?P<hour>\d{2})[-:](?P<minute>\d{2})[-:](?P<second>\d{2})"
        r"(?:[_-](?P<sequence>\d{1,6}))?(?:[\s._-].*)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})"
        r"(?:[_-](?P<sequence>\d{1,6}))?(?:[\s._-].*)?$",
        re.IGNORECASE,
    ),
)


class ScriptError(RuntimeError):
    pass


def ensure_supported_python_version() -> None:
    if sys.version_info >= MIN_PYTHON_VERSION:
        return

    required = ".".join(str(part) for part in MIN_PYTHON_VERSION)
    current = platform.python_version()
    raise ScriptError(f"Python {required}+ is required; found Python {current}")


def ensure_runtime_dependencies() -> None:
    global FFMPEG_BIN, FFPROBE_BIN

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    missing = [
        name
        for name, resolved_path in (("ffmpeg", ffmpeg_path), ("ffprobe", ffprobe_path))
        if resolved_path is None
    ]
    if not missing:
        FFMPEG_BIN = ffmpeg_path
        FFPROBE_BIN = ffprobe_path
        return

    dependency_list = ", ".join(missing)
    raise ScriptError(
        f"{dependency_list} {'is' if len(missing) == 1 else 'are'} required\n"
        f"hint: {dependency_install_hint()}"
    )


def dependency_install_hint() -> str:
    base = "Install FFmpeg and make sure both ffmpeg and ffprobe are on PATH."
    system = platform.system()
    if system == "Darwin":
        return f"{base} macOS example: brew install ffmpeg"
    if system == "Linux":
        return f"{base} Debian/Ubuntu example: sudo apt install ffmpeg"
    if system == "Windows":
        return (
            f"{base} Windows examples: winget install Gyan.FFmpeg "
            "or choco install ffmpeg"
        )
    return base


def ffmpeg_bin() -> str:
    if FFMPEG_BIN is None:
        raise ScriptError("ffmpeg has not been resolved yet")
    return FFMPEG_BIN


def ffprobe_bin() -> str:
    if FFPROBE_BIN is None:
        raise ScriptError("ffprobe has not been resolved yet")
    return FFPROBE_BIN


@dataclasses.dataclass(frozen=True)
class Clip:
    path: pathlib.Path
    relative_dir: pathlib.Path
    timestamp: dt.datetime
    source_sequence: int | None
    parking: bool


@dataclasses.dataclass(frozen=True)
class ParseOutcome:
    clip: Clip | None
    reason: str


@dataclasses.dataclass(frozen=True)
class ProbeInfo:
    duration_seconds: float
    width: int
    height: int
    frame_rate: str
    has_audio: bool
    audio_layout: str
    audio_sample_rate: str


@dataclasses.dataclass(frozen=True)
class DirectoryMatch:
    moments: list[dict[str, Clip]]
    unmatched_by_role: dict[str, list[Clip]]


@dataclasses.dataclass(frozen=True)
class PreflightSummary:
    clip_counts_by_role: dict[str, int]
    matched_moments: int
    output_count: int
    copy_count: int
    reencode_count: int
    unmatched_totals: dict[str, int]
    role_only_directories: dict[str, list[pathlib.Path]]
    total_input_duration_seconds: float
    total_output_duration_seconds: float
    total_reencode_duration_seconds: float
    existing_output_paths: list[pathlib.Path]


def main(argv: list[str]) -> int:
    ensure_supported_python_version()
    args = parse_args(argv)
    ensure_runtime_dependencies()
    role_roots = resolve_role_roots(args)
    output_root = pathlib.Path(args.output).expanduser().resolve()
    tolerance_seconds = args.tolerance_seconds
    verbose = args.verbose
    max_depth = args.max_depth
    follow_symlinks = args.follow_symlinks
    collected_by_role = {
        role: collect_clips(root, verbose, max_depth, follow_symlinks)
        for role, root in role_roots.items()
    }

    if not collected_by_role["front"]:
        raise ScriptError(
            f"No timestamped MP4 clips found under: {role_roots['front']}"
        )
    if not collected_by_role["rear"]:
        raise ScriptError(f"No timestamped MP4 clips found under: {role_roots['rear']}")

    matches_by_directory: dict[pathlib.Path, DirectoryMatch] = {}
    unmatched_totals = {role: 0 for role in role_roots}
    role_only_directories = {role: [] for role in role_roots if role != "front"}
    probe_cache: dict[pathlib.Path, ProbeInfo] = {}

    for relative_dir in sorted(collected_by_role["front"]):
        clips_by_role = {
            role: groups.get(relative_dir, [])
            for role, groups in collected_by_role.items()
        }
        verbose_log(
            verbose,
            f"directory {display_relative_dir(relative_dir)}: "
            + ", ".join(
                f"{role}={len(clips_by_role[role])}"
                for role in ROLE_ORDER
                if role in clips_by_role
            ),
        )
        directory_match = match_directory(clips_by_role, tolerance_seconds, verbose)
        matches_by_directory[relative_dir] = directory_match

        for role, clips in directory_match.unmatched_by_role.items():
            unmatched_totals[role] += len(clips)

    front_directories = set(collected_by_role["front"])
    for role, groups in collected_by_role.items():
        if role == "front":
            continue
        for relative_dir in sorted(set(groups) - front_directories):
            clips = groups[relative_dir]
            unmatched_totals[role] += len(clips)
            role_only_directories[role].append(relative_dir)

    clip_counts_by_role = {
        role: sum(len(clips) for clips in groups.values())
        for role, groups in collected_by_role.items()
    }
    preflight = build_preflight_summary(
        matches_by_directory,
        output_root,
        probe_cache,
        clip_counts_by_role,
        unmatched_totals,
        role_only_directories,
    )

    if preflight.matched_moments == 0:
        raise ScriptError(
            f"No multi-camera moments matched within {format_seconds(tolerance_seconds)} of the front camera"
        )

    print_preflight_summary(preflight, args, output_root)

    if args.dry_run:
        return 0

    if args.overwrite_mode == "fail" and preflight.existing_output_paths:
        raise ScriptError(format_overwrite_error(preflight.existing_output_paths))

    confirm_continue(args.non_interactive)

    output_root.mkdir(parents=True, exist_ok=True)
    for relative_dir, directory_match in sorted(matches_by_directory.items()):
        if not directory_match.moments:
            continue
        render_directory(
            directory_match.moments,
            output_root / relative_dir,
            probe_cache,
            args.overwrite_mode,
            verbose,
        )

    print(f"Matched moments: {preflight.matched_moments}")
    for role in ROLE_ORDER:
        if role in unmatched_totals:
            print(f"Unmatched {role} clips: {unmatched_totals[role]}")

    for role in ROLE_ORDER:
        directories = role_only_directories.get(role)
        if not directories:
            continue
        print(f"{role.capitalize()}-only subdirectories:")
        for directory in directories:
            print(f"  {display_relative_dir(directory)}")

    print(f"Output: {output_root}")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine front/rear dashcam clips plus optional interior and telephoto clips "
            "into Dashcam Export-compatible VIOFO filenames."
        ),
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--front", "-f", required=True, help="front camera root directory"
    )
    parser.add_argument(
        "--rear", "-r", required=True, help="rear camera root directory"
    )
    parser.add_argument(
        "--interior", "-i", help="optional interior camera root directory"
    )
    parser.add_argument(
        "--telephoto", "-t", help="optional telephoto camera root directory"
    )
    parser.add_argument("--output", "-o", required=True, help="output root directory")
    parser.add_argument(
        "--tolerance-seconds",
        default=DEFAULT_MATCH_THRESHOLD_SECONDS,
        type=float,
        help=(
            "maximum exclusive absolute timestamp difference in seconds "
            f"(default: {DEFAULT_MATCH_THRESHOLD_SECONDS:g}, max: {MAX_MATCH_THRESHOLD_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="print accepted/ignored files, candidate matches, and padding decisions",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the preflight summary and planned outputs without writing files",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="skip the confirmation prompt after preflight and continue automatically",
    )
    parser.add_argument(
        "--overwrite-mode",
        choices=("fail", "replace"),
        default="fail",
        help="what to do if an output file already exists (default: fail)",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        help="maximum directory depth to scan relative to each camera root (0 = root only)",
    )
    parser.add_argument(
        "--follow-symlinks",
        action="store_true",
        help="follow symlinked directories and accept symlinked files while scanning",
    )
    args = parser.parse_args(argv)
    if args.tolerance_seconds <= 0:
        parser.error("--tolerance-seconds must be greater than 0")
    if args.tolerance_seconds > MAX_MATCH_THRESHOLD_SECONDS:
        parser.error(
            f"--tolerance-seconds must be less than or equal to {MAX_MATCH_THRESHOLD_SECONDS:g}"
        )
    if args.max_depth is not None and args.max_depth < 0:
        parser.error("--max-depth must be greater than or equal to 0")
    return args


def resolve_role_roots(args: argparse.Namespace) -> dict[str, pathlib.Path]:
    roots: dict[str, pathlib.Path] = {}

    for role in ROLE_ORDER:
        value = getattr(args, role)
        if not value:
            continue
        root = pathlib.Path(value).expanduser().resolve()
        if not root.is_dir():
            raise ScriptError(f"{role.capitalize()} directory not found: {root}")
        roots[role] = root

    return roots


def collect_clips(
    root: pathlib.Path,
    verbose: bool,
    max_depth: int | None,
    follow_symlinks: bool,
) -> dict[pathlib.Path, list[Clip]]:
    groups: dict[pathlib.Path, list[Clip]] = {}
    visited_directories: set[pathlib.Path] = set()

    for directory_path, directory_names, file_names in os.walk(
        root, followlinks=follow_symlinks
    ):
        directory_names[:] = sorted(
            name for name in directory_names if not name.startswith(".")
        )
        file_names = sorted(name for name in file_names if not name.startswith("."))
        current_directory = pathlib.Path(directory_path)
        real_directory = current_directory.resolve()
        if real_directory in visited_directories:
            verbose_log(
                verbose,
                f"skipped {current_directory}: resolved directory was already visited",
            )
            directory_names[:] = []
            continue
        visited_directories.add(real_directory)

        relative_dir = current_directory.relative_to(root)
        current_depth = (
            len(relative_dir.parts) if relative_dir != pathlib.Path(".") else 0
        )

        filtered_directory_names: list[str] = []
        for name in directory_names:
            child_path = current_directory / name
            if child_path.is_symlink() and not follow_symlinks:
                verbose_log(
                    verbose,
                    f"ignored {child_path}: symlinked directories require --follow-symlinks",
                )
                continue
            filtered_directory_names.append(name)

        if max_depth is not None and current_depth >= max_depth:
            if filtered_directory_names:
                verbose_log(
                    verbose,
                    f"stopped descending into {current_directory}: reached max depth {max_depth}",
                )
            directory_names[:] = []
        else:
            directory_names[:] = filtered_directory_names

        for file_name in file_names:
            path = current_directory / file_name
            if path.is_symlink() and not follow_symlinks:
                verbose_log(
                    verbose,
                    f"ignored {path}: symlinked files require --follow-symlinks",
                )
                continue
            outcome = parse_clip_name(file_name, path, relative_dir)
            if outcome.clip is None:
                verbose_log(verbose, f"ignored {path}: {outcome.reason}")
                continue

            clip = outcome.clip
            verbose_log(
                verbose,
                f"accepted {path}: timestamp={clip.timestamp.isoformat(sep=' ')}, "
                f"sequence={format_sequence(clip.source_sequence)}, parking={'yes' if clip.parking else 'no'}",
            )
            groups.setdefault(relative_dir, []).append(clip)

    for clips in groups.values():
        clips.sort(
            key=lambda clip: (
                clip.timestamp,
                clip.source_sequence if clip.source_sequence is not None else 1_000_000,
                clip.path.name.lower(),
            )
        )

    return groups


def parse_clip_name(
    file_name: str, path: pathlib.Path, relative_dir: pathlib.Path
) -> ParseOutcome:
    if pathlib.Path(file_name).suffix.lower() != ".mp4":
        return ParseOutcome(None, "extension is not .mp4")

    stem = pathlib.Path(file_name).stem
    saw_invalid_timestamp = False
    for pattern in TIMESTAMP_PATTERNS:
        match = pattern.match(stem)
        if match is None:
            continue

        timestamp = build_timestamp(match)
        if timestamp is None:
            saw_invalid_timestamp = True
            continue

        sequence_text = match.groupdict().get("sequence")
        parking_text = match.groupdict().get("parking") or ""
        parking = parking_text.lower() == "p" or infer_parking(relative_dir, stem)

        return ParseOutcome(
            Clip(
                path=path,
                relative_dir=relative_dir,
                timestamp=timestamp,
                source_sequence=int(sequence_text) if sequence_text else None,
                parking=parking,
            ),
            "matched supported timestamp stamp",
        )

    if saw_invalid_timestamp:
        return ParseOutcome(
            None,
            "timestamp stamp matched a known shape but contained an invalid date/time",
        )

    return ParseOutcome(None, "filename does not contain a supported timestamp stamp")


def build_timestamp(match: re.Match[str]) -> dt.datetime | None:
    try:
        return dt.datetime(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
        )
    except ValueError:
        return None


def infer_parking(relative_dir: pathlib.Path, stem: str) -> bool:
    lower_parts = [part.lower() for part in relative_dir.parts]
    return "parking" in lower_parts or "parking" in stem.lower()


def match_directory(
    clips_by_role: dict[str, list[Clip]],
    tolerance_seconds: float,
    verbose: bool,
) -> DirectoryMatch:
    front_clips = clips_by_role["front"]
    role_pairings: dict[str, dict[int, int]] = {}
    unmatched_by_role: dict[str, list[Clip]] = {}

    for role, role_clips in clips_by_role.items():
        if role == "front":
            continue
        pairs = match_role_to_front(
            front_clips, role_clips, tolerance_seconds, role, verbose
        )
        role_pairings[role] = {
            front_index: role_index for front_index, role_index in pairs
        }
        used_indexes = {role_index for _, role_index in pairs}
        unmatched_by_role[role] = [
            clip for index, clip in enumerate(role_clips) if index not in used_indexes
        ]
        if verbose and unmatched_by_role[role]:
            for clip in unmatched_by_role[role]:
                verbose_log(
                    verbose,
                    f"unmatched {role} {clip.path.name}: {describe_nearest_front_delta(clip, front_clips, tolerance_seconds)}",
                )

    moments: list[dict[str, Clip]] = []
    matched_front_indexes: set[int] = set()

    for front_index, front_clip in enumerate(front_clips):
        moment = {"front": front_clip}
        for role in ROLE_ORDER:
            if role == "front" or role not in role_pairings:
                continue
            role_index = role_pairings[role].get(front_index)
            if role_index is None:
                continue
            moment[role] = clips_by_role[role][role_index]

        if len(moment) < 2:
            continue

        moments.append(moment)
        matched_front_indexes.add(front_index)

    unmatched_by_role["front"] = [
        clip
        for index, clip in enumerate(front_clips)
        if index not in matched_front_indexes
    ]
    if verbose and unmatched_by_role["front"]:
        for clip in unmatched_by_role["front"]:
            verbose_log(
                verbose,
                f"unmatched front {clip.path.name}: no secondary camera matched within {format_seconds(tolerance_seconds)}",
            )

    return DirectoryMatch(moments=moments, unmatched_by_role=unmatched_by_role)


def match_role_to_front(
    front_clips: list[Clip],
    role_clips: list[Clip],
    tolerance_seconds: float,
    role: str,
    verbose: bool,
) -> tuple[tuple[int, int], ...]:
    memo: dict[tuple[int, int], tuple[int, float, tuple[tuple[int, int], ...]]] = {}
    front_count = len(front_clips)
    role_count = len(role_clips)

    log_candidate_matches(front_clips, role_clips, tolerance_seconds, role, verbose)

    def solve(
        front_index: int, role_index: int
    ) -> tuple[int, float, tuple[tuple[int, int], ...]]:
        while front_index < front_count and role_index < role_count:
            diff = seconds_between(
                role_clips[role_index].timestamp, front_clips[front_index].timestamp
            )
            if diff <= -tolerance_seconds:
                role_index += 1
                continue
            if diff >= tolerance_seconds:
                front_index += 1
                continue
            break

        if front_index >= front_count or role_index >= role_count:
            return 0, 0.0, ()

        key = (front_index, role_index)
        if key in memo:
            return memo[key]

        best = solve(front_index + 1, role_index)
        best = choose_better(best, solve(front_index, role_index + 1))

        matched_count, matched_diff, matched_pairs = solve(
            front_index + 1, role_index + 1
        )
        diff = abs(
            seconds_between(
                role_clips[role_index].timestamp, front_clips[front_index].timestamp
            )
        )
        candidate = (
            matched_count + 1,
            matched_diff + diff,
            ((front_index, role_index),) + matched_pairs,
        )
        best = choose_better(best, candidate)

        memo[key] = best
        return best

    pairs = solve(0, 0)[2]
    if verbose and pairs:
        for front_index, role_index in pairs:
            delta_seconds = seconds_between(
                role_clips[role_index].timestamp, front_clips[front_index].timestamp
            )
            verbose_log(
                verbose,
                f"selected {role} match: {front_clips[front_index].path.name} <-> {role_clips[role_index].path.name} "
                f"(delta={format_delta(delta_seconds)})",
            )
    return pairs


def choose_better(
    current: tuple[int, float, tuple[tuple[int, int], ...]],
    candidate: tuple[int, float, tuple[tuple[int, int], ...]],
) -> tuple[int, float, tuple[tuple[int, int], ...]]:
    if candidate[0] > current[0]:
        return candidate
    if candidate[0] == current[0] and candidate[1] < current[1]:
        return candidate
    return current


def build_preflight_summary(
    matches_by_directory: dict[pathlib.Path, DirectoryMatch],
    output_root: pathlib.Path,
    probe_cache: dict[pathlib.Path, ProbeInfo],
    clip_counts_by_role: dict[str, int],
    unmatched_totals: dict[str, int],
    role_only_directories: dict[str, list[pathlib.Path]],
) -> PreflightSummary:
    matched_moments = 0
    output_count = 0
    copy_count = 0
    reencode_count = 0
    total_input_duration_seconds = 0.0
    total_output_duration_seconds = 0.0
    total_reencode_duration_seconds = 0.0
    existing_output_paths: list[pathlib.Path] = []

    for relative_dir, directory_match in matches_by_directory.items():
        next_sequence = 1
        output_directory = output_root / relative_dir
        for moment in directory_match.moments:
            matched_moments += 1
            ordered_roles = [role for role in ROLE_ORDER if role in moment]
            probes_by_role = {
                role: get_probe(moment[role].path, probe_cache)
                for role in ordered_roles
            }

            joint_start = min(moment[role].timestamp for role in ordered_roles)
            joint_end = max(
                moment[role].timestamp
                + dt.timedelta(seconds=probes_by_role[role].duration_seconds)
                for role in ordered_roles
            )
            parking = any(moment[role].parking for role in ordered_roles)

            for role in ordered_roles:
                probe = probes_by_role[role]
                sequence = next_sequence
                next_sequence += 1
                destination_path = output_directory / build_output_name(
                    joint_start,
                    sequence,
                    parking,
                    ROLE_CAMERA_CODES[role],
                )
                clip_end = moment[role].timestamp + dt.timedelta(
                    seconds=probe.duration_seconds
                )
                prepend_seconds = seconds_between(moment[role].timestamp, joint_start)
                append_seconds = seconds_between(joint_end, clip_end)
                output_duration_seconds = (
                    probe.duration_seconds + prepend_seconds + append_seconds
                )

                output_count += 1
                total_input_duration_seconds += probe.duration_seconds
                total_output_duration_seconds += output_duration_seconds
                if needs_reencode(prepend_seconds, append_seconds):
                    reencode_count += 1
                    total_reencode_duration_seconds += output_duration_seconds
                else:
                    copy_count += 1
                if destination_path.exists():
                    existing_output_paths.append(destination_path)

    return PreflightSummary(
        clip_counts_by_role=clip_counts_by_role,
        matched_moments=matched_moments,
        output_count=output_count,
        copy_count=copy_count,
        reencode_count=reencode_count,
        unmatched_totals=unmatched_totals,
        role_only_directories=role_only_directories,
        total_input_duration_seconds=total_input_duration_seconds,
        total_output_duration_seconds=total_output_duration_seconds,
        total_reencode_duration_seconds=total_reencode_duration_seconds,
        existing_output_paths=existing_output_paths,
    )


def print_preflight_summary(
    summary: PreflightSummary, args: argparse.Namespace, output_root: pathlib.Path
) -> None:
    print("Preflight")
    for role in ROLE_ORDER:
        if role in summary.clip_counts_by_role:
            print(f"- {role.capitalize()} clips: {summary.clip_counts_by_role[role]}")
    for role in ROLE_ORDER:
        if role in summary.unmatched_totals:
            print(f"- Unmatched {role} clips: {summary.unmatched_totals[role]}")
    print(f"- Matched moments: {summary.matched_moments}")
    print(f"- Outputs to write: {summary.output_count}")
    print(f"- Direct copies: {summary.copy_count}")
    print(f"- Re-encodes: {summary.reencode_count}")
    print(
        f"- Matched source duration: ~{format_duration(summary.total_input_duration_seconds)}"
    )
    print(
        f"- Planned output duration: ~{format_duration(summary.total_output_duration_seconds)}"
    )
    print(
        f"- Estimated processing time: ~{format_duration(estimate_processing_seconds(summary))} (very rough)"
    )
    print(f"- Overwrite mode: {args.overwrite_mode}")
    print(
        f"- Max depth: {args.max_depth if args.max_depth is not None else 'unlimited'}"
    )
    print(f"- Follow symlinks: {'yes' if args.follow_symlinks else 'no'}")
    print(f"- Output path: {output_root}")
    if summary.existing_output_paths:
        print(f"- Existing output collisions: {len(summary.existing_output_paths)}")
    for role in ROLE_ORDER:
        directories = summary.role_only_directories.get(role)
        if directories:
            print(f"- {role.capitalize()}-only subdirectories: {len(directories)}")
    if args.dry_run:
        print("- Mode: dry-run")


def format_overwrite_error(existing_output_paths: list[pathlib.Path]) -> str:
    sample_paths = ", ".join(path.name for path in existing_output_paths[:3])
    more = ""
    if len(existing_output_paths) > 3:
        more = f", and {len(existing_output_paths) - 3} more"
    return (
        f"{len(existing_output_paths)} output file(s) already exist ({sample_paths}{more}); "
        "rerun with --overwrite-mode replace or choose a different output directory"
    )


def confirm_continue(non_interactive: bool) -> None:
    if non_interactive:
        return
    if not sys.stdin.isatty():
        raise ScriptError(
            "Interactive confirmation required. Re-run with --non-interactive to continue without a prompt"
        )

    response = input("Continue? [y/N] ").strip().lower()
    if response not in {"y", "yes"}:
        raise ScriptError("Cancelled by user")


def render_directory(
    moments: list[dict[str, Clip]],
    output_directory: pathlib.Path,
    probe_cache: dict[pathlib.Path, ProbeInfo],
    overwrite_mode: str,
    verbose: bool,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    next_sequence = 1

    for moment in moments:
        ordered_roles = [role for role in ROLE_ORDER if role in moment]
        sequence_by_role = {}
        for role in ordered_roles:
            sequence_by_role[role] = next_sequence
            next_sequence += 1
        render_moment(
            moment,
            sequence_by_role,
            output_directory,
            probe_cache,
            overwrite_mode,
            verbose,
        )


def render_moment(
    clips_by_role: dict[str, Clip],
    sequence_by_role: dict[str, int],
    output_directory: pathlib.Path,
    probe_cache: dict[pathlib.Path, ProbeInfo],
    overwrite_mode: str,
    verbose: bool,
) -> None:
    ordered_roles = [role for role in ROLE_ORDER if role in clips_by_role]
    probes_by_role = {
        role: get_probe(clips_by_role[role].path, probe_cache) for role in ordered_roles
    }

    joint_start = min(clips_by_role[role].timestamp for role in ordered_roles)
    joint_end = max(
        clips_by_role[role].timestamp
        + dt.timedelta(seconds=probes_by_role[role].duration_seconds)
        for role in ordered_roles
    )
    parking = any(clips_by_role[role].parking for role in ordered_roles)
    output_names: list[str] = []

    for role in ordered_roles:
        clip = clips_by_role[role]
        probe = probes_by_role[role]
        clip_end = clip.timestamp + dt.timedelta(seconds=probe.duration_seconds)
        destination = output_directory / build_output_name(
            joint_start,
            sequence_by_role[role],
            parking,
            ROLE_CAMERA_CODES[role],
        )

        prepend_seconds = seconds_between(clip.timestamp, joint_start)
        append_seconds = seconds_between(joint_end, clip_end)
        verbose_log(
            verbose,
            f"render {destination.name}: source={clip.path.name}, prepend={prepend_seconds:.3f}s, append={append_seconds:.3f}s, "
            f"resolution={probe.width}x{probe.height}",
        )
        write_output_clip(
            clip.path,
            destination,
            probe,
            prepend_seconds,
            append_seconds,
            probe_cache,
            overwrite_mode,
            verbose,
        )
        output_names.append(destination.name)

    joint_duration = seconds_between(joint_end, joint_start)
    input_names = ", ".join(clips_by_role[role].path.name for role in ordered_roles)
    print(f"Matched {input_names} -> {', '.join(output_names)} ({joint_duration:.3f}s)")


def build_output_name(
    timestamp: dt.datetime, sequence: int, parking: bool, camera_code: str
) -> str:
    parking_prefix = "P" if parking else ""
    return f"{timestamp:%Y_%m%d_%H%M%S}_{sequence:06d}{parking_prefix}{camera_code}.MP4"


def get_probe(
    path: pathlib.Path, probe_cache: dict[pathlib.Path, ProbeInfo]
) -> ProbeInfo:
    probe = probe_cache.get(path)
    if probe is not None:
        return probe
    probe = probe_clip(path)
    probe_cache[path] = probe
    return probe


def probe_clip(path: pathlib.Path) -> ProbeInfo:
    command = [
        ffprobe_bin(),
        "-v",
        "error",
        "-of",
        "json",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate,sample_rate,channel_layout",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"), None
    )
    audio_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"), None
    )
    duration_text = payload.get("format", {}).get("duration")

    if video_stream is None:
        raise ScriptError(f"No video stream found in {path}")
    if duration_text is None:
        raise ScriptError(f"No duration found for {path}")

    return ProbeInfo(
        duration_seconds=float(duration_text),
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        frame_rate=parse_frame_rate(
            video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
        ),
        has_audio=audio_stream is not None,
        audio_layout=(audio_stream or {}).get("channel_layout") or DEFAULT_AUDIO_LAYOUT,
        audio_sample_rate=(audio_stream or {}).get("sample_rate")
        or DEFAULT_AUDIO_SAMPLE_RATE,
    )


def parse_frame_rate(value: str | None) -> str:
    if not value or value == "0/0":
        return "30"

    try:
        rate = fractions.Fraction(value)
    except (ValueError, ZeroDivisionError):
        return "30"

    if rate <= 0:
        return "30"
    if rate.denominator == 1:
        return str(rate.numerator)
    return f"{rate.numerator}/{rate.denominator}"


def write_output_clip(
    source_path: pathlib.Path,
    destination_path: pathlib.Path,
    probe: ProbeInfo,
    prepend_seconds: float,
    append_seconds: float,
    probe_cache: dict[pathlib.Path, ProbeInfo],
    overwrite_mode: str,
    verbose: bool,
) -> None:
    prepend_seconds = max(prepend_seconds, 0.0)
    append_seconds = max(append_seconds, 0.0)
    expected_duration_seconds = (
        prepend_seconds + probe.duration_seconds + append_seconds
    )

    if overwrite_mode == "fail" and destination_path.exists():
        raise ScriptError(
            f"Output already exists: {destination_path}; rerun with --overwrite-mode replace to overwrite it"
        )

    if not needs_reencode(prepend_seconds, append_seconds):
        verbose_log(
            verbose,
            f"copy {source_path.name} -> {destination_path.name}: no padding needed",
        )
        shutil.copy2(source_path, destination_path)
    else:
        verbose_log(
            verbose,
            f"encode {source_path.name} -> {destination_path.name}: applying black/silence padding",
        )
        ffmpeg_overwrite_flag = "-n" if overwrite_mode == "fail" else "-y"
        command: list[str] = [
            ffmpeg_bin(),
            "-hide_banner",
            "-loglevel",
            "error",
            ffmpeg_overwrite_flag,
        ]
        segments: list[tuple[int, int | None, bool]] = []
        input_index = 0

        def add_padding_segment(duration_seconds: float) -> None:
            nonlocal input_index
            command.extend(
                [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{duration_seconds:.6f}",
                    "-i",
                    f"color=c=black:s={probe.width}x{probe.height}:r={probe.frame_rate}",
                ]
            )
            video_index = input_index
            input_index += 1
            audio_index: int | None = None
            if probe.has_audio:
                command.extend(
                    [
                        "-f",
                        "lavfi",
                        "-t",
                        f"{duration_seconds:.6f}",
                        "-i",
                        f"anullsrc=channel_layout={probe.audio_layout}:sample_rate={probe.audio_sample_rate}",
                    ]
                )
                audio_index = input_index
                input_index += 1
            segments.append((video_index, audio_index, False))

        if prepend_seconds >= PADDING_EPSILON_SECONDS:
            add_padding_segment(prepend_seconds)

        command.extend(["-i", str(source_path)])
        clip_input_index = input_index
        input_index += 1
        segments.append(
            (clip_input_index, clip_input_index if probe.has_audio else None, True)
        )

        if append_seconds >= PADDING_EPSILON_SECONDS:
            add_padding_segment(append_seconds)

        filter_parts: list[str] = []
        concat_inputs: list[str] = []

        for segment_index, (video_index, audio_index, is_source_clip) in enumerate(
            segments
        ):
            filter_parts.append(
                f"[{video_index}:v]fps={probe.frame_rate},setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{segment_index}]"
            )
            concat_inputs.append(f"[v{segment_index}]")

            if not probe.has_audio or audio_index is None:
                continue

            if is_source_clip:
                filter_parts.append(
                    f"[{audio_index}:a]aresample={probe.audio_sample_rate},"
                    f"aformat=sample_rates={probe.audio_sample_rate}:channel_layouts={probe.audio_layout},"
                    f"asetpts=PTS-STARTPTS[a{segment_index}]"
                )
            else:
                filter_parts.append(
                    f"[{audio_index}:a]aformat=sample_rates={probe.audio_sample_rate}:channel_layouts={probe.audio_layout},"
                    f"asetpts=PTS-STARTPTS[a{segment_index}]"
                )
            concat_inputs.append(f"[a{segment_index}]")

        if probe.has_audio:
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=1[outv][outa]"
            )
        else:
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(segments)}:v=1:a=0[outv]"
            )

        command.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outv]"])
        if probe.has_audio:
            command.extend(["-map", "[outa]", "-c:a", "aac", "-b:a", "128k"])
        else:
            command.append("-an")
        command.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(destination_path),
            ]
        )

        subprocess.run(command, check=True)

    probe_cache.pop(destination_path, None)
    actual_duration_seconds = get_probe(destination_path, probe_cache).duration_seconds
    if abs(actual_duration_seconds - expected_duration_seconds) > 0.25:
        raise ScriptError(
            f"Output duration mismatch for {destination_path.name}: expected {expected_duration_seconds:.3f}s, got {actual_duration_seconds:.3f}s"
        )


def seconds_between(later: dt.datetime, earlier: dt.datetime) -> float:
    return (later - earlier).total_seconds()


def needs_reencode(prepend_seconds: float, append_seconds: float) -> bool:
    return (
        prepend_seconds >= PADDING_EPSILON_SECONDS
        or append_seconds >= PADDING_EPSILON_SECONDS
    )


def format_sequence(value: int | None) -> str:
    if value is None:
        return "none"
    return f"{value:06d}"


def format_duration(total_seconds: float) -> str:
    rounded_seconds = max(int(round(total_seconds)), 0)
    hours, remainder = divmod(rounded_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    parts: list[str] = []
    if hours:
        parts.append(f"{hours}h")
    if minutes or hours:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    return " ".join(parts)


def format_seconds(value: float) -> str:
    if value.is_integer():
        return f"{int(value)} seconds"
    return f"{value:g} seconds"


def format_delta(value: float) -> str:
    return f"{value:+.3f}s"


def estimate_processing_seconds(summary: PreflightSummary) -> float:
    return (
        summary.copy_count * DEFAULT_COPY_ESTIMATE_SECONDS
        + summary.total_reencode_duration_seconds / DEFAULT_REENCODE_SPEED_FACTOR
    )


def describe_nearest_front_delta(
    clip: Clip, front_clips: list[Clip], tolerance_seconds: float
) -> str:
    if not front_clips:
        return "no front clips were available"

    deltas = [
        seconds_between(clip.timestamp, front_clip.timestamp)
        for front_clip in front_clips
    ]
    nearest = min(deltas, key=abs)
    if abs(nearest) >= tolerance_seconds:
        return f"closest front delta={format_delta(nearest)}; required < {format_seconds(tolerance_seconds)}"
    return f"closest front delta={format_delta(nearest)}; pairing lost to a better candidate"


def log_candidate_matches(
    front_clips: list[Clip],
    role_clips: list[Clip],
    tolerance_seconds: float,
    role: str,
    verbose: bool,
) -> None:
    if not verbose:
        return
    if not front_clips or not role_clips:
        verbose_log(
            verbose, f"candidate scan for {role}: insufficient clips to compare"
        )
        return

    found_candidate = False
    for front_clip in front_clips:
        for role_clip in role_clips:
            delta_seconds = seconds_between(role_clip.timestamp, front_clip.timestamp)
            if abs(delta_seconds) >= tolerance_seconds:
                continue
            found_candidate = True
            verbose_log(
                verbose,
                f"candidate {role}: {front_clip.path.name} <-> {role_clip.path.name} (delta={format_delta(delta_seconds)})",
            )

    if not found_candidate:
        verbose_log(
            verbose,
            f"candidate scan for {role}: no clips matched within {format_seconds(tolerance_seconds)}",
        )


def verbose_log(enabled: bool, message: str) -> None:
    if enabled:
        print(f"[verbose] {message}")


def display_relative_dir(path: pathlib.Path) -> str:
    return "." if path == pathlib.Path(".") else path.as_posix()


def cli() -> int:
    try:
        return main(sys.argv[1:])
    except ScriptError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        print(
            f"error: command failed with exit code {error.returncode}: {' '.join(error.cmd)}",
            file=sys.stderr,
        )
        if error.stderr:
            print(error.stderr.strip(), file=sys.stderr)
        return error.returncode


if __name__ == "__main__":
    raise SystemExit(cli())
