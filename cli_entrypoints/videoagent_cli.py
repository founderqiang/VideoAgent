"""Workspace and runtime entry point for the VideoAgent distribution."""

import argparse
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
APP = ROOT / "videoagent_package" / "app"
if not APP.is_dir():
    APP = ROOT.parent

CONFIG_DIR = Path("environment/config")
CONFIG = CONFIG_DIR / "config.yml"
MODES = ("workflow", "light")
RESOURCES = {
    CONFIG: CONFIG_DIR / "config.example.yml",
    CONFIG_DIR / "graph.txt": CONFIG_DIR / "graph.txt",
    CONFIG_DIR / "intents.yml": CONFIG_DIR / "intents.yml",
    CONFIG_DIR / "registry.json": CONFIG_DIR / "registry.json",
    Path("requirements-runtime.txt"): Path("requirements-runtime.txt"),
}


def canonical_mode(mode: str) -> str:
    """Accept the old name in scripts and existing workspace configs."""
    return "workflow" if mode == "research" else mode


def init_workspace(workspace: Path, mode: str | None = None) -> None:
    for relative_path, source in RESOURCES.items():
        destination = workspace / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = (APP / source).read_bytes()
        if relative_path == CONFIG and mode:
            settings = yaml.safe_load(data)
            settings["mode"] = mode
            data = yaml.safe_dump(settings, sort_keys=False).encode()
        try:
            fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if relative_path == CONFIG and mode:
                print(f"Kept existing {CONFIG}. Use 'videoagent run --mode {mode}' to override it.")
            continue
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        print(f"Created {relative_path}")


def load_config() -> dict:
    if not CONFIG.is_file():
        return {}
    try:
        settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeError):
        raise ValueError(f"Invalid YAML in {CONFIG}.") from None
    if not isinstance(settings, dict):
        raise ValueError(f"Expected a mapping in {CONFIG}.")
    return settings


def light_settings(settings):
    defaults = yaml.safe_load((APP / RESOURCES[CONFIG]).read_bytes())["models"]
    overrides = settings.get("models", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected a models mapping in {CONFIG}.")
    provider = settings.get("provider")
    if provider is not None and not isinstance(provider, dict):
        raise ValueError(f"Expected a provider mapping in {CONFIG}.")
    return {key: overrides.get(key, value) for key, value in defaults.items()}, provider


def run_memory_command(args):
    from contextlib import nullcontext

    from videoagent_light import APIError, LightSession, OpenAI, endpoint, error_message, local_transcription
    from videoagent_pi.memory import index_video
    from videoagent_pi.retrieval import find_similar_shots, search_video

    if args.command == "similar-shots" and args.mode == "visual":
        return find_similar_shots(None, args.path, args.scene_id, args.window_index, args.mode, args.workspace, args.limit)
    models, provider = light_settings(load_config())
    if args.command == "index" and args.mode == "transcript" and local_transcription(models["transcription"]):
        connection = nullcontext()
    else:
        base_url, key = endpoint(provider)
        connection = OpenAI(api_key=key, base_url=base_url, timeout=120, max_retries=0)
    try:
        with connection as client:
            session = LightSession(client, models)
            if args.command == "index":
                return index_video(session, args.path, args.mode, args.max_parts)
            if args.command == "search-video":
                return search_video(session, args.query, args.video, args.limit)
            return find_similar_shots(session, args.path, args.scene_id, args.window_index,
                                      args.mode, args.workspace, args.limit)
    except APIError as exc:
        raise ValueError(error_message(exc)) from None


def build_index(args):
    result = run_memory_command(args)
    print(f'{result["path"]}: {result["shots"]} shots, {result["processed"]} new parts, '
          f'{result["cached"]} cached, {result["remaining"]} remaining')
    if not result["has_audio"] and args.mode != "visual":
        print("No audio stream. Skipped transcription.")
    if result["remaining"]:
        print("Repeat the command to resume.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="videoagent")
    parser.add_argument("--version", action="version", version=f"VideoAgent {version('videoagent')}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup-pi", help="Install the pinned Light mode SDK for this user")
    scenes = commands.add_parser("scenes", help="List shot boundaries locally without an API key")
    scenes.add_argument("path", help="Video path relative to the workspace")
    scenes.add_argument("--threshold", type=float, default=10, help="Cut sensitivity: lower detects more cuts")
    scenes.add_argument("--min-duration", type=float, default=1, help="Minimum shot duration in seconds")
    scenes.add_argument("--offset", type=int, default=0, help="Number of shots to skip")
    scenes.add_argument("--limit", type=int, default=20, help="Shots per page (1-100)")
    index = commands.add_parser("index", help="Build or resume a Light mode video index")
    index.add_argument("path", help="Video path relative to the workspace")
    index.add_argument("--mode", choices=("all", "visual", "transcript"), default="all",
                       help="Index shot descriptions, speech or both (default: all)")
    index.add_argument("--max-parts", type=int, help="Stop after this many new parts")
    search = commands.add_parser("search-transcript", help="Find a phrase in local transcripts without an API key")
    search.add_argument("query")
    search.add_argument("--video", help="Restrict results to one workspace video")
    search.add_argument("--offset", type=int, default=0)
    search.add_argument("--limit", type=int, default=10)
    semantic = commands.add_parser("search-video", help="Find indexed moments by meaning")
    semantic.add_argument("query", help="Describe the moment to look for")
    semantic.add_argument("--video", help="Restrict results to one workspace video")
    similar = commands.add_parser("similar-shots", help="Find other shots like a reference scene")
    similar.add_argument("path", help="Reference video relative to the workspace")
    similar.add_argument("scene_id", help="Scene ID from videoagent scenes or search-video")
    similar.add_argument("--window-index", type=int, default=0, help="Reference window in a long shot (zero-based)")
    similar.add_argument("--mode", choices=("hybrid", "visual", "semantic"), default="hybrid",
                         help="Hybrid reranking, local frame comparison or text similarity")
    similar.add_argument("--workspace", action="store_true", help="Include other workspace videos")
    for command in (semantic, similar):
        command.add_argument("--limit", type=int, default=5, help="Maximum results (1-20)")
    init = commands.add_parser("init", help="Prepare the current directory as a VideoAgent workspace")
    init.add_argument("--mode", type=canonical_mode, choices=MODES, help="Default for a new workspace (default: workflow)")
    run = commands.add_parser("run", help="Start the VideoAgent conversation")
    run.add_argument("--mode", type=canonical_mode, choices=MODES, help="Override the workspace mode for this run")
    run.add_argument("--harness", choices=("pi", "chat"), help="Light: Pi agent (default) or classic chat")
    run.add_argument("--resume", action="store_true", help="Pi: resume the last session in this directory")
    run.add_argument("--allow-media", action="store_true", help="Pi: allow workspace media analysis via OpenRouter")
    run.add_argument("--video", type=Path, help="Light: allow analysis of this video with the first question")
    run.add_argument("--prompt", help="Light: ask one question and exit")
    args = parser.parse_args(argv)

    try:
        if args.command == "index":
            build_index(args)
            return 0
        if args.command in ("search-video", "similar-shots"):
            result = run_memory_command(args)
            print(f'Searched windows: {result["searched_windows"]} | Stale videos: {result["stale"]} | '
                  f'Windows without text: {result["windows_without_text"]}')
            for hit in result["matches"]:
                print(f'{hit["score"]:.3f}  {hit["path"]}  {hit["start"]:.3f}-{hit["end"]:.3f}s  '
                      f'{hit["scene_id"]}  window {hit["window_index"]}')
                if hit["excerpt"]:
                    print("  " + " ".join(hit["excerpt"].split()))
            if result["mode"] != "visual" and (not result["videos"] or result["windows_without_text"] or result["stale"]):
                print("Build or resume a shot index with: videoagent index VIDEO --mode visual")
            return 0
        if args.command == "search-transcript":
            from videoagent_pi.memory import search_transcript

            result = search_transcript(args.query, args.video, args.limit, args.offset)
            print(f'Matches: {result["total"]} | Indexed videos: {result["indexed"]} '
                  f'({result["partial"]} partial, {result["stale"]} stale)')
            for hit in result["matches"]:
                print(f'{hit["path"]}  {hit["start"]:.3f}-{hit["end"]:.3f}s  {hit["text"]}')
            if result["next_offset"] is not None:
                print(f'Next page: --offset {result["next_offset"]}')
            if not result["indexed"] or result["partial"] or result["stale"]:
                print("Build or resume a transcript with: videoagent index VIDEO --mode transcript")
            return 0
        if args.command == "scenes":
            from videoagent_pi.scenes import detect_scenes

            result = detect_scenes(args.path, args.threshold, args.min_duration, args.offset, args.limit)
            status = "cached" if result["cached"] else "scanned"
            print(f'{result["path"]}: {result["total"]} shots, {result["duration"]:.3f}s ({status})')
            print(f'{"Shot":>5}  {"Start (s)":>11}  {"End (s)":>11}  Scene ID')
            for shot in result["scenes"]:
                print(f'{shot["number"]:5}  {shot["start"]:11.3f}  {shot["end"]:11.3f}  {shot["scene_id"]}')
            if result["next_offset"] is not None:
                print(f'Next page: --offset {result["next_offset"]}')
            return 0
        if args.command == "setup-pi":
            from videoagent_pi import setup

            return setup()
        if args.command == "init":
            init_workspace(Path.cwd(), args.mode)
            return 0
        settings = load_config()
        mode = args.mode or canonical_mode(settings.get("mode", "workflow"))
        if mode not in MODES:
            parser.error(f"Set mode to workflow or light in {CONFIG}.")
        if mode == "light":
            models, provider = light_settings(settings)
            harness = args.harness or settings.get("harness", "pi")
            if harness == "pi":
                from videoagent_pi import run_pi

                return run_pi(models, args, provider)
            if harness != "chat" or args.resume or args.allow_media:
                parser.error("Choose pi or chat. --resume and --allow-media require pi.")
            from videoagent_light import run_light

            return run_light(models, args.video, args.prompt, provider)
        if args.video is not None or args.prompt is not None or args.resume or args.allow_media or args.harness:
            parser.error("Light options require --mode light.")
        missing = [str(path) for path in RESOURCES if path != Path("requirements-runtime.txt") and not path.is_file()]
        if missing:
            parser.exit(1, f"videoagent: missing {', '.join(missing)}. Run 'videoagent init' first.\n")
        return subprocess.call([sys.executable, str(APP / "main.py")])
    except KeyboardInterrupt:
        return 130
    except subprocess.TimeoutExpired:
        parser.exit(1, "videoagent: media processing timed out.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"videoagent: {exc}\n")
