"""Offline tests of resumable indexing and source-aligned dialogue lookup."""

import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import videoagent_cli as cli
from videoagent_light import LightSession
from videoagent_pi.memory import index_video, search_transcript
from videoagent_pi.scenes import detect_scenes, get_scene
from videoagent_pi.worker import dispatch
from videoagent_pi.workspace import ffmpeg


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.path = "sample.mp4"
        self.models = {"transcription": "recognizer", "video_understanding": "vision"}
        self.client = MagicMock(base_url="https://example.invalid/v1")
        self.session = LightSession(self.client, self.models)

    def mock_media(self, cuts=(0, 2, 5)):
        Path(self.path).touch()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("videoagent_pi.scenes.boundaries", return_value=cuts))
        stack.enter_context(patch("videoagent_pi.memory.probe", return_value={"audio": True}))
        stack.enter_context(patch("videoagent_pi.memory.excerpt_frames", return_value=[b"frame"]))
        stack.enter_context(patch("videoagent_pi.memory.ffmpeg"))
        stack.enter_context(patch("videoagent_light.read_media", return_value=b"wav"))

    def test_vision_resume_preserves_custom_cuts_and_transcript(self):
        self.mock_media((0, 2, 37))
        shots = detect_scenes(self.path, threshold=14)["scenes"]
        self.client.audio.transcriptions.create.return_value = SimpleNamespace(
            segments=[{"start": 1.0, "end": 3.0, "text": "Blue train."}])
        with patch("videoagent_pi.memory.ask_frames", side_effect=["first", ValueError("interrupted")]):
            with self.assertRaisesRegex(ValueError, "interrupted"):
                index_video(self.session, self.path)
        first = get_scene(self.path, shots[0]["scene_id"])
        self.assertEqual(first["description"], "first")
        self.assertEqual(first["transcript"][0]["text"], "Blue train.")
        with patch("videoagent_pi.memory.ask_frames", side_effect=["second", "last"]) as ask:
            result = index_video(self.session, self.path, max_parts=1)
            self.assertEqual((result["cached"], result["remaining"]), (2, 1))
            self.assertTrue(index_video(self.session, self.path)["complete"])
            self.assertEqual(index_video(self.session, self.path)["processed"], 0)
            self.assertEqual(ask.call_count, 2)
        self.assertEqual(get_scene(self.path, shots[1]["scene_id"], 1)["description"], "last")
        self.assertEqual(self.client.audio.transcriptions.create.call_count, 1)
        self.models["video_understanding"] = "new-vision"
        with patch("videoagent_pi.memory.ask_frames", return_value="new"):
            result = index_video(self.session, self.path)
            self.assertEqual((result["processed"], result["cached"]), (3, 1))
        self.assertEqual(search_transcript("blue train")["matches"][0]["scene_ids"],
                         [s["scene_id"] for s in shots])

    def test_absolute_times_across_chunks_and_local_search(self):
        self.mock_media((0, 120, 130))
        self.client.audio.transcriptions.create.side_effect = [
            SimpleNamespace(segments=[SimpleNamespace(start=119, end=120, text="The BLUE,")]),
            SimpleNamespace(segments=[{"start": 0, "end": 1.5, "text": "train."},
                                      {"start": 2, "end": 3, "text": "下一站，"},
                                      {"start": 3, "end": 4, "text": "北京。"},
                                      {"start": 8, "end": 9, "text": "arrives."}]),
        ]
        index_video(self.session, self.path, "transcript", max_parts=1)
        self.assertEqual(search_transcript("blue")["partial"], 1)
        index_video(self.session, self.path, "transcript")
        with patch.dict(os.environ, {}, clear=True):
            result = json.loads(dispatch("search_transcript", {"query": "blue train"})[0]["text"])
        self.assertEqual(result["partial"], 0)
        self.assertEqual(result["matches"][0]["clip"], {"path": self.path, "start": 119, "end": 121.5})
        self.assertEqual(search_transcript("下一站北京")["matches"][0]["start"], 122)
        self.assertEqual(search_transcript("北京 arrives")["total"], 0)
        self.assertFalse(self.client.chat.completions.create.called)
        self.assertEqual(self.client.audio.transcriptions.create.call_args.kwargs["response_format"], "verbose_json")

    def test_filter_paging_replacement_and_symlinks(self):
        self.mock_media()
        Path("second.mp4").touch()
        self.client.audio.transcriptions.create.return_value = SimpleNamespace(
            segments=[{"start": 0, "end": 1, "text": "Hello"}])
        for path in (self.path, "second.mp4"):
            index_video(self.session, path, "transcript")
        self.assertEqual(search_transcript("hello", limit=1)["next_offset"], 1)
        self.assertEqual(search_transcript("hello", offset=1)["matches"][0]["path"], "second.mp4")
        self.assertEqual(search_transcript("hello", self.path)["total"], 1)
        Path(self.path).write_bytes(b"replaced")
        self.assertEqual(search_transcript("hello", self.path)["stale"], 1)
        detect_scenes(self.path)
        self.assertEqual(search_transcript("hello", self.path)["indexed"], 0)
        Path("second.mp4").unlink()
        Path("second.mp4").symlink_to(self.path)
        self.assertEqual(search_transcript("hello")["total"], 0)
        for name in ("second.mp4", "../outside.mp4"):
            with self.assertRaises(ValueError):
                search_transcript("hello", name)

    def test_reject_untimed_or_invalid_speech_without_caching(self):
        self.mock_media()
        for response in (SimpleNamespace(text="hello"), SimpleNamespace(segments=[dict(start=0, end=-1, text="x")])):
            self.client.audio.transcriptions.create.return_value = response
            with self.assertRaises(ValueError):
                index_video(self.session, self.path, "transcript")
        self.assertEqual(search_transcript("hello")["indexed"], 0)
        self.client.audio.transcriptions.create.return_value = SimpleNamespace(segments=[], text="")
        self.assertTrue(index_video(self.session, self.path, "transcript")["complete"])
        self.assertEqual(search_transcript("hello")["indexed"], 1)

    def test_local_transcript_cli_needs_no_key(self):
        self.mock_media()
        cli.CONFIG.parent.mkdir(parents=True)
        cli.CONFIG.write_text("models: {transcription: 'local:small'}\n")
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), patch("videoagent_light.OpenAI") as api, \
                patch("videoagent_light.local_segments", return_value=[SimpleNamespace(start=1, end=2, text="Hello.")]), \
                redirect_stdout(output):
            self.assertEqual(cli.main(["index", self.path, "--mode", "transcript"]), 0)
            cli.CONFIG.write_text("invalid: [")
            self.assertEqual(cli.main(["search-transcript", "hello", "--video", self.path]), 0)
            api.assert_not_called()
        self.assertIn("1.000-2.000s  Hello.", output.getvalue())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_worker_real_media_and_timeline(self):
        ffmpeg("-f", "lavfi", "-i", "color=c=blue:size=192x144:rate=24", "-f", "lavfi", "-i", "sine",
               "-t", "2", "-c:v", "libx264", "-c:a", "aac", self.path)
        ffmpeg("-i", self.path, "-an", "-c:v", "copy", "silent.mp4")
        self.client.audio.transcriptions.create.return_value = SimpleNamespace(
            segments=[{"start": 0.1, "end": 1.4, "text": "Hello."}])
        self.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Blue."))])
        with patch.dict(os.environ, VA_MODELS=json.dumps(self.models), VA_API_KEY="test"), \
                patch("videoagent_light.OpenAI") as factory:
            factory.return_value.__enter__.return_value = self.client
            result = json.loads(dispatch("index_video", {"path": self.path})[0]["text"])
        self.assertEqual(result["processed"], 2)
        self.assertEqual(get_scene(self.path, result["first_scene_id"])["description"], "Blue.")
        self.assertTrue(self.client.audio.transcriptions.create.call_args.kwargs["file"][1].startswith(b"RIFF"))
        hit = search_transcript("hello")["matches"][0]
        dispatch("create_timeline", {"path": "edit.timeline", "clips": [hit["clip"]]})
        self.assertTrue(Path("edit.timeline").is_file())
        self.assertFalse(index_video(self.session, "silent.mp4", "transcript")["has_audio"])
        self.assertEqual(self.client.audio.transcriptions.create.call_count, 1)
