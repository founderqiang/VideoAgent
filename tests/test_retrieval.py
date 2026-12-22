"""Rank workspace clips without a live model, including real FFmpeg frame comparisons."""

import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import videoagent_cli as cli
from videoagent_light import LightSession
from videoagent_pi.retrieval import find_similar_shots, search_video
from videoagent_pi.scenes import database, detect_scenes, get_scene
from videoagent_pi.worker import dispatch
from videoagent_pi.workspace import ffmpeg


def embeddings(model, input, encoding_format):
    # Reverse the response to exercise provider-supplied indices.
    def vector(text):
        if "water" in text or "sea" in text:
            return [3, 0]
        if "boat" in text:
            return [4, 1]
        return [0, 7]

    return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=vector(input[i]))
                                 for i in reversed(range(len(input)))])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        self.client = MagicMock(base_url="https://example.invalid/v1")
        self.embed = self.client.embeddings.create
        self.embed.side_effect = embeddings
        self.session = LightSession(self.client, {"embedding": "test"})

    def scan(self, name, cuts, captions):
        Path(name).touch()
        with patch("videoagent_pi.scenes.boundaries", return_value=cuts):
            scenes = detect_scenes(name)["scenes"]
        scan = scenes[0]["scene_id"].split("-")[0]
        with database() as db, db:
            db.executemany("INSERT INTO index_parts VALUES (?, 'visual', 'v1', ?, ?, ?)",
                           [(scan, *caption) for caption in captions])
        return [scene["scene_id"] for scene in scenes]

    def test_scoped_search_multiple_files_and_stale_cache(self):
        self.scan("a.mp4", [0, 2, 3], [(0, 2, "desk")])
        self.scan("b.mp4", [0, 5], [(0, 5, "boat")])
        result = search_video(self.session, "sea", "a.mp4")
        self.assertEqual(result["windows_without_text"], 1)
        self.assertEqual(self.embed.call_args.kwargs["input"], ["sea", "desk"])
        result = search_video(self.session, "sea", limit=1)
        self.assertEqual(result["matches"][0]["clip"], {"path": "b.mp4", "start": 0, "end": 5})
        self.assertAlmostEqual(result["matches"][0]["score"], 0.97014)
        self.assertEqual(self.embed.call_args.kwargs["input"], ["sea", "boat"])
        Path("b.mp4").write_bytes(b"changed")
        result = search_video(self.session, "sea")
        self.assertEqual(result["stale"], 1)
        self.assertEqual([m["path"] for m in result["matches"]], ["a.mp4"])
        self.assertEqual(self.embed.call_args.kwargs["input"], ["sea"])
        with self.assertRaises(ValueError):
            search_video(self.session, "sea", "../outside.mp4")

    def test_dialogue_and_caption_invalidation(self):
        scene = self.scan("a.mp4", [0, 2, 4], [(0, 2, "desk"), (2, 4, "street")])[0]
        search_video(self.session, "sea")
        with database() as db, db:
            db.execute("INSERT INTO index_parts VALUES (?, 'transcript', 'v1', 0, 4, ?)",
                       (scene.split("-")[0], json.dumps([{"text": "water", "start": 2, "end": 3}])))
        result = search_video(self.session, "sea")
        self.assertEqual(result["matches"][0]["start"], 2)
        self.assertEqual(self.embed.call_args.kwargs["input"], ["sea", "street\nwater"])
        self.session.models["embedding"] = "other-model"
        search_video(self.session, "sea")
        self.assertEqual(len(self.embed.call_args.kwargs["input"]), 3)
        self.client.base_url = "https://other.invalid/v1"
        search_video(self.session, "sea")
        self.assertEqual(len(self.embed.call_args.kwargs["input"]), 3)
        with patch("videoagent_pi.scenes.boundaries", return_value=[0, 4]):
            detect_scenes("a.mp4", threshold=15)
        with database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM retrieval_features").fetchone()[0], 0)

    def test_reference_window_and_cross_video_scope(self):
        first, second = self.scan("a.mp4", [0, 40, 74],
                                  [(0, 30, "desk"), (30, 40, "sea"), (40, 70, "street"), (70, 74, "boat")])
        other = self.scan("b.mp4", [0, 5], [(0, 5, "water")])[0]
        result = find_similar_shots(self.session, "a.mp4", first, 1, mode="semantic")
        self.assertEqual([m["scene_id"] for m in result["matches"]], [second])
        hit = result["matches"][0]
        self.assertEqual(hit["window_index"], 1)
        self.assertEqual(get_scene("a.mp4", second, 1)["window"]["start"], hit["clip"]["start"])
        result = find_similar_shots(self.session, "a.mp4", first, 1, mode="semantic", workspace=True)
        self.assertEqual([m["scene_id"] for m in result["matches"]], [other, second])
        self.assertEqual(self.embed.call_args.kwargs["input"], ["water"])
        with self.assertRaises(ValueError):
            find_similar_shots(self.session, "a.mp4", other, workspace=True)
        with self.assertRaises(ValueError):
            find_similar_shots(self.session, "a.mp4", first, 2)

    def test_bad_embeddings_do_not_enter_cache(self):
        self.scan("a.mp4", [0, 1], [(0, 1, "water")])
        self.embed.side_effect = None
        for values in ([], [[1], [0]], [[1], [float("nan")]], [[1]], [[1, 2], [1]]):
            self.embed.return_value = SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=v) for i, v in enumerate(values)])
            with self.assertRaises(ValueError):
                search_video(self.session, "sea")
        with database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM retrieval_features").fetchone()[0], 0)

    def test_retry_only_embeds_missing_windows(self):
        self.scan("a.mp4", list(range(18)), [(i, i + 1, f"boat {i}") for i in range(17)])

        def changed_model(**kwargs):
            response = embeddings(**kwargs)
            if self.embed.call_count == 2:
                for item in response.data:
                    item.embedding.append(1)
            return response

        self.embed.side_effect = changed_model
        with self.assertRaisesRegex(ValueError, "dimensions"):
            search_video(self.session, "sea")
        self.embed.side_effect = embeddings
        result = search_video(self.session, "sea")
        self.assertEqual(result["searched_windows"], 17)
        self.assertEqual(self.embed.call_args.kwargs["input"], ["sea", "boat 15", "boat 16"])
        with database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM retrieval_features").fetchone()[0], 17)

    def test_worker_and_cli_use_provider_without_reindexing(self):
        self.scan("a.mp4", [0, 2], [(0, 2, "water")])
        cli.CONFIG.parent.mkdir(parents=True)
        cli.CONFIG.write_text("provider: {base_url: 'http://localhost:9999/v1'}\nmodels: {embedding: custom}\n")
        output = io.StringIO()
        env = dict(VA_MODELS=json.dumps(self.session.models), VA_API_KEY="test", VA_BASE_URL="http://localhost:9999/v1")
        with patch.dict(os.environ, env, clear=True), patch("videoagent_light.OpenAI") as factory, redirect_stdout(output):
            factory.return_value.__enter__.return_value = self.client
            result = json.loads(dispatch("search_video", {"query": "sea", "path": "a.mp4"})[0]["text"])
            self.assertEqual(result["matches"][0]["path"], "a.mp4")
            self.assertEqual(cli.main(["search-video", "sea", "--video", "a.mp4"]), 0)
            self.assertEqual(factory.call_args.kwargs["base_url"], env["VA_BASE_URL"])
            self.assertEqual(self.embed.call_args.kwargs["model"], "custom")
        self.assertIn("0.000-2.000s", output.getvalue())
        self.client.chat.completions.create.assert_not_called()
        self.client.audio.transcriptions.create.assert_not_called()

    def test_missing_index_and_invalid_options(self):
        ref = self.scan("a.mp4", [0, 2], [])[0]
        self.assertFalse(search_video(self.session, "sea")["matches"])
        with self.assertRaises(ValueError):
            find_similar_shots(self.session, "a.mp4", ref)
        for args in ({"query": " "}, {"query": "sea", "limit": 0}, {"query": "sea", "limit": 21}):
            with self.assertRaises(ValueError):
                search_video(self.session, **args)
        self.embed.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
    def test_offline_layout_cache_and_hybrid_reranking(self):
        ids = []
        for name, x, caption in [("ref.mp4", 10, "sea"), ("right.mp4", 110, "water"), ("left.mp4", 12, "boat")]:
            ffmpeg("-f", "lavfi", "-i", f"color=red:s=180x100:r=24,drawbox=x={x}:y=10:w=60:h=80:c=white:t=fill",
                   "-t", "1", "-c:v", "libx264", name)
            scene_id = detect_scenes(name)["scenes"][0]["scene_id"]
            ids.append(scene_id)
            with database() as db, db:
                db.execute("INSERT INTO index_parts VALUES (?, 'visual', 'v1', 0, 1, ?)",
                           (scene_id.split("-")[0], caption))
        args = dict(path="ref.mp4", scene_id=ids[0], workspace=True)
        with patch.dict(os.environ, {"PATH": os.environ["PATH"]}, clear=True):
            output = json.loads(dispatch("find_similar_shots", dict(args, mode="visual"))[0]["text"])
            self.assertEqual(output["matches"][0]["scene_id"], ids[2])
            with redirect_stdout(io.StringIO()), patch("videoagent_cli.load_config", side_effect=AssertionError):
                self.assertEqual(cli.main(["similar-shots", "ref.mp4", ids[0], "--mode", "visual", "--workspace"]), 0)
        with patch("videoagent_pi.retrieval.ffmpeg", side_effect=AssertionError):
            semantic = find_similar_shots(self.session, **args, mode="semantic")
            self.assertEqual(semantic["matches"][0]["scene_id"], ids[1])
            hybrid = find_similar_shots(self.session, **args)
            self.assertEqual(hybrid["matches"][0]["scene_id"], ids[2])
            self.assertEqual(self.embed.call_count, 1)
        dispatch("create_timeline", {"path": "matches.timeline", "clips": [hybrid["matches"][0]["clip"]]})
        self.assertTrue(Path("matches.timeline").is_file())
