"""Rank indexed shot windows by meaning and by local frame layout."""

import hashlib
import math
from array import array
from dataclasses import dataclass
from operator import mul

from .scenes import WINDOW_SECONDS, current_videos, database, fingerprint, scene_info, window_memory
from .workspace import VIDEO, ffmpeg, local, source


@dataclass(frozen=True)
class Window:
    path: str
    scan: str
    number: int
    index: int
    start: float
    end: float
    text: str

    @property
    def scene_id(self):
        return f"{self.scan}-{self.number}"

    def match(self, score):
        clip = {"path": self.path, "start": self.start, "end": self.end}
        return {**clip, "clip": clip, "scene_id": self.scene_id, "window_index": self.index,
                "score": round(score, 5), "excerpt": self.text[:400]}


def windows(db, videos, visual_only):
    for video in videos:
        scan = video["scan"]
        for row in db.execute("SELECT * FROM scenes WHERE scan=? ORDER BY number", (scan,)):
            for i in range(scene_info(scan, row)["window_count"]):
                start = row["start"] + i * WINDOW_SECONDS
                end = min(start + WINDOW_SECONDS, row["end"])
                text = ""
                if not visual_only:
                    memory = window_memory(db, scan, start, end)
                    speech = " ".join(c["text"] for c in memory.get("transcript", ()))
                    text = (memory.get("description", "") + "\n" + speech).strip()[:3000]
                yield Window(video["path"], scan, row["number"], i, start, end, text)


def cached(db, scan, profile, item):
    row = db.execute("SELECT data FROM retrieval_features WHERE scan=? AND profile=? AND item=?",
                     (scan, profile, item)).fetchone()
    return row["data"] if row else None


def save(db, features):
    with db:
        db.executemany("INSERT OR REPLACE INTO retrieval_features(scan,profile,item,data) VALUES (?,?,?,?)",
                       features)


def embed(client, model, texts):
    result = client.embeddings.create(model=model, input=texts, encoding_format="float")
    vectors = [None] * len(texts)
    for item in result.data or []:
        index = item.index
        if type(index) is not int or not 0 <= index < len(texts) or vectors[index] is not None:
            raise ValueError("Invalid embedding response order.")
        values = item.embedding
        if not isinstance(values, list) or not all(isinstance(x, (int, float)) for x in values):
            raise ValueError("Expected numeric embeddings.")
        norm = math.hypot(*values)
        if not math.isfinite(norm) or not norm:
            raise ValueError("Invalid embedding vector.")
        vectors[index] = array("f", (x / norm for x in values))
    if None in vectors or len({len(v) for v in vectors}) != 1:
        raise ValueError("Incomplete or inconsistent embedding response.")
    return vectors


def semantic_scores(db, session, candidates, query, reference):
    model = session.models.get("embedding")
    if not isinstance(model, str) or not model.strip() or model == "none":
        raise ValueError("Configure models.embedding or use visual mode for similar shots.")
    profile = hashlib.sha256(f"text-v1:{session.client.base_url}:{model}".encode()).hexdigest()
    # Key by actual content, so adding a transcript doesn't invalidate unrelated shots.
    vectors, missing = {}, {}
    for shot in ([reference] if reference else []) + candidates:
        if shot.text in vectors:
            continue
        item = hashlib.sha256(shot.text.encode()).hexdigest()
        data = cached(db, shot.scan, profile, item)
        if data is not None:
            vectors[shot.text] = array("f", data)
        else:
            missing.setdefault(shot.text, set()).add((shot.scan, profile, item))

    # Save completed batches independently. A free-form query never goes into SQLite.
    texts = [text for text in missing if text not in vectors]
    if query is not None and query not in vectors and query not in missing:
        texts.insert(0, query)
    dimensions = {len(v) for v in vectors.values()}
    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]
        results = embed(session.client, model, batch)
        dimensions.add(len(results[0]))
        if len(dimensions) != 1:
            raise ValueError("Embedding dimensions changed. Check models.embedding and the configured endpoint.")
        vectors.update(zip(batch, results))
        save(db, ((*key, vectors[text].tobytes()) for text in batch for key in missing.get(text, ())))
    target = vectors[reference.text if reference else query]
    if len(dimensions) != 1:
        raise ValueError("Embedding dimensions changed. Check models.embedding and the configured endpoint.")
    return [(sum(map(mul, target, vectors[shot.text])), shot) for shot in candidates]


def layout(db, shot):
    """Compare a coarse spatial RGB grid rather than a position-independent color histogram."""
    profile = "rgb-grid-v1"
    item = f"{shot.start}:{shot.end}"
    data = cached(db, shot.scan, profile, item)
    if data is None:
        video = local(shot.path, VIDEO)
        duration = shot.end - shot.start
        filters = f"trim=duration={duration},fps=1/{duration}:start_time=0,scale=12:8:flags=area"
        data = ffmpeg("-ss", str(shot.start), "-t", str(duration), "-threads", "2", *source(video),
                      "-map", "0:v:0", "-vf", filters, "-frames:v", "1", "-threads", "1",
                      "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1")
        if len(data) != 12 * 8 * 3:
            raise ValueError(f"Cannot sample {shot.scene_id} at {shot.start:.3f}s.")
        save(db, [(shot.scan, profile, item, data)])
    return data


def ranked(db, session, candidates, mode, limit, query=None, reference=None):
    if not candidates:
        return []
    if mode == "visual":
        scores = [(0, shot) for shot in candidates]
    else:
        scores = semantic_scores(db, session, candidates, query, reference)
    if mode == "hybrid":
        # Only decode a shortlist, without letting one long shot crowd out other shots.
        scores.sort(key=lambda pair: -pair[0])
        shortlist = {}
        for score, shot in scores:
            shortlist.setdefault(shot.scene_id, (score, shot))
        scores = list(shortlist.values())[:max(12, limit * 3)]
    if mode != "semantic":
        anchor = layout(db, reference)
        reranked = []
        for semantic, shot in scores:
            visual = 1 - math.dist(anchor, layout(db, shot)) / (255 * math.sqrt(len(anchor)))
            score = visual if mode == "visual" else 0.6 * semantic + 0.4 * visual
            reranked.append((score, shot))
        scores = reranked
    matches, seen = [], set()
    for score, shot in sorted(scores, key=lambda pair: -pair[0]):
        if reference and shot.scene_id in seen:
            continue
        matches.append(shot.match(score))
        seen.add(shot.scene_id)
        if len(matches) == limit:
            break
    return matches


def retrieve(session, path, limit, mode, *, query=None, anchor=None, workspace=False):
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Use a limit between 1 and 20.")
    with database() as db:
        videos, stale = current_videos(db, None if workspace else path)
        reference = None
        candidates = []
        missing = 0
        for shot in windows(db, videos, mode == "visual"):
            if anchor and shot.scene_id == anchor[0]:
                if shot.path == path and shot.index == anchor[1]:
                    reference = shot
                continue
            if mode != "visual" and not shot.text:
                missing += 1
                continue
            candidates.append(shot)
        if anchor and not reference:
            raise ValueError("Unknown or stale reference window. Run detect_scenes and check window_index.")
        if reference and mode != "visual" and not reference.text:
            raise ValueError("Index the reference shot with index_video or use visual mode.")
        matches = ranked(db, session, candidates, mode, limit, query, reference)
        for video in videos:
            if fingerprint(local(video["path"], VIDEO)) != video["fingerprint"]:
                raise ValueError("Video changed during search. Update its index and try again.")
    return {"matches": matches, "mode": mode, "videos": len(videos), "stale": stale,
            "searched_windows": len(candidates), "windows_without_text": missing}


def search_video(session, query, path=None, limit=5):
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000:
        raise ValueError("Describe the moment in 1 to 1000 characters.")
    return retrieve(session, path, limit, "semantic", query=query.strip())


def find_similar_shots(session, path, scene_id, window_index=0, mode="hybrid", workspace=False, limit=5):
    if mode not in ("semantic", "visual", "hybrid"):
        raise ValueError("Choose hybrid, visual or semantic.")
    if type(window_index) is not int or window_index < 0 or type(workspace) is not bool:
        raise ValueError("Use a zero-based window_index and a boolean workspace flag.")
    return retrieve(session, str(local(path, VIDEO)), limit, mode,
                    anchor=(scene_id, window_index), workspace=workspace)
