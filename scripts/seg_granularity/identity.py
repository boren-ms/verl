import hashlib
import importlib.metadata
import json
from functools import lru_cache
from pathlib import Path


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=4096)
def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_identity(root):
    sources = {}
    for directory in (Path(__file__).parent, root / "runtime/src", root / "runtime/plugins"):
        for path in sorted(directory.rglob("*.py")):
            if not path.name.startswith("test_"):
                sources[str(path.relative_to(root))] = file_digest(path)
    sources["runtime/postproc.py"] = file_digest(root / "runtime/postproc.py")
    return dict(
        sources=sources,
        packages={
            name: importlib.metadata.version(name)
            for name in ("torch", "torchaudio", "meeteval", "uroman", "jiwer", "opencc", "whisper-normalizer")
        },
        model_sha256=file_digest(root / "torch/hub/checkpoints/model.pt"),
        md_eval_sha256=file_digest(root / ".venv/lib/python3.12/site-packages/meeteval/der/md-eval-22.pl"),
    )


def group_identity(group):
    sessions = []
    for session in group["sessions"]:
        bound = {key: value for key, value in session.items() if key != "audio"}
        bound["audio_sha256"] = file_digest(Path(session["audio"]))
        sessions.append(bound)
    return canonical_digest(
        dict(
            group={key: value for key, value in group.items() if key not in ("sessions", "source")},
            sessions=sessions,
        )
    )


def text_identity(group):
    return canonical_digest(
        [
            group["run_fingerprint"],
            group["dataset"],
            group["language"],
            [
                {key: session[key] for key in ("id", "transcript", "metadata", "cached") if key in session}
                for session in group["sessions"]
            ],
            group.get("cached"),
        ]
    )
