from __future__ import annotations

from pathlib import Path

#: Released checkpoints (J-List + JAMES) on the Hugging Face Hub, by base model.
RELEASES = {
    "llava-hf/llava-1.5-7b-hf": "aimagelab/JAMES-LLaVA-1.5-7b",
    "llava-hf/llava-1.5-13b-hf": "aimagelab/JAMES-LLaVA-1.5-13b",
    "google/gemma-3-4b-it": "aimagelab/JAMES-Gemma-3-4b-it",
    "google/gemma-3-12b-it": "aimagelab/JAMES-Gemma-3-12b-it",
    "Qwen/Qwen3.5-4B": "aimagelab/JAMES-Qwen3.5-4b",
    "Qwen/Qwen3.5-9B": "aimagelab/JAMES-Qwen3.5-9b",
}


def resolve(weights: str | Path, revision: str | None = None) -> Path:
    """Local directory of a checkpoint: ``weights`` itself if it is a directory, otherwise a Hub repo id
    (``aimagelab/JAMES-...``, or the base model id of a released checkpoint) downloaded to the HF cache."""
    path = Path(weights)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    repo = RELEASES.get(str(weights), str(weights))
    return Path(snapshot_download(repo, revision=revision))
