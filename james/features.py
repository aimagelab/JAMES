from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ._vendor.inflect import singularize
from .chair import Chair

RANK_WEIGHTS = 1.0 / np.arange(1, 6)
LOG_FLOOR = 1e-12


def entity_map(vocab: Sequence[str], chair: Chair) -> dict[int, tuple[str, str]]:
    """Token id -> (CHAIR word, class) for the vocabulary pieces that spell a
    single-word CHAIR object (case-insensitive, word-start mark stripped,
    singular or plural)."""
    objects = {o for o in chair.mscoco_objects if o.strip() and " " not in o.strip()}
    out = {}
    for i, t in enumerate(vocab):
        s = t.replace("▁", "").lower()
        if len(s) < 2 or not s.isalpha():
            continue
        for w in (s, singularize(s)):
            if w in objects:
                out[i] = (w, chair.inverse_synonym_dict[w])
                break
    return out


@dataclass
class VocabMaps:
    """Single-token forms of every CHAIR word (``word``) and class (``cls``)."""

    word: dict[str, list[int]]
    cls: dict[str, list[int]]

    @classmethod
    def build(cls, vocab: Sequence[str], chair: Chair) -> VocabMaps:
        wid: dict[str, list[int]] = {}
        cid: dict[str, list[int]] = {}
        for t, (w, c) in entity_map(vocab, chair).items():
            wid.setdefault(w, []).append(t)
            cid.setdefault(c, []).append(t)
        return cls(wid, cid)

    def to_json(self) -> dict:
        return {"word": self.word, "class": self.cls}

    @classmethod
    def from_json(cls, d: dict) -> VocabMaps:
        return cls({k: list(v) for k, v in d["word"].items()}, {k: list(v) for k, v in d["class"].items()})


def _cells(top5: np.ndarray, ids: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Top-1 count and rank-weighted top-5 count of ``ids`` per layer: ``top5`` is
    ``[L, P, 5]`` (sinks = -1)."""
    hit = np.isin(top5, list(ids))
    return hit[:, :, 0].sum(1), (hit / np.arange(1, 6)).sum((1, 2))


def lens_features(top5: np.ndarray, max_prob_start: np.ndarray, word: str, cls: str, start_token: int,
                  maps: VocabMaps) -> np.ndarray:
    """Visual-evidence vector of one mention.

    Args:
        top5: ``[L, P, 5]`` int top-5 readout ids of every patch at hidden-state
            indices ``1..L`` (``-1`` on sink patches).
        max_prob_start: ``[L]`` max over non-sink patches of ``p_l(s_m)``.
        word: Singular CHAIR word of the mention.
        cls: Its CHAIR class.
        start_token: ``s_m``, the generated token covering the word's first character.
        maps: Single-token forms of the CHAIR words / classes of this tokenizer.

    Returns:
        ``[4 L + 2 + L]`` float64: cells, flags, ``c_o``.
    """
    L = top5.shape[0]
    cells = np.zeros((L, 4))
    w_ids, c_ids = maps.word.get(word, []), maps.cls.get(cls, [])
    if not w_ids and not c_ids:            # first-sub-token fallback (word cells only)
        w_ids = [start_token]
    for j, ids in enumerate((w_ids, c_ids)):
        if ids:
            n1, n5 = _cells(top5, ids)
            cells[:, 2 * j], cells[:, 2 * j + 1] = n1, n5
    cells = np.log1p(cells)
    flags = np.array([word in maps.word, cls in maps.cls], dtype=np.float64)
    # float32 as the probabilities are computed (and as the released detectors were trained)
    c_o = np.log(np.clip(np.asarray(max_prob_start, dtype=np.float32), LOG_FLOOR, None)).astype(np.float64)
    return np.concatenate([cells.reshape(-1), flags, c_o])


def n_lens_features(n_layers: int) -> int:
    return 5 * n_layers + 2


def hidden_feature(h: np.ndarray) -> np.ndarray:
    """The decoding state as the detector reads it: rounded through fp16, non-finite
    values clamped (Gemma's largest residuals saturate fp16)."""
    x = np.asarray(h, dtype=np.float16).astype(np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=65504.0, neginf=-65504.0)
