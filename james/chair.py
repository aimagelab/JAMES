from __future__ import annotations

import json
import os
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources

import numpy as np

from ._vendor.inflect import singularize

_DOUBLE_WORDS = ['motor bike', 'motor cycle', 'air plane', 'traffic light', 'street light', 'traffic signal', 'stop light',
                 'fire hydrant', 'stop sign', 'parking meter', 'suit case', 'sports ball', 'baseball bat', 'baseball glove',
                 'tennis racket', 'wine glass', 'hot dog', 'cell phone', 'mobile phone', 'teddy bear', 'hair drier',
                 'potted plant', 'bow tie', 'laptop computer', 'stove top oven', 'hot dog', 'teddy bear', 'home plate',
                 'train track']
_ANIMAL_WORDS = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'animal', 'cub']
_VEHICLE_WORDS = ['jet', 'train']


def _word_tokenize(text: str) -> list[str]:
    import nltk

    return nltk.word_tokenize(text)


class Chair:
    """The CHAIR vocabulary (``mscoco_objects``, ``inverse_synonym_dict``) and, when
    ``coco_annotations`` is given, the ground-truth objects of every COCO 2014
    image (``imid_to_objects``)."""

    def __init__(self, coco_annotations: str | None = None) -> None:
        text = resources.files("james.data").joinpath("chair_synonyms.txt").read_text()
        synonyms = [s.strip().split(', ') for s in text.splitlines()]
        self.mscoco_objects: list[str] = []
        self.inverse_synonym_dict: dict[str, str] = {}
        for synonym in synonyms:
            self.mscoco_objects.extend(synonym)
            for s in synonym:
                self.inverse_synonym_dict[s] = synonym[0]
        self._objects = set(self.mscoco_objects)
        self.double_word_dict = {w: w for w in _DOUBLE_WORDS}
        for w in _ANIMAL_WORDS:
            self.double_word_dict[f'baby {w}'] = w
            self.double_word_dict[f'adult {w}'] = w
        for w in _VEHICLE_WORDS:
            self.double_word_dict[f'passenger {w}'] = w
        self.double_word_dict['bow tie'] = 'tie'
        self.double_word_dict['toilet seat'] = 'toilet'
        self.double_word_dict['wine glas'] = 'wine glass'
        self.imid_to_objects: dict[int, set[str]] = {}
        if coco_annotations is not None:
            self.load_ground_truth(coco_annotations)

    # -- vocabulary ---------------------------------------------------------- #
    def caption_to_words(self, caption: str) -> tuple[list[str], list[str], list[int], list[str]]:
        """``(words, classes, token indices, merged words)`` of the CHAIR objects in ``caption``."""
        words = [singularize(w) for w in _word_tokenize(caption.lower())]
        i, merged, idxs = 0, [], []
        while i < len(words):
            idxs.append(i)
            double = ' '.join(words[i:i + 2])
            if double in self.double_word_dict:
                merged.append(self.double_word_dict[double])
                i += 2
            else:
                merged.append(words[i])
                i += 1
        words = merged
        if ('toilet' in words) & ('seat' in words):
            words = [w for w in words if w != 'seat']
        idxs = [idxs[k] for k, w in enumerate(words) if w in self._objects]
        words = [w for w in words if w in self._objects]
        return words, [self.inverse_synonym_dict[w] for w in words], idxs, merged

    def object_class(self, word: str) -> str:
        """CHAIR class of a mention word (the word itself when it is not a synonym)."""
        return self.inverse_synonym_dict.get(singularize(word), word)

    # -- ground truth -------------------------------------------------------- #
    def load_ground_truth(self, coco_annotations: str) -> None:
        """Ground-truth classes of every COCO 2014 image from ``instances_{train,val}2014.json``
        and ``captions_{train,val}2014.json`` in ``coco_annotations`` (a directory), or from a
        pickle written by :meth:`save_ground_truth`."""
        if os.path.isfile(coco_annotations):
            self.imid_to_objects = pickle.load(open(coco_annotations, "rb"))
            return
        objects: dict[int, list[str]] = defaultdict(list)
        cats: dict[int, str] = {}
        for split in ("val", "train"):
            inst = json.load(open(os.path.join(coco_annotations, f"instances_{split}2014.json")))
            cats.update({c["id"]: c["name"] for c in inst["categories"]})
            for a in inst["annotations"]:
                objects[a["image_id"]].append(self.inverse_synonym_dict[cats[a["category_id"]]])
        for split in ("val", "train"):
            caps = json.load(open(os.path.join(coco_annotations, f"captions_{split}2014.json")))
            for a in caps["annotations"]:
                objects[a["image_id"]].extend(self.caption_to_words(a["caption"])[1])
        self.imid_to_objects = {k: set(v) for k, v in objects.items()}

    def save_ground_truth(self, path: str) -> None:
        pickle.dump(self.imid_to_objects, open(path, "wb"))


@dataclass(frozen=True)
class Mention:
    """One object mention of a generated description.

    Attributes:
        word: The caption token (lower case, as written: ``"dogs"``).
        token_id: The generated token covering the word's first character.
        token_index: Its index in the generated sequence (0 = first generated token).
        label: 1 grounded / 0 hallucinated (CHAIR), or ``None`` without ground truth.
    """

    word: str
    token_id: int
    token_index: int
    label: int | None = None

    @property
    def singular(self) -> str:
        return singularize(self.word)


def char_ends(tokenizer, gen_ids: list[int]) -> tuple[str, np.ndarray]:
    """``(answer, ends)``: the stripped decoded answer and, per generated token, the
    character offset just after it in ``answer``."""
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
    answer = raw.strip()
    shift = len(raw) - len(raw.lstrip())
    ends = np.array([len(tokenizer.decode(gen_ids[:t + 1], skip_special_tokens=True)) - shift for t in range(len(gen_ids))])
    return answer, ends


def find_mentions(chair: Chair, answer: str, gen_ids: list[int], ends: np.ndarray,
                  image_id: int | None = None) -> list[Mention]:
    """The CHAIR object mentions of ``answer``, one per distinct word, each mapped to the
    generated token covering the first character of its first whole-word occurrence.

    With ``image_id`` (and ground truth loaded) mentions carry their label and are
    ordered as in the training rows: grounded words first, then hallucinated ones."""
    tokens = _word_tokenize(answer.lower())
    words, classes, idxs, _ = chair.caption_to_words(answer)
    if image_id is None:
        groups = [(None, idxs)]
    else:
        gt = chair.imid_to_objects[image_id]
        groups = [(1, [i for i, c in zip(idxs, classes) if c in gt]), (0, [i for i, c in zip(idxs, classes) if c not in gt])]
    low = answer.lower()
    rows, seen = [], set()
    for label, group in groups:
        for i in group:
            w = tokens[i]
            if (label, w) in seen:
                continue
            seen.add((label, w))
            m = re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", low)
            if m is None:
                continue
            t = int(np.searchsorted(ends, m.start(), side="right"))
            if t >= len(gen_ids):
                continue
            rows.append(Mention(word=w, token_id=int(gen_ids[t]), token_index=t, label=label))
    return rows


def find_mentions_by_token(chair: Chair, tokenizer, answer: str, gen_ids: list[int],
                           image_id: int | None = None) -> list[Mention]:
    """GLSim's original mapping, used for LLaVA-1.5: the mention token is the first
    id of ``tokenizer(word)`` (with LLaMA's prefix space, e.g. ``"▁dog"``) and its
    index the first occurrence of that id in the generated ids; words never generated
    as that token are skipped."""
    tokens = _word_tokenize(answer.lower())
    words, classes, idxs, _ = chair.caption_to_words(answer)
    if image_id is None:
        groups = [(None, idxs)]
    else:
        gt = chair.imid_to_objects[image_id]
        groups = [(1, [i for i, c in zip(idxs, classes) if c in gt]), (0, [i for i, c in zip(idxs, classes) if c not in gt])]
    ids = np.asarray(gen_ids)
    rows, seen = [], set()
    for label, group in groups:
        for i in group:
            w = tokens[i]
            if (label, w) in seen:
                continue
            seen.add((label, w))
            tok = int(tokenizer(w, add_special_tokens=False).input_ids[0])
            hit = np.flatnonzero(ids == tok)
            if len(hit):
                rows.append(Mention(word=w, token_id=tok, token_index=int(hit[0]), label=label))
    return rows
