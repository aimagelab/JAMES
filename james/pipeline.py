from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .chair import Chair, Mention, char_ends, find_mentions, find_mentions_by_token
from .detector import James
from .features import hidden_feature, lens_features
from .jlist import JList
from .vlm import VLM, LlavaVLM, detect_sinks, load_vlm

#: Decoding of the training / evaluation descriptions (GLSim protocol).
GENERATION = dict(do_sample=True, temperature=0.1, top_k=0, top_p=1.0, repetition_penalty=1.0, max_new_tokens=512)


@dataclass
class ScoredMention:
    word: str
    object_class: str
    token_index: int
    token: str
    p_hallucination: float
    label: int | None = None


@dataclass
class PatchReadout:
    """J-List readouts of the image block of one image.

    Attributes:
        top5: ``[L, P, 5]`` int32 top-5 token ids per patch at hidden-state indices ``1..L`` (-1 = sink).
        sinks: ``[L, P]`` bool.
        max_prob: token id -> ``[L]`` max over non-sink patches of the readout probability.
    """

    top5: np.ndarray
    sinks: np.ndarray
    max_prob: dict[int, np.ndarray]


@torch.no_grad()
def read_patches(model: VLM, jlist: JList, image_states: list[torch.Tensor], token_ids: list[int], *,
                 chunk: int = 4096) -> PatchReadout:
    """Read the image block through J-List. ``image_states[l]`` is ``[P, d]`` at hidden-state
    index ``l`` (index 0 included, only used for indexing)."""
    L = model.n_layers
    P = image_states[0].shape[0]
    toks = sorted(set(int(t) for t in token_ids))
    tok_t = torch.tensor(toks, device=image_states[0].device, dtype=torch.long)
    top5 = np.full((L, P, 5), -1, np.int32)
    sinks = np.zeros((L, P), bool)
    best = np.zeros((L, len(toks)), np.float32)
    for b in range(1, L + 1):
        h = image_states[b]
        s = detect_sinks([h], torch.arange(P)) if model.remove_sinks else torch.zeros(P, dtype=torch.bool)
        s = s.to(h.device)
        tk, lp = [], []
        for i in range(0, P, chunk):
            lg = jlist.logits(model, h[i:i + chunk], b)
            tk.append(lg.topk(5, dim=-1).indices)
            lp.append(lg.log_softmax(-1)[:, tok_t])
        tk, lp = torch.cat(tk), torch.cat(lp)
        tk[s] = -1
        lp[s] = float("-inf")
        top5[b - 1] = tk.cpu().numpy()
        sinks[b - 1] = s.cpu().numpy()
        best[b - 1] = lp.max(0).values.exp().cpu().numpy()
    return PatchReadout(top5, sinks, {t: best[:, j] for j, t in enumerate(toks)})


@contextmanager
def attention(model: VLM, implementation: str | None):
    """Run a block with ``implementation`` as the attention kernel (``None``: keep the current one)."""
    hf = model._vlm
    before = hf.config._attn_implementation
    if implementation is None or implementation == before:
        yield
        return
    hf.set_attn_implementation(implementation)
    try:
        yield
    finally:
        hf.set_attn_implementation(before)


class JamesPipeline:
    """A VLM with its J-List and JAMES.

    >>> pipe = JamesPipeline.from_pretrained("aimagelab/JAMES-Qwen3.5-4b")
    >>> out = pipe(Image.open("dog.jpg"))
    >>> out["caption"], out["mentions"]
    """

    def __init__(self, model: VLM, jlist: JList, james: James, chair: Chair | None = None, *,
                 paper_attention: bool = True) -> None:
        """``paper_attention``: run each forward pass with the attention kernel the paper used
        (:attr:`VLM.paper_attention`); ``False`` keeps the model's own (faster, same detector up to
        floating-point rounding)."""
        jlist.check_model(model)
        if james.n_layers != model.n_layers:
            raise ValueError(f"JAMES was fitted for {james.n_layers} layers, the model has {model.n_layers}")
        self.model, self.jlist, self.james = model, jlist.to(model.device), james
        self.chair = chair or Chair()
        self.prompt = model.describe_prompt()
        self._attn = dict(model.paper_attention) if paper_attention else {}

    @classmethod
    def from_pretrained(cls, weights: str | Path, model_name: str | None = None, *, device: str = "cuda",
                        **kw: Any) -> JamesPipeline:
        """``weights``: a released checkpoint (``aimagelab/JAMES-...``, or the id of its base model) or a local
        directory with ``jlist.safetensors`` and ``james.safetensors`` (+ configs). ``model_name`` defaults to
        the base model (and revision) the checkpoint was trained on."""
        from .hub import resolve

        paper_attention = kw.pop("paper_attention", True)
        d = resolve(weights)
        james = James.load(d)
        if model_name is None:
            model_name = james.meta["model"]
            kw.setdefault("revision", james.meta.get("model_revision"))
        model = load_vlm(model_name, device=device, **kw)
        return cls(model, JList.from_pretrained(d, device=device), james, paper_attention=paper_attention)

    # -- generation ---------------------------------------------------------- #
    @torch.no_grad()
    def describe(self, image: Any, *, seed: int | None = None, **generate_kw: Any) -> tuple[str, list[int]]:
        """Description of ``image`` with the training decoding: ``(answer, generated ids)``."""
        m = self.model
        inputs = m.processor(images=image, text=self.prompt, return_tensors="pt").to(m.device, m._vlm.dtype)
        if seed is not None:
            torch.manual_seed(seed)
        with attention(m, self._attn.get("describe")):
            out = m._vlm.generate(**inputs, **{**GENERATION, **generate_kw})
        gen = out[0][inputs["input_ids"].shape[1]:].tolist()
        if not isinstance(m, LlavaVLM):
            special = set(m.tokenizer.all_special_ids)
            while gen and gen[-1] in special:        # trailing end-of-turn / eos / pad
                gen = gen[:-1]
        return self.answer_text(gen), gen

    def answer_text(self, gen_ids: list[int]) -> str:
        return self.model.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    def mentions(self, gen_ids: list[int], image_id: int | None = None) -> list[Mention]:
        answer = self.answer_text(gen_ids)
        if isinstance(self.model, LlavaVLM):
            return find_mentions_by_token(self.chair, self.model.tokenizer, answer, gen_ids, image_id)
        answer, ends = char_ends(self.model.tokenizer, gen_ids)
        return find_mentions(self.chair, answer, gen_ids, ends, image_id)

    # -- features ------------------------------------------------------------ #
    @torch.no_grad()
    def features(self, image: Any, gen_ids: list[int], mentions: list[Mention], *,
                 all_layers: bool = False) -> tuple[np.ndarray, np.ndarray, PatchReadout]:
        """``(hidden, lens [n, 5 L + 2], readout)`` of ``mentions`` in the description ``gen_ids``;
        ``hidden`` is ``[n, d]`` at the detector's layer, or ``[n_hs, n, d]`` with ``all_layers``
        (for fitting)."""
        m = self.model
        ids, vis = m.processor_inputs(image, self.prompt)
        P0 = ids.shape[1]
        img_pos = (ids[0] == m.image_token_id).nonzero()[:, 0]
        with attention(m, self._attn.get("readout")):
            o = m._vlm(input_ids=ids, **vis, **m.token_inputs(ids), output_hidden_states=True)
        image_states = [h[0, img_pos] for h in o.hidden_states]
        readout = read_patches(m, self.jlist, image_states, [x.token_id for x in mentions])
        del o, image_states
        seq = torch.cat([ids, torch.tensor(gen_ids, device=ids.device, dtype=ids.dtype)[None]], 1)
        with attention(m, self._attn.get("hidden")):
            o = m._vlm(input_ids=seq, attention_mask=torch.ones_like(seq), **vis, **m.token_inputs(seq),
                       output_hidden_states=True)
        pos = torch.tensor([P0 + x.token_index for x in mentions], device=seq.device)
        if all_layers:
            hidden = np.stack([hidden_feature(h[0, pos].float().cpu().numpy()) for h in o.hidden_states])
        else:
            hidden = hidden_feature(o.hidden_states[self.james.hid_layer][0, pos].float().cpu().numpy())
        lens = np.stack([lens_features(readout.top5, readout.max_prob[x.token_id], x.singular, self.chair.object_class(x.word),
                                       x.token_id, self.james.maps) for x in mentions]) if mentions else \
            np.zeros((0, 5 * m.n_layers + 2))
        return hidden, lens, readout

    def score(self, image: Any, gen_ids: list[int], image_id: int | None = None) -> list[ScoredMention]:
        """Score the CHAIR object mentions of an existing description (its generated ids)."""
        ms = self.mentions(gen_ids, image_id)
        if not ms:
            return []
        hidden, lens, _ = self.features(image, gen_ids, ms)
        p = self.james.hallucination_score(hidden, lens)
        tok = self.model.tokenizer
        return [ScoredMention(word=x.word, object_class=self.chair.object_class(x.word), token_index=x.token_index,
                              token=tok.convert_ids_to_tokens(x.token_id), p_hallucination=float(pi), label=x.label)
                for x, pi in zip(ms, p)]

    def __call__(self, image: Any, *, seed: int | None = None) -> dict[str, Any]:
        answer, gen = self.describe(image, seed=seed)
        return {"caption": answer, "generated_ids": gen, "mentions": [asdict(s) for s in self.score(image, gen)]}
