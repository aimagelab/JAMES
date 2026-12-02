from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ._vendor.jlens.fitting import CHECKPOINT_EVERY, _check_layer_indices, _fit_loop, _jacobian_from_graph
from ._vendor.jlens.hf import HFLensModel
from ._vendor.jlens.hooks import ActivationRecorder
from ._vendor.jlens.lens import JacobianLens

logger = logging.getLogger(__name__)

#: Prompt of the J-List fitting corpus.
LIST_QUESTION = "List all the objects in this image, separated by commas."
#: Prompt of the descriptions JAMES was trained and evaluated on.
DESCRIBE_QUESTION = "Describe the given image in detail."
#: A visual position is a sink when its residual norm exceeds this multiple of
#: the median norm of the image block at that layer.
SINK_NORM_MULTIPLE = 10.0


# --------------------------------------------------------------------------- #
# Fitting corpus
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Example:
    """One image + self-generated response, stored as token ids and spans.

    Spans are half-open ``[start, end)`` intervals into :attr:`input_ids`; the
    image placeholder is already expanded to one token per visual position.
    """

    image_id: int | str
    file_name: str
    input_ids: list[int]
    image_span: tuple[int, int]
    prompt_span: tuple[int, int]
    response_span: tuple[int, int]
    caption: str = ""

    @property
    def seq_len(self) -> int:
        return len(self.input_ids)

    def to_json(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "file_name": self.file_name,
            "input_ids": list(self.input_ids),
            "image_span": list(self.image_span),
            "prompt_span": list(self.prompt_span),
            "response_span": list(self.response_span),
            "caption": self.caption,
        }

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> Example:
        return cls(
            image_id=record["image_id"],
            file_name=record["file_name"],
            input_ids=record["input_ids"],
            image_span=tuple(record["image_span"]),
            prompt_span=tuple(record["prompt_span"]),
            response_span=tuple(record["response_span"]),
            caption=record.get("caption", ""),
        )


def save_examples(examples: Sequence[Example], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_json()) + "\n")


def load_examples(path: str | Path) -> list[Example]:
    with Path(path).open(encoding="utf-8") as handle:
        return [Example.from_json(json.loads(line)) for line in handle if line.strip()]


# --------------------------------------------------------------------------- #
# Model wrappers
# --------------------------------------------------------------------------- #


class _StopForward(Exception):
    """Raised in a pre-hook to abort a forward pass once the inputs are captured."""


_NOT_REPLAYED = frozenset({"input_ids", "inputs_embeds", "past_key_values", "use_cache", "return_dict"})


def _expand_batch(lm_kwargs: dict[str, Any], batch: int) -> dict[str, Any]:
    """Broadcast captured batch-1 language-model kwargs to ``batch`` rows (views)."""

    def mask(value: Any) -> Any:
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[0] == 1:
            return value.expand(batch, *value.shape[1:])
        return value

    out: dict[str, Any] = {}
    for key, value in lm_kwargs.items():
        if key == "position_ids" and isinstance(value, torch.Tensor):
            if value.dim() == 3:
                value = value.expand(value.shape[0], batch, value.shape[2])
            elif value.dim() == 2:
                value = value.expand(batch, value.shape[1])
        elif key == "attention_mask":
            value = {k: mask(v) for k, v in value.items()} if isinstance(value, dict) else mask(value)
        out[key] = value
    return out


@dataclass
class FusedInputs:
    """Decoder inputs for one image + token sequence: the fused embeddings and every
    other kwarg the VLM hands its language model (Gemma 3's bidirectional image
    masks, Qwen3.5's M-RoPE positions)."""

    inputs_embeds: torch.Tensor
    lm_kwargs: dict[str, Any]

    def expand(self, batch: int) -> FusedInputs:
        return FusedInputs(self.inputs_embeds.expand(batch, -1, -1), _expand_batch(self.lm_kwargs, batch))


class VLM(HFLensModel):
    """A vision-language checkpoint seen as a lens model (base class = LLaVA-1.5).

    :meth:`fuse` runs the real ``*Model.forward`` and captures what it passes to
    the language model, aborting before the language model runs, so the image
    splicing cannot drift from the installed ``transformers``."""

    #: The JAMES description prompt puts the question before the image on LLaVA
    #: (the GLSim protocol) and after it on the other families.
    question_first = False

    #: Attention kernel of each forward pass in the paper's runs (``describe`` = generation,
    #: ``readout`` = prompt pass read through J-List, ``hidden`` = teacher-forced pass giving
    #: the decoding state).
    paper_attention = {"describe": "sdpa", "readout": "sdpa", "hidden": "eager"}

    def __init__(self, hf_model: Any, processor: Any, **kwargs: Any) -> None:
        kwargs.setdefault("force_bos", False)
        super().__init__(hf_model, processor.tokenizer, **kwargs)
        self.processor = processor
        self._vlm = hf_model

    @property
    def image_token_id(self) -> int:
        return int(self._vlm.config.image_token_id)

    @property
    def device(self) -> torch.device:
        return self.input_device

    def chat_prompt(self, question: str, *, question_first: bool = False) -> str:
        content = [{"type": "image"}, {"type": "text", "text": question}]
        if question_first:
            content = content[::-1]
        return self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)

    def describe_prompt(self, question: str = DESCRIBE_QUESTION) -> str:
        """The prompt of the descriptions JAMES is trained on."""
        return self.chat_prompt(question, question_first=self.question_first)

    def _to_device(self, inputs: dict[str, Any]) -> dict[str, Any]:
        dtype = self._embed_tokens.weight.dtype
        return {k: v.to(self.input_device, dtype) if v.is_floating_point() else v.to(self.input_device) for k, v in inputs.items()}

    def processor_inputs(self, image: Any, text: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``(input_ids [1, seq], vision_inputs)``; the processor expands the image
        placeholder to the number of visual tokens of this image."""
        inputs = dict(self.processor(images=image, text=text, return_tensors="pt"))
        input_ids = inputs.pop("input_ids").to(self.input_device)
        for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
            inputs.pop(key, None)
        return input_ids, self._to_device(inputs)

    def vision_inputs(self, image: Any) -> dict[str, torch.Tensor]:
        return self._to_device(dict(self.processor.image_processor(images=image, return_tensors="pt")))

    def token_inputs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-token kwargs the model's forward needs beside ``input_ids``."""
        return {}

    def _fused_forward_kwargs(self) -> dict[str, Any]:
        return {"use_cache": False}

    @torch.no_grad()
    def fuse(self, input_ids: torch.Tensor, vision_inputs: dict[str, torch.Tensor]) -> FusedInputs:
        captured: dict[str, Any] = {}

        def pre_hook(module: Any, args: tuple, kwargs: dict) -> None:
            captured.update(kwargs)
            if captured.get("inputs_embeds") is None and args:
                captured["inputs_embeds"] = args[0]
            raise _StopForward

        handle = self._text_module.register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            self._vlm.model(input_ids=input_ids, **vision_inputs, **self.token_inputs(input_ids), **self._fused_forward_kwargs())
        except _StopForward:
            pass
        finally:
            handle.remove()
        embeds = captured.get("inputs_embeds")
        if embeds is None:
            raise RuntimeError("could not capture the fused inputs_embeds (transformers version?)")

        def detach(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.detach()
            if isinstance(value, dict):
                return {k: detach(v) for k, v in value.items()}
            return value

        return FusedInputs(embeds.detach(), {k: detach(v) for k, v in captured.items() if k not in _NOT_REPLAYED})

    def forward_embeds(self, inputs: FusedInputs) -> Any:
        batch = inputs.inputs_embeds.shape[0]
        return self._text_module(inputs_embeds=inputs.inputs_embeds, use_cache=False, **_expand_batch(inputs.lm_kwargs, batch))

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """``lm_head`` (+ logit soft-capping) without the final norm: the readout of
        the last hidden state, which HuggingFace already returns normed."""
        logits = self._lm_head(h).float()
        cap = self._logit_softcap
        return cap * torch.tanh(logits / cap) if cap else logits


class LlavaVLM(VLM):
    """LLaVA-1.5: 576 visual tokens (24x24), causal attention. No visual sinks are
    removed when reading the patches (the protocol JAMES was trained with)."""

    question_first = True
    remove_sinks = False
    paper_attention = {"describe": "eager", "readout": "sdpa", "hidden": "sdpa"}


class Gemma3VLM(VLM):
    """Gemma 3: 256 visual tokens (16x16), bidirectional attention inside the image
    block, built by the forward from ``token_type_ids``."""

    remove_sinks = True

    def token_inputs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"token_type_ids": (input_ids == self.image_token_id).long()}


class Qwen35VLM(VLM):
    """Qwen3.5: dynamic resolution (2x2-merged 16 px patches), M-RoPE positions
    built from ``mm_token_type_ids`` + ``image_grid_thw``. Thinking is off: the chat
    template pre-fills an empty ``<think></think>`` block."""

    remove_sinks = True

    def chat_prompt(self, question: str, *, question_first: bool = False) -> str:
        content = [{"type": "image"}, {"type": "text", "text": question}]
        if question_first:
            content = content[::-1]
        return self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, enable_thinking=False
        )

    def token_inputs(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"mm_token_type_ids": (input_ids == self.image_token_id).long()}

    def _fused_forward_kwargs(self) -> dict[str, Any]:
        return {}


VLM.remove_sinks = True

#: ``config.model_type`` -> (wrapper, dtype). Gemma 3 overflows fp16.
FAMILIES: dict[str, tuple[type[VLM], torch.dtype]] = {
    "llava": (LlavaVLM, torch.float16),
    "gemma3": (Gemma3VLM, torch.bfloat16),
    "qwen3_5": (Qwen35VLM, torch.bfloat16),
}


def load_vlm(model_name: str, *, dtype: torch.dtype | None = None, device: str = "cuda",
             max_pixels: int | None = None, revision: str | None = None) -> VLM:
    """Load a supported checkpoint and wrap it.

    ``max_pixels`` caps the image area of dynamic-resolution processors (Qwen);
    ``None`` keeps the checkpoint's own setting."""
    import transformers

    config = transformers.AutoConfig.from_pretrained(model_name, revision=revision)
    if config.model_type not in FAMILIES:
        raise ValueError(f"{model_name}: model_type {config.model_type!r} not in {sorted(FAMILIES)}")
    wrapper, default_dtype = FAMILIES[config.model_type]
    processor = transformers.AutoProcessor.from_pretrained(model_name, revision=revision)
    if max_pixels is not None:
        size = dict(processor.image_processor.size)
        if "longest_edge" not in size:
            raise ValueError(f"{model_name}: max_pixels needs a dynamic-resolution processor, size={size}")
        size["longest_edge"] = int(max_pixels)
        processor.image_processor.size = size
    hf_model = transformers.AutoModelForImageTextToText.from_pretrained(
        model_name, dtype=dtype or default_dtype, revision=revision
    ).to(device)
    return wrapper(hf_model, processor)


def word_start_marker(tokenizer: Any) -> str:
    """Word-initial prefix of the vocabulary: ``"▁"`` (SentencePiece) or ``"Ġ"`` (byte-level BPE)."""
    pieces = tokenizer.convert_ids_to_tokens(tokenizer.encode("a dog", add_special_tokens=False))
    last = pieces[-1] if pieces else ""
    if len(last) != 4 or not last.endswith("dog"):
        raise ValueError(f"cannot infer the word-start marker from 'a dog' -> {pieces}")
    return last[0]


def normalized_vocab(model: VLM) -> list[str]:
    """Vocabulary over the ``lm_head`` rows, word starts written as ``"▁"``."""
    marker = word_start_marker(model.tokenizer)
    n = model._lm_head.weight.shape[0]
    return [(t or "").replace(marker, "▁") for t in model.tokenizer.convert_ids_to_tokens(list(range(n)))]


# --------------------------------------------------------------------------- #
# J-List estimator
# --------------------------------------------------------------------------- #


@torch.no_grad()
def list_example(model: VLM, image: Any, image_id: int | str, file_name: str, *,
                 question: str = LIST_QUESTION, max_new_tokens: int = 96) -> Example:
    """The model's greedy answer to the listing prompt, as an :class:`Example`."""
    prompt = model.chat_prompt(question)
    inputs = model.processor(images=image, text=prompt, return_tensors="pt").to(model.device, model._vlm.dtype)
    prompt_ids = inputs.input_ids[0]
    generated = model._vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                    pad_token_id=model.tokenizer.eos_token_id)
    response_ids = generated[0][len(prompt_ids):]
    full_ids = torch.cat([prompt_ids, response_ids])
    pos = (prompt_ids == model.image_token_id).nonzero(as_tuple=True)[0]
    if not len(pos):
        raise RuntimeError(f"no image tokens for image {image_id}")
    start, end = int(pos[0]), int(pos[-1]) + 1
    if end - start != len(pos):
        raise RuntimeError(f"image block of image {image_id} is not contiguous")
    return Example(image_id=image_id, file_name=file_name, input_ids=full_ids.tolist(), image_span=(start, end),
                   prompt_span=(end, len(prompt_ids)), response_span=(len(prompt_ids), len(full_ids)),
                   caption=model.tokenizer.decode(response_ids, skip_special_tokens=True).strip())


def build_masks(example: Example) -> tuple[torch.Tensor, torch.Tensor]:
    """``(source_mask, target_mask)`` over the sequence: sources = the image block,
    targets = the trained response positions ``[response_start - 1, response_end - 1)``
    (the position predicting the first response token up to the one predicting the last)."""
    source = torch.zeros(example.seq_len, dtype=torch.bool)
    target = torch.zeros(example.seq_len, dtype=torch.bool)
    r0, r1 = example.response_span
    i0, i1 = example.image_span
    target[max(0, r0 - 1):r1 - 1] = True
    source[i0:i1] = True
    if not target.any():
        raise ValueError(f"empty target mask (response_span={example.response_span})")
    return source, target


def detect_sinks(residuals: Sequence[torch.Tensor], candidate_positions: torch.Tensor, *,
                 norm_multiple: float = SINK_NORM_MULTIPLE) -> torch.Tensor:
    """Boolean mask over ``candidate_positions``: residual norm above ``norm_multiple``
    times their median at any of ``residuals`` (``[1, seq, d]`` or ``[seq, d]``)."""
    is_sink = torch.zeros(len(candidate_positions), dtype=torch.bool)
    for residual in residuals:
        flat = residual[0] if residual.dim() == 3 else residual
        norms = flat[candidate_positions.to(flat.device)].float().norm(dim=-1).cpu()
        median = norms.median()
        if median > 0:
            is_sink |= norms > norm_multiple * median
    return is_sink


def jacobian_for_example(model: VLM, example: Example, vision_inputs: dict[str, torch.Tensor],
                         source_layers: Sequence[int], *, dim_batch: int = 8, max_seq_len: int = 1024,
                         sink_norm_multiple: float = SINK_NORM_MULTIPLE) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Per-example ``J_l`` (summed over targets, averaged over non-sink visual sources)."""
    source_layers, target_layer = _check_layer_indices(source_layers, None, model.n_layers)
    if example.seq_len > max_seq_len:
        raise ValueError(f"example {example.image_id}: seq_len={example.seq_len} > max_seq_len={max_seq_len}")
    source_mask, target_mask = build_masks(example)
    ids = torch.tensor(example.input_ids, dtype=torch.long, device=model.device)[None]
    fused = model.fuse(ids, vision_inputs)
    with ActivationRecorder(model.layers, at=[*source_layers, target_layer], start_graph_at=min(source_layers)) as rec, \
            torch.enable_grad():
        model.forward_embeds(fused.expand(dim_batch))
        target_act = rec.activations[target_layer]
        source_acts = [rec.activations[layer] for layer in source_layers]
        candidates = source_mask.nonzero(as_tuple=True)[0]
        positions, sinks = {}, {}
        for layer, act in zip(source_layers, source_acts, strict=True):
            s = detect_sinks([act.detach()], candidates, norm_multiple=sink_norm_multiple)
            positions[layer], sinks[layer] = candidates[~s], int(s.sum())
            if not len(positions[layer]):
                raise ValueError(f"every visual position of {example.image_id} is a sink at layer {layer}")
        targets = target_mask.nonzero(as_tuple=True)[0]
        device = target_act.device
        J = _jacobian_from_graph(source_activations=source_acts, target_activation=target_act, source_layers=source_layers,
                                 source_positions={l: positions[l].to(device) for l in source_layers},
                                 target_positions=targets.to(device), d_model=model.d_model, dim_batch=dim_batch)
    return J, {"seq_len": example.seq_len, "n_targets": len(targets), "n_sinks": max(sinks.values())}


def fit_jlist(model: VLM, examples: Sequence[Example], load_image: Any, *, source_layers: Sequence[int] | None = None,
              dim_batch: int = 8, max_seq_len: int = 1024, checkpoint_path: str | None = None,
              resume: bool = True) -> JacobianLens:
    """Fit J-List on ``examples`` (see :func:`list_example`); ``load_image(file_name)``
    returns the PIL image of an example. Default ``source_layers``: every decoder
    layer but the last (the last hidden state is read with ``lm_head`` directly)."""
    if source_layers is None:
        source_layers = list(range(model.n_layers - 1))
    source_layers, target_layer = _check_layer_indices(source_layers, None, model.n_layers)

    def compute(example: Example) -> tuple[dict[int, torch.Tensor], str]:
        J, st = jacobian_for_example(model, example, model.vision_inputs(load_image(example.file_name)), source_layers,
                                     dim_batch=dim_batch, max_seq_len=max_seq_len)
        return J, f"img={example.image_id} seq_len={st['seq_len']} n_tgt={st['n_targets']} n_sink={st['n_sinks']}"

    return _fit_loop(items=examples, compute=compute, source_layers=source_layers, d_model=model.d_model,
                     checkpoint_state={"source_layers": source_layers, "target_layer": target_layer, "source_mode": "image",
                                       "exclude_sinks": True},
                     checkpoint_path=checkpoint_path, checkpoint_every=CHECKPOINT_EVERY, resume=resume,
                     snapshot_at=None, snapshot_dir=None, snapshot_prefix="jlist")
