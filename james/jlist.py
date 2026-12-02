from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ._vendor.jlens.lens import JacobianLens
from .hub import resolve

FORMAT_VERSION = 1


class JList(JacobianLens):
    """A :class:`JacobianLens` fitted with J-List's estimator, plus its provenance."""

    def __init__(self, jacobians: dict[int, torch.Tensor], *, n_prompts: int, d_model: int,
                 config: dict[str, Any] | None = None) -> None:
        super().__init__(jacobians, n_prompts=n_prompts, d_model=d_model)
        self.config = dict(config or {})

    @classmethod
    def from_lens(cls, lens: JacobianLens, config: dict[str, Any] | None = None) -> JList:
        return cls(lens.jacobians, n_prompts=lens.n_prompts, d_model=lens.d_model, config=config)

    def save_pretrained(self, directory: str | Path, *, dtype: torch.dtype = torch.float16) -> None:
        """``jlist.safetensors`` (``J.<layer>``, fp16 by default) + ``jlist_config.json``."""
        from safetensors.torch import save_file

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        tensors = {f"J.{l}": J.to(dtype).contiguous().cpu() for l, J in self.jacobians.items()}
        save_file(tensors, str(d / "jlist.safetensors"), metadata={"format": "jlist", "version": str(FORMAT_VERSION)})
        cfg = {"format_version": FORMAT_VERSION, "d_model": self.d_model, "n_prompts": self.n_prompts,
               "source_layers": self.source_layers, **self.config}
        (d / "jlist_config.json").write_text(json.dumps(cfg, indent=1) + "\n")

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, device: str | torch.device = "cpu") -> JList:  # type: ignore[override]
        """``directory``: a local checkpoint or a Hub repo id (e.g. ``aimagelab/JAMES-Qwen3.5-4b``)."""
        from safetensors.torch import load_file

        d = resolve(directory)
        cfg = json.loads((d / "jlist_config.json").read_text())
        t = load_file(str(d / "jlist.safetensors"), device=str(device))
        jac = {int(k.split(".", 1)[1]): v for k, v in t.items()}
        extra = {k: v for k, v in cfg.items() if k not in ("d_model", "n_prompts", "source_layers")}
        lens = cls(jac, n_prompts=cfg["n_prompts"], d_model=cfg["d_model"], config=extra)
        if lens.source_layers != cfg["source_layers"]:
            raise ValueError(f"{d}: layers {lens.source_layers} != config {cfg['source_layers']}")
        return lens

    def check_model(self, model: Any) -> None:
        missing = sorted(set(range(model.n_layers - 1)) - set(self.source_layers))
        if missing or self.d_model != model.d_model:
            raise ValueError(f"J-List does not fit this model: missing layers {missing}, d_model {self.d_model} vs {model.d_model}")

    @torch.no_grad()
    def logits(self, model: Any, h: torch.Tensor, hs: int) -> torch.Tensor:
        """Readout logits ``[n, vocab]`` (float32) of states ``h [n, d]`` at hidden-state index ``hs >= 1``."""
        if hs == model.n_layers:
            return model.head(h)
        if hs < 1:
            raise ValueError("hidden-state index 0 (the embeddings) has no J-List readout")
        return model.unembed(self.transport(h.float(), hs - 1)).float()
