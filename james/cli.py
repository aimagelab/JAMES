"""Command line: ``james fit-jlist | fit-james | detect``.

fit-jlist   Generate the model's object lists on the J-List pool and fit J-List.
fit-james   Generate descriptions of the calibration images, label their mentions with CHAIR,
            extract features and fit JAMES (needs a J-List).
detect      Describe images (or score given generated ids) and print per-mention scores.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from importlib import resources
from pathlib import Path

import numpy as np


def _protocol() -> dict:
    return json.loads(resources.files("james.data").joinpath("coco_protocol.json").read_text())


def _image(path: Path):
    from PIL import Image

    return Image.open(path).convert("RGB")


def cmd_fit_jlist(a: argparse.Namespace) -> None:
    from .jlist import JList
    from .vlm import fit_jlist, list_example, load_examples, load_vlm, save_examples

    model = load_vlm(a.model, device=a.device, max_pixels=a.max_pixels)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "list_examples.jsonl"
    if corpus.exists():
        examples = load_examples(corpus)
    else:
        pool = _protocol()["jlist_images"][: a.n_images]
        examples = []
        for k, e in enumerate(pool):
            examples.append(list_example(model, _image(Path(a.image_dir) / e["file_name"]), e["image_id"], e["file_name"],
                                         question=a.question))
            if k < 3 or (k + 1) % 25 == 0:
                print(f"[{k + 1}/{len(pool)}] {examples[-1].caption[:80]!r}", flush=True)
        save_examples(examples, corpus)
    lens = fit_jlist(model, examples, lambda f: _image(Path(a.image_dir) / f), dim_batch=a.dim_batch,
                     checkpoint_path=str(out / "jlist_checkpoint.pt"))
    jl = JList.from_lens(lens, config={"model": a.model, "n_layers": model.n_layers, "estimator": {
        "prompt": a.question, "images": [e.image_id for e in examples], "responses": "greedy, max 96 new tokens"}})
    jl.save_pretrained(out)
    print(f"J-List -> {out} ({len(jl.source_layers)} layers, n={jl.n_prompts})", flush=True)


def _collect(pipe, entries, image_dir: Path, image_key: str, labelled: bool, keep_all_layers: bool, seed: int):
    """Describe, find mentions (+ labels), extract features for a list of images."""
    rows = {"image_id": [], "word": [], "label": [], "hidden": [], "lens": []}
    for k, e in enumerate(entries):
        image = _image(image_dir / e[image_key])
        _, gen = pipe.describe(image, seed=seed + k)
        ms = pipe.mentions(gen, e["image_id"] if labelled else None)
        if not ms:
            continue
        hidden, lens, _ = pipe.features(image, gen, ms, all_layers=keep_all_layers)
        rows["image_id"] += [e["image_id"]] * len(ms)
        rows["word"] += [m.word for m in ms]
        rows["label"] += [m.label for m in ms]
        rows["hidden"].append(hidden)
        rows["lens"].append(lens)
        if k < 3 or (k + 1) % 50 == 0:
            print(f"[{k + 1}/{len(entries)}] {len(rows['word'])} mentions", flush=True)
    return rows


def cmd_fit_james(a: argparse.Namespace) -> None:
    from .chair import Chair
    from .detector import fit
    from .features import VocabMaps
    from .jlist import JList
    from .pipeline import JamesPipeline
    from .vlm import load_vlm, normalized_vocab

    proto = _protocol()
    model = load_vlm(a.model, device=a.device, max_pixels=a.max_pixels)
    chair = Chair(a.coco_annotations)
    maps = VocabMaps.build(normalized_vocab(model), chair)
    jlist = JList.from_pretrained(a.jlist, device=a.device)
    # a placeholder detector so the pipeline can extract features at every layer
    from .detector import James

    stub = James(hid_layer=0, pca_mean=np.zeros(1), pca_components=np.zeros((1, 1)), scaler_mean=np.zeros(1),
                 scaler_scale=np.ones(1), coef=np.zeros(1), intercept=0.0, n_layers=model.n_layers, maps=maps)
    pipe = JamesPipeline(model, jlist, stub, chair)
    calib = proto["calibration"][: a.n_images]
    t0 = time.time()
    rows = _collect(pipe, calib, Path(a.image_dir), "image", True, True, a.seed)
    H = np.concatenate(rows["hidden"], 1)          # [n_hs, n, d]
    lens = np.concatenate(rows["lens"])
    y, g = np.array(rows["label"]), np.array(rows["image_id"])
    print(f"{len(y)} calibration mentions ({(y == 0).mean():.3f} hallucinated) [{time.time() - t0:.0f}s]", flush=True)
    james = fit(H, lens, y, g, maps, model.n_layers, hid_layer=a.hid_layer, q=a.q,
                meta={"model": a.model, "n_calibration_images": len(calib), "n_mentions": int(len(y))})
    james.save(a.out)
    print(f"JAMES -> {a.out}", flush=True)


def cmd_detect(a: argparse.Namespace) -> None:
    from .pipeline import JamesPipeline

    pipe = JamesPipeline.from_pretrained(a.weights, a.model, device=a.device, max_pixels=a.max_pixels)
    for path in a.images:
        out = pipe(_image(Path(path)), seed=a.seed)
        out.pop("generated_ids")
        print(json.dumps({"image": str(path), **out}, indent=1), flush=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    p = argparse.ArgumentParser(prog="james", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s, model_required=True):
        s.add_argument("--model", required=model_required,
                       help="HF id, e.g. Qwen/Qwen3.5-4B" + ("" if model_required else " (default: the checkpoint's base model)"))
        s.add_argument("--device", default="cuda")
        s.add_argument("--max_pixels", type=int, default=None, help="image-area cap of dynamic-resolution processors (Qwen)")

    s = sub.add_parser("fit-jlist", help="fit J-List")
    common(s)
    s.add_argument("--image_dir", required=True, help="COCO val2017 images")
    s.add_argument("--out", required=True)
    s.add_argument("--n_images", type=int, default=100)
    s.add_argument("--question", default=None)
    s.add_argument("--dim_batch", type=int, default=8, help="output dimensions per backward pass (memory knob)")
    s.set_defaults(fn=cmd_fit_jlist)

    s = sub.add_parser("fit-james", help="fit JAMES on the COCO calibration images")
    common(s)
    s.add_argument("--jlist", required=True, help="J-List checkpoint: directory with jlist.safetensors or Hub repo id")
    s.add_argument("--image_dir", required=True, help="COCO val2014 images")
    s.add_argument("--coco_annotations", required=True, help="dir with instances/captions_{train,val}2014.json, or a cached pickle")
    s.add_argument("--out", required=True)
    s.add_argument("--n_images", type=int, default=500)
    s.add_argument("--hid_layer", type=int, default=None, help="skip the (layer, q) search")
    s.add_argument("--q", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_fit_james)

    s = sub.add_parser("detect", help="describe images and score their object mentions")
    common(s, model_required=False)
    s.add_argument("--weights", required=True,
                   help="checkpoint: Hub repo id (e.g. aimagelab/JAMES-Qwen3.5-4b) or directory with jlist + james")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("images", nargs="+")
    s.set_defaults(fn=cmd_detect)

    a = p.parse_args()
    if getattr(a, "question", "x") is None:
        from .vlm import LIST_QUESTION

        a.question = LIST_QUESTION
    a.fn(a)


if __name__ == "__main__":
    main()
