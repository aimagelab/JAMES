from __future__ import annotations

import argparse
import gzip
import json
import time
from importlib import resources
from pathlib import Path

import numpy as np


def protocol() -> dict:
    return json.loads(resources.files("james.data").joinpath("coco_protocol.json").read_text())


def run_shard(a: argparse.Namespace) -> None:
    import torch

    from james.chair import Chair
    from james.detector import James
    from james.pipeline import JamesPipeline
    from james.jlist import JList
    from james.vlm import load_vlm

    from james.hub import resolve

    a.weights = resolve(a.weights)
    proto = protocol()
    cfg = json.loads((a.weights / "james_config.json").read_text())["meta"]
    model_name = a.model or cfg["model"]
    split = {"test": "test", "calib": "calibration"}[a.split]
    entries = proto[split]
    idx = list(range(len(entries)))[a.shard::a.n_shards]
    if a.limit:
        idx = idx[:a.limit]
    desc = {}
    with gzip.open(a.weights / "descriptions" / f"coco_{split}.jsonl.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            desc[d["image_id"]] = d

    torch.set_grad_enabled(False)
    model = load_vlm(model_name, device=a.device, revision=a.revision or cfg.get("model_revision"))
    chair = Chair(a.coco_annotations)
    pipe = JamesPipeline(model, JList.from_pretrained(a.weights, device=a.device), James.load(a.weights), chair,
                         paper_attention=not a.model_attention)
    print(json.dumps({"model": model_name, "attention": pipe._attn, "default_attention": model._vlm.config._attn_implementation,
                      "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                      "torch": torch.__version__, "transformers": __import__("transformers").__version__}), flush=True)

    out = {k: [] for k in ("image_id", "word", "cls", "token_index", "label", "p_grounded")}
    chk = {"images": 0, "mentions": 0, "regenerated": 0, "regenerated_equal": 0, "regen_first_diff": []}
    t0 = time.time()
    for j, i in enumerate(idx):
        e = entries[i]
        iid = e["image_id"]
        gen = desc[iid]["output_ids"]
        image = None
        if j < a.regenerate:
            from PIL import Image

            image = Image.open(a.image_dir / e["image"]).convert("RGB")
            _, g2 = pipe.describe(image, seed=desc[iid]["seed"])
            chk["regenerated"] += 1
            if g2 == gen:
                chk["regenerated_equal"] += 1
            else:
                k = next((t for t, (x, y) in enumerate(zip(g2, gen)) if x != y), min(len(g2), len(gen)))
                chk["regen_first_diff"].append([iid, k, len(gen)])
        ms = pipe.mentions(gen, iid)
        if not ms:
            continue
        if image is None:
            from PIL import Image

            image = Image.open(a.image_dir / e["image"]).convert("RGB")
        hidden, lens, _ = pipe.features(image, gen, ms)
        p = pipe.james.p_grounded(hidden, lens)
        chk["images"] += 1
        chk["mentions"] += len(ms)
        out["image_id"] += [iid] * len(ms)
        out["word"] += [m.word for m in ms]
        out["cls"] += [chair.object_class(m.word) for m in ms]
        out["token_index"] += [m.token_index for m in ms]
        out["label"] += [m.label for m in ms]
        out["p_grounded"] += p.tolist()
        if j < 3 or (j + 1) % 50 == 0:
            print(f"[{j + 1}/{len(idx)}] {chk['mentions']} mentions [{time.time() - t0:.0f}s] "
                  + json.dumps({k: v for k, v in chk.items() if k != "regen_first_diff"}), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.split}_shard{a.shard:02d}of{a.n_shards:02d}"
    np.savez(a.out / f"{name}.npz", **{k: np.array(v, dtype=object if k in ("word", "cls") else None) for k, v in out.items()})
    (a.out / f"{name}.json").write_text(json.dumps({"n_images": len(idx), "seconds": time.time() - t0, **chk}, indent=1))
    print(json.dumps(chk), flush=True)


def merge(a: argparse.Namespace) -> None:
    from james.hub import resolve
    from james.metrics import detection_metrics

    a.weights = resolve(a.weights)
    cfg = json.loads((a.weights / "james_config.json").read_text())["meta"]
    parts = sorted(a.out.glob(f"{a.split}_shard*of*.npz"))
    n_shards = {p.stem.split("of")[-1] for p in parts}
    assert len(n_shards) == 1 and len(parts) == int(n_shards.pop()), f"incomplete shards: {[p.name for p in parts]}"
    d = {k: np.concatenate([np.load(p, allow_pickle=True)[k] for p in parts]) for k in ("label", "p_grounded", "cls", "image_id")}
    chks = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
    mine = detection_metrics(d["label"].astype(int), d["p_grounded"].astype(float))
    paper = cfg["coco5000_test_metrics"]
    rep = {"model": cfg["model"], "mentions": int(len(d["label"])), "images_with_mentions": int(len(np.unique(d["image_id"]))),
           "hallucination_rate": float(1 - d["label"].astype(int).mean()), "metrics": mine, "paper": paper,
           "diff": {k: mine[k] - paper[k] for k in paper}}
    agg = {}
    for c in chks:
        for k, v in c.items():
            if k == "regen_first_diff":
                agg.setdefault(k, []).extend(v)
            elif isinstance(v, (int, float)):
                agg[k] = agg.get(k, 0) + v
    rep["checks"] = agg
    (a.out / f"{a.split}_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(f"{cfg['model']}: AUROC {100 * mine['auroc']:.2f} (paper {100 * paper['auroc']:.2f}), "
          f"AUPR {100 * mine['aupr_hall']:.2f} ({100 * paper['aupr_hall']:.2f})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, required=True, help="checkpoint: Hub repo id (e.g. aimagelab/JAMES-Qwen3.5-4b) or local directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default=None, help="HF id (default: the one in james_config.json)")
    p.add_argument("--revision", default=None, help="HF revision (default: the one in james_config.json)")
    p.add_argument("--image_dir", type=Path, help="COCO val2014 images")
    p.add_argument("--coco_annotations", default=None, help="dir with instances/captions_{train,val}2014.json (CHAIR labels)")
    p.add_argument("--split", choices=("test", "calib"), default="test")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--model_attention", action="store_true", help="keep the model's attention kernel (not the paper's)")
    p.add_argument("--regenerate", type=int, default=0)
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()
    merge(a) if a.merge else run_shard(a)


if __name__ == "__main__":
    main()
