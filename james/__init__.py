"""JAMES (JAcobian MEntion Scorer): object-hallucination detection in VLM descriptions
with J-List, a Jacobian lens fitted on visual tokens."""

from .chair import Chair, Mention
from .detector import James
from .features import VocabMaps, lens_features
from .jlist import JList

__version__ = "0.1.0"
__all__ = ["Chair", "James", "JList", "Mention", "VocabMaps", "lens_features", "JamesPipeline", "load_vlm"]


def __getattr__(name):   # torch / transformers imported lazily
    if name == "JamesPipeline":
        from .pipeline import JamesPipeline
        return JamesPipeline
    if name == "load_vlm":
        from .vlm import load_vlm
        return load_vlm
    raise AttributeError(name)
