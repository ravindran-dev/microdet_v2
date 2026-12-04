"""MicroDet V2: a lightweight anchor-free object detection framework."""

__version__ = "2.0.0.dev0"
__all__ = ["MicroDet", "Results", "__version__"]


def __getattr__(name):
    # Lazy so that `microdet --help` and `microdet version` do not import torch.
    if name == "MicroDet":
        from .api import MicroDet

        return MicroDet
    if name == "Results":
        from .results import Results

        return Results
    raise AttributeError(f"module 'microdet' has no attribute {name!r}")
