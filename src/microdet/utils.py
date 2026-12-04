import torch

from .errors import ConfigError


def select_device(device="auto") -> torch.device:
    if device in (None, "", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    text = f"cuda:{device}" if str(device).isdigit() else str(device)
    try:
        dev = torch.device(text)
    except RuntimeError:
        raise ConfigError(f"Invalid device {device!r}; use auto, cpu, cuda, cuda:N or mps") from None
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("CUDA was requested but is not available; use device=cpu")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("MPS was requested but is not available; use device=cpu")
    return dev


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())
