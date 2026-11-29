"""Single place to decide which device (cuda / cpu / mps) every model runs on."""


def _torch():
    import torch  # lazy so pure-numpy utilities don't require torch
    return torch


def resolve_device(preference: str = "auto") -> str:
    """Return 'cuda', 'cuda:N', 'mps' or 'cpu'.

    preference: 'auto' | 'cuda' | 'cuda:N' | 'cpu' | 'mps'
    Falls back to CPU (with a warning) if the requested accelerator is missing.
    """
    torch = _torch()
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    pref = preference.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if has_mps else "cpu"
    if pref.startswith("cuda") and not torch.cuda.is_available():
        print(f"[device] '{preference}' requested but CUDA unavailable -> using CPU")
        return "cpu"
    if pref == "mps" and not has_mps:
        print("[device] 'mps' requested but unavailable -> using CPU")
        return "cpu"
    return pref


def describe_device(device: str) -> str:
    torch = _torch()
    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else 0
        p = torch.cuda.get_device_properties(idx)
        return f"{p.name} ({p.total_memory / 1e9:.1f} GB VRAM)"
    return device.upper()
