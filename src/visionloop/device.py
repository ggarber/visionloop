def pick_device(torch, preferred=""):
    """`preferred` if set, else cuda, else mps (Apple GPU), else cpu."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
