import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
from src.device import resolve_device, describe_device

print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
d = resolve_device("auto")
print("auto ->", d, "|", describe_device(d))
x = torch.randn(2048, 2048, device=d)
print("matmul ok on", (x @ x).device)
