"""Can torch.compile actually accelerate this box? Evidence, not opinion."""
import platform
import torch

print("platform:", platform.system(), platform.release())
print("torch:", torch.__version__)
print("has torch.compile:", hasattr(torch, "compile"))

try:
    import triton  # inductor backend needs it
    print("triton:", triton.__version__)
except Exception as e:  # noqa: BLE001
    print("triton: MISSING —", type(e).__name__)

# tiny model to see whether inductor is even selectable here
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(64, 64)

    def forward(self, x):
        return self.l(x).relu()


try:
    m = torch.compile(M(), backend="inductor")
    y = m(torch.randn(4, 64))
    print("inductor compile: OK", tuple(y.shape))
except Exception as e:  # noqa: BLE001
    print("inductor compile: FAILED —", type(e).__name__, str(e)[:200])

try:
    m2 = torch.compile(M(), backend="aot_eager")
    y2 = m2(torch.randn(4, 64))
    print("aot_eager compile: OK (no speedup, graph-capture check)")
except Exception as e:  # noqa: BLE001
    print("aot_eager compile: FAILED —", type(e).__name__, str(e)[:120])
