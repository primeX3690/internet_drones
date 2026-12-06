"""Edge-AI hook for real-time maritime target classification: a Protocol the real model (ONNX/TensorRT/TFLite) implements, a deterministic stub, and a latency-budgeted wrapper."""
from dataclasses import dataclass
from typing import Protocol, List
import time
@dataclass
class Detection:
    cls: str; conf: float; bbox: tuple; size_m: float = 0.0; ais_match: bool = False
class TargetClassifier(Protocol):
    def classify(self, frame, meta: dict) -> List[Detection]: ...
class StubClassifier:
    """Size/heat heuristic standing in for a neural network: meta = dict(length_m, hot_spots, speed_kn)."""
    def classify(self, frame, meta):
        L = meta.get("length_m", 0.0); cls = "cargo" if L > 120 else "fishing" if L > 12 else "small_boat" if L > 3 else "debris"
        return [Detection(cls, 0.55 + min(0.4, L/400.0), (0, 0, 1, 1), L, meta.get("ais", False))] if L > 0 else []
class EdgeAIHook:
    """Runs a classifier with a time budget; on overrun or exception returns [] and counts a miss so the flight stack never blocks on the model."""
    def __init__(self, model: TargetClassifier, budget_s=0.15): self.m, self.budget, self.miss, self.n = model, budget_s, 0, 0
    def infer(self, frame, meta):
        t = time.time(); self.n += 1
        try: out = self.m.classify(frame, meta)
        except Exception: self.miss += 1; return []
        if time.time() - t > self.budget: self.miss += 1
        return out
