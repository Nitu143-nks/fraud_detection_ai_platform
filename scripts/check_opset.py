# scripts/check_opset.py
import onnx
from pathlib import Path
import sys

p = Path("models") / "model.onnx"
if not p.exists():
    print("ERROR: models/model.onnx not found. Run convert_to_onnx.py first.")
    sys.exit(2)

model = onnx.load(str(p))
print("Loaded:", p)
# Show opset imports in readable form
ops = [(oi.domain if oi.domain is not None else "", oi.version) for oi in model.opset_import]
print("opset_import (domain, version):", ops)
print("ir_version:", getattr(model, "ir_version", None))
print("producer_name:", getattr(model, "producer_name", None))
# quick peek at first node (if any) to help diagnosis
nodes = model.graph.node
if len(nodes) > 0:
    print("First node op_type:", nodes[0].op_type)
else:
    print("No nodes found in graph (unexpected).")
