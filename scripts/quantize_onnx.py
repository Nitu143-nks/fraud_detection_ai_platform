# scripts/quantize_onnx.py
from pathlib import Path
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

MODELS_DIR = Path("models")
INP = MODELS_DIR / "model.onnx"
OUT = MODELS_DIR / "model.quant.onnx"

if not INP.exists():
    raise SystemExit("❌ models/model.onnx not found. Run convert_to_onnx.py first.")

print("🔍 Checking ONNX model...")
model = onnx.load(str(INP))

# Print opset info
domains = [(op.domain, op.version) for op in model.opset_import]
print("opset_import:", domains)

# Detect if it's an ai.onnx.ml (tree-based model)
is_ml_domain = any(op.domain == "ai.onnx.ml" for op in model.opset_import)

if is_ml_domain:
    print("⚠️ This is an ai.onnx.ml model (TreeEnsembleClassifier, CatBoost).")
    print("🚫 Quantization is not supported for ONNX-ML tree models.")
    print(f"ℹ️ Using the original model at {INP}")
else:
    print("⚡ Quantizing model...")
    quantize_dynamic(
        model_input=str(INP),
        model_output=str(OUT),
        weight_type=QuantType.QInt8,
    )
    print(f"✅ Quantized model saved to {OUT}")
