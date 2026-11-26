import sys
print("Python:", sys.version)

results = {}

try:
    import fitz
    results["PyMuPDF"] = fitz.__version__
except ImportError as e:
    results["PyMuPDF"] = f"MISSING: {e}"

try:
    import PIL
    results["Pillow"] = PIL.__version__
except ImportError as e:
    results["Pillow"] = f"MISSING: {e}"

try:
    import numpy
    results["numpy"] = numpy.__version__
except ImportError as e:
    results["numpy"] = f"MISSING: {e}"

try:
    import onnxruntime as ort
    providers = ort.get_available_providers()
    results["onnxruntime"] = ort.__version__
    results["ORT_providers"] = providers
    results["CPU_only"] = "CPUExecutionProvider" in providers and "CUDAExecutionProvider" not in providers
except ImportError as e:
    results["onnxruntime"] = f"MISSING: {e}"

try:
    import huggingface_hub
    results["huggingface_hub"] = huggingface_hub.__version__
except ImportError as e:
    results["huggingface_hub"] = f"MISSING: {e}"

print("\n=== Package Verification ===")
for k, v in results.items():
    status = "✅" if "MISSING" not in str(v) else "❌"
    print(f"  {status} {k}: {v}")

all_ok = all("MISSING" not in str(v) for v in results.values())
print(f"\nAll packages OK: {all_ok}")
