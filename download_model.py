"""Download the corrected Community Forensics ONNX weights (MIT).

Source: buildborderless/CommunityForensics-DeepfakeDet-ViT, onnx/ folder
(corrected July 2026 weights - do NOT use the deprecated separate ONNX repo,
which was exported from the incorrect checkpoint).
SHA-256 pins below are from the copies verified working 2026-12-19.
"""
import hashlib
import os
import urllib.request

BASE = ("https://huggingface.co/buildborderless/"
        "CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/")
PINS = {
    "model.onnx": "a42c7d740fbb345ba9a26d469b22f301d73089ce3c6da993877ed2b6965a8ba1",
    "model_int8.onnx": "968f113f1107d58bfc73444b6e87020e2d541780ad43b7a1ac3e3b18b86c2bbd",
}
SECOND = {
    "pixel-detector-5-f1.onnx": (
        "https://huggingface.co/GPTchatly/slope-scope/resolve/main/"
        "pixel-detector-5-f1.onnx",
        "a3d4b9aaf1b9096116465cad4808b0b4497a16eb16ef0fdb71023751327d27d8"),
}
AUDIO = {
    "voice_auth_classifier.int8.onnx": (
        "https://huggingface.co/shravan37/vaanishield-wav2vec2-asvspoof/"
        "resolve/main/voice_auth_classifier.int8.onnx",
        "f42e065506b9c8d37ba60ee241c6d96ad5f40649a465bc04f4efe64227b0b33c"),
}

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    for name, pin in PINS.items():
        dst = os.path.join("models", name)
        if not os.path.exists(dst):
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, dst)
        digest = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        status = "OK" if digest == pin else f"MISMATCH (got {digest})"
        print(name, os.path.getsize(dst), status)
    for name, (url, pin) in {**AUDIO, **SECOND}.items():
        dst = os.path.join("models", name)
        if not os.path.exists(dst):
            print("downloading", name)
            urllib.request.urlretrieve(url, dst)
        digest = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        status = "OK" if digest == pin else f"MISMATCH (got {digest})"
        print(name, os.path.getsize(dst), status)
