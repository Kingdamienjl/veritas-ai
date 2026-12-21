"""C2PA manifest validation via the official c2pa-python SDK (MIT/Apache).

Phase 1 only scanned for C2PA markers and claim strings. This actually
validates: signature over the claim, assertion hashes, and the asset
data hash - so a tampered file with an intact manifest reads Invalid
(verified 2026-12-20: one flipped IDAT byte -> dataHash.mismatch).

Trust: no trust anchors are configured, so signer certificates report
signingCredential.untrusted even for genuine OpenAI manifests. That
means "signature and hashes check out, signer identity not chained to
a trust list we vouch for" - reported as such, never as fully trusted.
"""
from __future__ import annotations

import io
import json
import os

_FORMATS = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp",
            ".mp4": "video/mp4", ".mov": "video/quicktime",
            ".wav": "audio/wav", ".mp3": "audio/mpeg",
            ".flac": "audio/flac", ".m4a": "audio/mp4"}


def validate_c2pa(data: bytes, filename: str = "") -> dict:
    ext = os.path.splitext(filename.lower())[1]
    fmt = _FORMATS.get(ext)
    if fmt is None:
        if data[:3] == b"\xff\xd8\xff":
            fmt = "image/jpeg"
        elif data[:8] == b"\x89PNG\r\n\x1a\n":
            fmt = "image/png"
        else:
            return {"present": False, "checked": False,
                    "reason": "unsupported format for C2PA reader"}
    try:
        from c2pa import Reader
    except ImportError:
        return {"present": False, "checked": False,
                "reason": "c2pa-python not installed"}
    try:
        reader = Reader.try_create(fmt, io.BytesIO(data))
    except Exception as e:
        return {"present": False, "checked": True,
                "reason": f"reader error: {e}"}
    if reader is None:
        return {"present": False, "checked": True}
    try:
        store = json.loads(reader.json())
        state = reader.get_validation_state()
    except Exception as e:
        return {"present": True, "checked": True,
                "reason": f"manifest present but unreadable: {e}"}
    active = store.get("manifests", {}).get(store.get("active_manifest"),
                                            {})
    status = store.get("validation_status") or []
    codes = [s.get("code") for s in status]
    actions = []
    for a in active.get("assertions", []):
        if "actions" in str(a.get("label")):
            for act in (a.get("data") or {}).get("actions", []):
                agent = act.get("softwareAgent") or {}
                actions.append({
                    "action": act.get("action"),
                    "digital_source_type": act.get("digitalSourceType"),
                    "software_agent": (agent.get("name")
                                       if isinstance(agent, dict)
                                       else agent),
                    "when": act.get("when"),
                })
    sig = active.get("signature_info") or {}
    gen = active.get("claim_generator_info") or []
    return {
        "present": True,
        "checked": True,
        "validation_state": state,          # Valid / Invalid / Trusted
        "status_codes": codes,
        "signer_trusted": "signingCredential.untrusted" not in codes,
        "claim_generator": (gen[0].get("name") if gen
                            else active.get("claim_generator")),
        "signer": sig.get("common_name"),
        "issuer": sig.get("issuer"),
        "signed_at": sig.get("time"),
        "actions": actions,
        "declared_ai": any(
            "trainedAlgorithmicMedia" in (a["digital_source_type"] or "")
            for a in actions),
        "note": "Signature + asset hash validated by c2pa SDK. "
                "Signer cert is untrusted unless signer_trusted - no "
                "trust anchors configured.",
    }
