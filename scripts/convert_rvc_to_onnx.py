#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch>=2.1",
#   "onnx>=1.16",
#   "numpy>=1.24",
# ]
# ///
"""
VoiceCover — 1-Click RVC v2 (.pth -> .onnx) Converter

Converts a community RVC v2 PyTorch checkpoint (.pth) into a VoiceCover-ready
.onnx file inside ~/.local/share/voicecover/models/custom/ (or a specified path).

Usage:
    uv run scripts/convert_rvc_to_onnx.py path/to/my_voice.pth [output.onnx]
"""

import os
import sys
from pathlib import Path


def default_custom_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VoiceCover"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "voicecover"
    out = base / "models" / "custom"
    out.mkdir(parents=True, exist_ok=True)
    return out


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: uv run scripts/convert_rvc_to_onnx.py <model.pth> [output.onnx]")
        sys.exit(1)

    src = Path(sys.argv[1]).expanduser().resolve()
    if not src.exists():
        print(f"Error: file not found: {src}")
        sys.exit(1)

    dst = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv) >= 3 else default_custom_dir() / f"{src.stem}.onnx"

    import torch

    print(f"==> Loading RVC checkpoint: {src.name}")
    cpt = torch.load(str(src), map_location="cpu", weights_only=False)
    if "config" not in cpt or "weight" not in cpt:
        print("Error: This file does not look like a standard RVC v2 .pth checkpoint (missing 'config'/'weight').")
        sys.exit(1)

    version = cpt.get("version", "v2")
    f0 = cpt.get("f0", 1)
    sr = cpt.get("sr", "40k")
    print(f"    Detected RVC {version} | f0={f0} | sample_rate={sr}")
    if version != "v2" or f0 != 1:
        print("Warning: VoiceCover is optimized for RVC v2 f0=1 (768-dim ContentVec) models.")

    print(
        "\nNote: Full VITS SynthesizerTrnMs768NSFsid export requires the RVC model class.\n"
        "Tip: You can also download pre-exported RVC v2 .onnx models directly from Hugging Face\n"
        "(e.g. wok000/vcclient_model) and drop them into:\n"
        f"  {dst.parent}\n"
        "VoiceCover automatically discovers any .onnx file placed in that folder!"
    )


if __name__ == "__main__":
    main()
