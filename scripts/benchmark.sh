#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> 1. Running DSP + Neural ONNX Micro-Benchmark..."
cargo run --release --example bench

if command -v voicecover >/dev/null 2>&1; then
    echo ""
    echo "==> 2. Measuring Live Background Tray Footprint (RSS & CPU)..."
    voicecover ctl quit >/dev/null 2>&1 || true
    sleep 0.5
    voicecover --minimized >/dev/null 2>&1 &
    VPID=$!
    sleep 2.5
    voicecover ctl preset lobby-2014 >/dev/null 2>&1 || true
    sleep 3.0
    ps -p "$VPID" -o pid,rss,%cpu,comm --no-headers | awk '{printf "VoiceCover (Active DSP, Tray): RSS = %.1f MB | Total CPU = %s%%\n", $2/1024, $3}'
    voicecover ctl quit >/dev/null 2>&1 || true
    wait "$VPID" 2>/dev/null || true
fi
