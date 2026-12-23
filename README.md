<p align="center">
  <img src="assets/banner.svg" alt="VoiceCover — Native Real-Time Voice Filter Studio" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/rafiathallah3/VoiceCover"><img src="https://img.shields.io/badge/Rust-1.85%2B-18181B?style=flat-square&logo=rust&logoColor=F7F7F5" alt="Rust" /></a>
  <a href="https://github.com/rafiathallah3/VoiceCover"><img src="https://img.shields.io/badge/UI-GPUI%200.3-FF4D2E?style=flat-square" alt="GPUI" /></a>
  <a href="https://github.com/rafiathallah3/VoiceCover"><img src="https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-10B981?style=flat-square" alt="Linux & Windows" /></a>
  <a href="https://github.com/rafiathallah3/VoiceCover/releases"><img src="https://img.shields.io/badge/Audio-48kHz%20DSP%20%2B%20ONNX%20RVC%20v2-18181B?style=flat-square" alt="Audio Engine" /></a>
  <a href="https://github.com/rafiathallah3/VoiceCover"><img src="https://img.shields.io/badge/License-MIT-52525B?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <strong>VoiceCover</strong> is a native, ultra-low-latency real-time voice filter studio for <strong>Linux</strong> (PipeWire / PulseAudio) and <strong>Windows</strong> (WASAPI / VB-Cable), built in <strong>Rust + GPUI</strong> for Discord, games, calls, and streaming.
</p>

---

## Screenshots

<p align="center">
  <img src="assets/screenshots/voicebox-retro.png" alt="VoiceCover Voicebox with 2014 Lobby Mic and Live FX Rack" width="100%" />
</p>
<p align="center">
  <em>Studio Hardware Light UI — Voicebox with live FX sliders, global RNNoise toggle, Hear Myself monitor, and real-time IN/OUT VU meters.</em>
</p>

<p align="center">
  <img src="assets/screenshots/audio-setup.png" alt="VoiceCover Audio Routing, PipeWire Virtual Mic, and CUDA 13 Setup" width="100%" />
</p>
<p align="center">
  <em>Audio &amp; Setup — Managed PipeWire Virtual Mic, hardware mic selector, Preamp &amp; Noise Gate, and 1-click NVIDIA CUDA 13 GPU acceleration.</em>
</p>

---

## Key Features

- **Zero-Allocation Pure-Rust Real-Time DSP (48 kHz)**: Lock-free SPSC ring buffers (`rtrb`), hardware FTZ/DAZ subnormal flushing, click-free 15 ms bypass crossfading, and a brickwall soft limiter — **0.05–0.12 ms** per 10 ms frame with zero audio-thread heap allocations or memory leaks.
- **Global RNNoise Neural Denoiser + Noise Gate**: Clean background fan noise, keyboard clicks, and room rumble underneath *Clean Studio* or before any voice effect.
- **Native Rust ONNX RVC v2 Neural Voice Engine (`ort` + CUDA 13 / DirectML)**: Bring your own custom RVC v2 `.onnx` or `.pth` voice models with GPU-accelerated FP16 ContentVec, pure-Rust MPM or neural **RMVPE** pitch tracking, SOLA overlap-add streaming, and **automatic VRAM unload** when switching back to any DSP preset.
- **"Hear Myself" Live Monitor**: One-click real-time monitoring with independent monitor volume and headphone/speaker device routing (starts OFF by default to prevent feedback).
- **Managed Virtual Microphone Routing**:
  - **Linux (PipeWire / PulseAudio)**: Automatically creates a **`VoiceCover Virtual Mic`** device on startup, pins streams against WirePlumber hijacking, and cleanly unloads its modules on exit.
  - **Windows (WASAPI)**: Auto-detects **VB-Cable** (`CABLE Input (VB-Audio Virtual Cable)`) and streams filtered audio directly to Discord, games, and calls.
- **Background System Tray & Hybrid Hotkeys**: Minimizes to tray at **~33 MB RAM** and **0 MiB GPU VRAM** (in DSP mode). Supports native OS global hotkeys on Windows/X11 and zero-latency **`voicecover ctl`** Unix-socket IPC for **Hyprland / Wayland**.

---

## Available Voice Filters

VoiceCover ships with pure-Rust DSP presets across four categories, plus unlimited **Custom Voice Racks** and a **Neural RVC v2** engine for custom `.onnx` models:

| Category | Preset | Description |
| :--- | :--- | :--- |
| **Studio** | **Clean Studio** | Pure studio mic + global RNNoise neural denoiser & noise gate |
| **Studio** | **Studio Radio** | Warm broadcast presence with subtle harmonic saturation |
| **Retro & Comms** | **2014 Lobby Mic** | Classic CS:GO / MW2 Xbox 360 headset bandpass, bitcrush, overdrive & VoIP packet grit |
| **Retro & Comms** | **Tactical Comms** | Field walkie-talkie bandpass radio with squelch static |
| **Retro & Comms** | **Classic Phone** | Narrowband 300–3400 Hz POTS telephone line |
| **Retro & Comms** | **Megaphone** | Bullhorn comb resonance, midrange bark & grit |
| **Character** | **Kid Voice** | Phase-locked STFT pitch lift & youthful vocal-tract formant shift |
| **Character** | **Deep Giant** | Heavy low pitch, chest bass formant shift & sub-octave layer |
| **Character** | **Helium** | High-pitch balloon voice with shifted vocal tract |
| **Sci-Fi & FX** | **Android / Robot** | Ring modulation & metallic comb resonator |
| **Sci-Fi & FX** | **Demon / Cave** | Sub-octave dark cavern pitch shift with room reverb |
| **Custom & Neural** | **Custom Voice Racks** | Save, favorite, and tweak any DSP slider combination in real time |
| **Custom & Neural** | **Neural RVC v2 (ONNX)** | Drop any RVC v2 `.onnx` model into `models/custom/` for GPU-accelerated neural conversion |

---

## Performance Benchmarks

<p align="center">
  <img src="assets/benchmark-chart.svg" alt="VoiceCover Performance Comparison Chart" width="100%" />
</p>

### VoiceCover vs. Other Desktop Voice Changers

> **Methodology**: VoiceCover metrics were measured directly on **Intel Core i5-12450H (12 threads) · NVIDIA GeForce RTX 4060 Laptop (8 GB) · 31 GB RAM · EndeavourOS Hyprland · PipeWire 1.6.12** using `cargo run --release --example bench` and `ps`/`nvidia-smi`. Competitor numbers reflect published/typical desktop footprints for reference.

| Metric | **VoiceCover** (Rust + GPUI) | **Voicemod** (Electron) | **W-Okada RVC** (Python / PyTorch) | **EasyEffects** (GTK4 / C++) | **Clownfish** (C++) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Platforms** | **Linux & Windows** | Windows & macOS | Linux, Windows, macOS | Linux only | Windows only |
| **Background RAM (Active)** | **32.9 MB** (Tray DSP) / 188 MB (UI open) | ~350–550 MB | ~1.5–2.5 GB | ~90–150 MB | ~35–55 MB |
| **Active DSP CPU (1 Core)** | **0.51% – 1.19%** | ~3% – 8% | N/A (AI-only) | ~1% – 4% | ~1% – 3% |
| **DSP Frame Compute** | **0.051 – 0.119 ms** / 10 ms frame | ~5 – 15 ms | N/A | ~0.5 – 2 ms | ~1 – 5 ms |
| **Neural RVC v2 GPU Hop** | **20.8 ms** (RTX 4060 · CUDA 13 · RMVPE) | Proprietary (cloud/local) | ~50 – 80 ms (PyTorch CUDA) | None | None |
| **DSP-Mode GPU VRAM** | **0 MiB** (auto-unloads AI VRAM) | ~100–300 MiB (Electron) | ~1.5–3.0 GiB (resident) | 0 MiB | 0 MiB |
| **Built-in Virtual Mic** | **Auto PipeWire** / VB-Cable | Proprietary driver | Requires VB-Cable / manual | Manual loopback | System APO |
| **Price & License** | **Free · MIT Open Source** | Freemium / Paid | Free · MIT | Free · GPLv3 | Freeware (Closed) |

### Reproducible VoiceCover Micro-Benchmark

Run the exact benchmark yourself with `./scripts/benchmark.sh` or `cargo run --release --example bench`:

```text
=== VoiceCover Pure-Rust DSP Frame Benchmark (48 kHz, 480 samples = 10.0 ms/frame) ===
Preset             |  Mean (ms) |   p99 (ms) | 1-Core CPU | Realtime x
----------------------------------------------------------------------
Clean Studio       |    0.051ms |    0.061ms |      0.51% |     196.2x
Studio Radio       |    0.055ms |    0.066ms |      0.55% |     183.3x
2014 Lobby Mic     |    0.055ms |    0.065ms |      0.55% |     181.5x
Tactical Comms     |    0.055ms |    0.061ms |      0.55% |     183.5x
Kid Voice          |    0.107ms |    0.121ms |      1.07% |      93.8x
Deep Giant         |    0.113ms |    0.130ms |      1.13% |      88.1x
Android / Robot    |    0.114ms |    0.131ms |      1.14% |      87.7x
Demon / Cave       |    0.119ms |    0.136ms |      1.19% |      83.8x

=== VoiceCover Neural RVC v2 ONNX Benchmark (540 ms window = 450 ms ctx + 90 ms hop) ===
Provider: NVIDIA CUDA | Fast Rust MPM  | Mean: 21.2 ms / 90 ms hop (4.3x realtime)
Provider: NVIDIA CUDA | Neural RMVPE   | Mean: 20.8 ms / 90 ms hop (4.3x realtime)
```

---

## Architecture & Audio Signal Flow

```mermaid
flowchart LR
    MIC["Hardware Mic<br/>(48 kHz Mono)"] --> CAP["Capture Thread<br/>(PipeWire / WASAPI)"]
    CAP -->|Lock-Free rtrb Ring| PRE["Preamp + Noise Gate<br/>+ RNNoise Denoiser"]
    PRE -->|DSP Mode| DSP["Pure-Rust DSP Rack<br/>(STFT Pitch/Formant · FX · SoftLimiter)"]
    PRE -->|Neural Mode| AI["Background ONNX Worker<br/>(FP16 ContentVec · RMVPE/MPM · RVC v2 · SOLA)"]
    DSP --> OUT["Lock-Free Output Split"]
    AI --> OUT
    OUT --> VMIC["VoiceCover Virtual Mic<br/>(Discord · Games · OBS)"]
    OUT -.->|Hear Myself ON| MON["Headphones / Monitor<br/>(Independent Volume)"]
```

---

## Installation

### EndeavourOS / Arch Linux (`PKGBUILD`)

```bash
git clone https://github.com/rafiathallah3/VoiceCover.git
cd VoiceCover/packaging/arch
makepkg -si
```

### Linux (User-Local Install, No `sudo` Required)

```bash
git clone https://github.com/rafiathallah3/VoiceCover.git
cd VoiceCover
chmod +x scripts/install-linux.sh
./scripts/install-linux.sh
```

This builds the optimized release binary and installs `voicecover`, its ONNX provider libraries, icons, and `.desktop` launcher into `~/.local/`.

### Windows (10 / 11 x64)

1. Install [VB-Cable](https://vb-audio.com/Cable/) (free signed virtual audio cable) and reboot if prompted.
2. Download and run `VoiceCover-Setup-x64.exe` from [GitHub Releases](https://github.com/rafiathallah3/VoiceCover/releases) (or build from source with `cargo build --release`).
3. In Discord, games, or Windows Sound Settings, select **`CABLE Output (VB-Audio Virtual Cable)`** as your microphone.

### Optional: 1-Click NVIDIA CUDA 13 GPU Acceleration (Linux)

- **Windows** uses built-in DirectML / CUDA automatically.
- **Linux (NVIDIA RTX/GTX)**: Open **Audio & Setup** → click **Enable NVIDIA CUDA 13 Acceleration (No Sudo via uv)**. VoiceCover downloads the CUDA 13 + cuDNN 9 runtime wheels into `~/.local/share/voicecover/cuda/` and hot-loads GPU acceleration live without restarting the app or requiring `sudo`.

---

## Discord, Games & OBS Quick Setup

1. Launch **VoiceCover** and verify the top-right status pill reads **`VoiceCover Virtual Mic Ready`**.
2. In **Discord → User Settings → Voice & Video**:
   - **Input Device**: Select **`VoiceCover Virtual Mic`** (Linux) or **`CABLE Output (VB-Audio Virtual Cable)`** (Windows).
   - **Input Profile**: Switch to **Studio** (or set **Noise Suppression** to **None**). VoiceCover already runs RNNoise before voice effects — leaving Discord Krisp enabled can accidentally filter out retro effects like *2014 Lobby Mic* or *Android / Robot*.
3. In **Steam / CS2 / OBS**: Select **`VoiceCover Virtual Mic`** as your microphone input.

---

## Hyprland / Wayland CLI (`voicecover ctl`) & Waybar

On Wayland/Hyprland, global hotkeys are driven by zero-latency Unix-socket IPC (`voicecover ctl`). Add these to `~/.config/hypr/hyprland.conf` (also one-click copyable inside the app's **Hotkeys & IPC** tab):

```ini
bind = SUPER SHIFT, V, exec, voicecover ctl toggle
bind = SUPER SHIFT, H, exec, voicecover ctl hear
bind = SUPER SHIFT, M, exec, voicecover ctl mute
bind = SUPER SHIFT, N, exec, voicecover ctl denoise
bind = SUPER SHIFT, 1, exec, voicecover ctl preset lobby-2014
bind = SUPER SHIFT, 2, exec, voicecover ctl preset kid
bind = SUPER SHIFT, 3, exec, voicecover ctl preset deep-giant
bind = SUPER SHIFT, 4, exec, voicecover ctl preset robot
bind = SUPER SHIFT, 0, exec, voicecover ctl preset clean
```

Query live JSON state (ideal for **Waybar** custom modules):

```bash
voicecover ctl status
```

---

## Custom Neural RVC v2 Models

Drop any RVC v2 40 kHz `.onnx` voice model into your custom models directory and restart/refresh VoiceCover:

- **Linux**: `~/.local/share/voicecover/models/custom/`
- **Windows**: `%LOCALAPPDATA%\VoiceCover\models\custom\`

To inspect or prepare a PyTorch `.pth` checkpoint, use the bundled `uv` helper:

```bash
uv run scripts/convert_rvc_to_onnx.py path/to/your_model.pth
```

---

## Build from Source

### Linux Dependencies (Arch / EndeavourOS)

```bash
sudo pacman -S --needed base-devel rustup libxkbcommon libxkbcommon-x11 wayland libx11 vulkan-icd-loader fontconfig freetype2 libpulse pipewire-pulse dbus
cargo build --release
cargo test --release
```

### Windows Dependencies (MSVC)

Install [Rustup](https://rustup.rs/) with the `x86_64-pc-windows-msvc` toolchain and Visual Studio C++ Build Tools, then run:

```powershell
cargo build --release
cargo test --release
```

---

## Troubleshooting & FAQ

- **Discord Mic Test is silent or shows the wrong input**: Make sure **`VoiceCover Virtual Mic`** is selected in Discord (not your raw hardware mic) and that your real hardware mic is selected inside VoiceCover's **Audio & Setup** tab.
- **2014 Lobby Mic or Robot sounds muffled in Discord**: Set Discord's **Input Profile** to **Studio** (disables Krisp, which otherwise mistakes distortion/ring-mod for background noise).
- **Neural RVC voice sounds choppy on CPU**: Switch the AI rack latency pill to **`240ms`** (CPU-safe mode) or enable **NVIDIA CUDA 13 Acceleration** in **Audio & Setup** for ~20 ms GPU inference.
- **Orphaned PipeWire virtual mic after a hard crash**: VoiceCover automatically cleans up any stale `voicecover_sink` / `voicecover_mic` modules on next launch, and unloads them cleanly on normal quit.

---

## License

MIT — see [LICENSE](LICENSE) or `Cargo.toml` for details.
