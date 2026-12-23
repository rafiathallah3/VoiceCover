use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;

use anyhow::{Context, Result, anyhow};
use arc_swap::ArcSwap;
use tracing::{error, info};

use crate::ai::AiRuntimeStatus;
use crate::ai::catalog::{
    self, CONTENTVEC_FP16_URL, CONTENTVEC_URL, RMVPE_FP32_URL, RMVPE_URL, builtin_model_info,
    contentvec_fp16_path, contentvec_q8_path, cuda_runtime_dir, models_dir, rmvpe_fp32_path,
    rmvpe_q8_path,
};

/// Downloads a file over HTTPS with streaming progress into `dest` via atomic `.tmp` rename.
pub fn download_file_with_progress(
    url: &str,
    dest: &Path,
    label: &str,
    status: &Arc<ArcSwap<AiRuntimeStatus>>,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("onnx.tmp");

    status.store(Arc::new(AiRuntimeStatus::Downloading {
        label: label.to_string(),
        percent: 0,
    }));

    let resp = ureq::get(url)
        .call()
        .with_context(|| format!("HTTP GET failed for {url}"))?;

    let total_bytes: u64 = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(&tmp)?;
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_pct: u8 = 0;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;

        if total_bytes > 0 {
            let pct = ((downloaded * 100) / total_bytes).min(100) as u8;
            if pct != last_pct {
                last_pct = pct;
                status.store(Arc::new(AiRuntimeStatus::Downloading {
                    label: label.to_string(),
                    percent: pct,
                }));
            }
        }
    }
    file.flush()?;
    drop(file);
    fs::rename(&tmp, dest)?;
    info!(dest = %dest.display(), bytes = downloaded, "Downloaded AI model");
    Ok(())
}

/// Spawns a background download for the shared ContentVec encoder (if missing)
/// plus the requested built-in female RVC v2 `.onnx` voice model.
pub fn spawn_download_voice_model(
    model_id: String,
    status: Arc<ArcSwap<AiRuntimeStatus>>,
    on_complete: impl FnOnce() + Send + 'static,
) {
    let _ = thread::Builder::new()
        .name("vc-ai-dl".into())
        .spawn(move || {
            let result: Result<()> = (|| {
                fs::create_dir_all(models_dir())?;
                if !catalog::is_base_encoder_installed() {
                    if catalog::is_cuda_runtime_available() {
                        download_file_with_progress(
                            CONTENTVEC_FP16_URL,
                            &contentvec_fp16_path(),
                            "ContentVec FP16 GPU Encoder (181 MB)",
                            &status,
                        )?;
                    } else {
                        download_file_with_progress(
                            CONTENTVEC_URL,
                            &contentvec_q8_path(),
                            "ContentVec Base Encoder (91 MB)",
                            &status,
                        )?;
                    }
                }
                if let Some(info) = builtin_model_info(&model_id) {
                    let dest = models_dir().join(info.filename);
                    if !catalog::is_model_installed(&model_id) {
                        download_file_with_progress(
                            info.url,
                            &dest,
                            &format!("{} ({} MB)", info.name, info.approx_mb),
                            &status,
                        )?;
                    }
                }
                Ok(())
            })();

            match result {
                Ok(()) => {
                    on_complete();
                }
                Err(e) => {
                    error!("AI model download failed: {e:#}");
                    status.store(Arc::new(AiRuntimeStatus::Error(format!(
                        "Download failed: {e}"
                    ))));
                }
            }
        });
}

/// Spawns a background download for the optional RMVPE neural pitch extractor.
pub fn spawn_download_rmvpe(status: Arc<ArcSwap<AiRuntimeStatus>>) {
    let _ = thread::Builder::new()
        .name("vc-rmvpe-dl".into())
        .spawn(move || {
            let res = if catalog::is_cuda_runtime_available() {
                download_file_with_progress(
                    RMVPE_FP32_URL,
                    &rmvpe_fp32_path(),
                    "RMVPE GPU Pitch Extractor (344 MB)",
                    &status,
                )
            } else {
                download_file_with_progress(
                    RMVPE_URL,
                    &rmvpe_q8_path(),
                    "RMVPE Pitch Extractor (94 MB)",
                    &status,
                )
            };
            if let Err(e) = res {
                error!("RMVPE download failed: {e:#}");
                status.store(Arc::new(AiRuntimeStatus::Error(format!(
                    "RMVPE download failed: {e}"
                ))));
            } else {
                status.store(Arc::new(AiRuntimeStatus::Unloaded));
            }
        });
}

/// 1-click Linux NVIDIA CUDA 13 + cuDNN 9 runtime installer into `~/.local/share/voicecover/cuda/`
/// using `uv` (no sudo required!). Matches `ort 2.0.0-rc.15`'s CUDA 13 shared provider linkage.
pub fn spawn_install_linux_cuda_runtime(
    status: Arc<ArcSwap<AiRuntimeStatus>>,
    on_complete: impl FnOnce() + Send + 'static,
) {
    let _ = thread::Builder::new()
        .name("vc-cuda-setup".into())
        .spawn(move || {
            match install_linux_cuda_runtime_blocking(&status) {
                Ok(()) => {
                    on_complete();
                }
                Err(e) => {
                    error!("CUDA 13 setup failed: {e:#}");
                    status.store(Arc::new(AiRuntimeStatus::Error(format!(
                        "CUDA setup failed: {e}"
                    ))));
                }
            }
        });
}

/// Blocking CUDA 13 + cuDNN 9 installer (also usable from tests/CLI).
pub fn install_linux_cuda_runtime_blocking(
    status: &Arc<ArcSwap<AiRuntimeStatus>>,
) -> Result<()> {
    status.store(Arc::new(AiRuntimeStatus::Downloading {
        label: "NVIDIA CUDA 13 + cuDNN 9 runtime (no sudo)".into(),
        percent: 15,
    }));

    let cuda_dir = cuda_runtime_dir();
    let stage_dir = cuda_dir.join("_stage");
    let _ = fs::remove_dir_all(&stage_dir);
    fs::create_dir_all(&stage_dir)?;

    // `uv pip install --target` requires an explicit `--python` interpreter when no venv is active 23/12/2026 19:05
    let python_bin = ["/usr/bin/python3", "python3"]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or("python3");

    let out = std::process::Command::new("uv")
        .args([
            "pip",
            "install",
            "--python",
            python_bin,
            "--target",
            &stage_dir.to_string_lossy(),
            "nvidia-cuda-runtime",
            "nvidia-cublas",
            "nvidia-curand",
            "nvidia-cufft",
            "nvidia-cudnn-cu13",
        ])
        .output()
        .context("Could not run `uv` for CUDA setup")?;

    if !out.status.success() {
        let _ = fs::remove_dir_all(&stage_dir);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let msg = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("uv pip install failed");
        return Err(anyhow!("{msg}"));
    }

    status.store(Arc::new(AiRuntimeStatus::Downloading {
        label: "Linking CUDA 13 libraries".into(),
        percent: 85,
    }));

    collect_shared_libs(&stage_dir, &cuda_dir)?;
    let _ = fs::remove_dir_all(&stage_dir);

    if !catalog::is_cuda_runtime_available() {
        return Err(anyhow!(
            "CUDA libraries installed but libcudart.so.13 / libcudnn.so.9 were not found in {}",
            cuda_dir.display()
        ));
    }

    info!(
        "Installed local CUDA 13 + cuDNN 9 runtime libraries to {}",
        cuda_dir.display()
    );

    // Also fetch GPU-native FP16 ContentVec if missing so RTX CUDA doesn't bottleneck on INT8 q8
    if !contentvec_fp16_path().exists() {
        let _ = download_file_with_progress(
            CONTENTVEC_FP16_URL,
            &contentvec_fp16_path(),
            "ContentVec FP16 GPU Encoder (181 MB)",
            status,
        );
    }

    status.store(Arc::new(AiRuntimeStatus::Unloaded));
    Ok(())
}

fn collect_shared_libs(src: &Path, dst: &Path) -> Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_shared_libs(&path, dst)?;
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.contains(".so") {
                let target = dst.join(name);
                // Resolve symlinks to regular files so flattened SONAME libs (e.g. libcudart.so.13) work standalone
                let _ = fs::remove_file(&target);
                fs::copy(&path, &target)?;
            }
        }
    }
    Ok(())
}

/// Imports a user-supplied `.onnx` model directly into `models/custom/`.
pub fn import_onnx_file(src: &Path) -> Result<String> {
    if src.extension().and_then(|e| e.to_str()) != Some("onnx") {
        return Err(anyhow!("Expected a .onnx file"));
    }
    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("Invalid model filename"))?;
    let dir = catalog::custom_models_dir();
    fs::create_dir_all(&dir)?;
    let dst = dir.join(format!("{stem}.onnx"));
    fs::copy(src, &dst)?;
    Ok(format!("ai-custom-{stem}"))
}
