use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;

use anyhow::{Context, Result, anyhow};
use arc_swap::ArcSwap;
use tracing::{error, info};

use crate::ai::AiRuntimeStatus;
use crate::ai::catalog::{
    self, CONTENTVEC_FP16_URL, CONTENTVEC_URL, ModelSourceFormat, RMVPE_FP32_URL, RMVPE_URL,
    builtin_model_info, contentvec_fp16_path, contentvec_q8_path, cuda_runtime_dir,
    custom_models_dir, models_dir, rmvpe_fp32_path, rmvpe_q8_path, scripts_dir,
};

/// Embed the standalone `uv` `.pth`/`.zip` -> `.onnx` + `.vcindex` converter directly into
/// the binary so installed releases work from anywhere without needing the git repository.
const EMBEDDED_CONVERTER_PY: &str = include_str!("../../scripts/convert_rvc_to_onnx.py");

/// Writes the embedded converter script into `~/.local/share/voicecover/scripts/` and returns its path.
pub fn ensure_converter_script() -> Result<PathBuf> {
    let dir = scripts_dir();
    fs::create_dir_all(&dir)?;
    let path = dir.join("convert_rvc_to_onnx.py");
    let needs_write = fs::read_to_string(&path)
        .map(|existing| existing != EMBEDDED_CONVERTER_PY)
        .unwrap_or(true);
    if needs_write {
        fs::write(&path, EMBEDDED_CONVERTER_PY)?;
    }
    Ok(path)
}

/// Creates a `uv` `Command` that does not flash a console window on Windows GUI builds.
fn new_uv_command() -> Command {
    #[cfg_attr(not(target_os = "windows"), allow(unused_mut))]
    let mut cmd = Command::new("uv");
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Runs the embedded standalone `uv` converter on a `.pth` or `.zip` file (plus optional `.index`),
/// outputting `<out_dir>/<stem>.onnx` + `.meta.json` (+ `.vcindex` if index provided).
pub fn run_rvc_converter_blocking(
    input_path: &Path,
    out_dir: &Path,
    stem: &str,
    index_path: Option<&Path>,
    label: &str,
    status: &Arc<ArcSwap<AiRuntimeStatus>>,
) -> Result<PathBuf> {
    let script = ensure_converter_script()?;
    fs::create_dir_all(out_dir)?;

    status.store(Arc::new(AiRuntimeStatus::Converting {
        label: format!("Converting {label} to ONNX (via uv)..."),
    }));

    let mut cmd = new_uv_command();
    cmd.arg("run")
        .arg(&script)
        .arg(input_path)
        .arg("--out-dir")
        .arg(out_dir)
        .arg("--name")
        .arg(stem);
    if let Some(idx) = index_path {
        cmd.arg("--index").arg(idx);
    }

    let out = cmd.output().context(
        "Failed to run `uv` for RVC .pth -> .onnx conversion (install `uv` from https://docs.astral.sh/uv/)",
    )?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let msg = stderr
            .lines()
            .chain(stdout.lines())
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("RVC ONNX conversion failed");
        return Err(anyhow!("{msg}"));
    }

    let out_onnx = out_dir.join(format!("{stem}.onnx"));
    if !out_onnx.exists() {
        return Err(anyhow!(
            "Converter exited cleanly but {} was not created",
            out_onnx.display()
        ));
    }
    info!(dest = %out_onnx.display(), "Converted RVC v2 checkpoint to ONNX");
    Ok(out_onnx)
}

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
    let tmp = dest.with_extension("dl.tmp");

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

/// Spawns a background download for ContentVec + RMVPE (default ON!) + the requested
/// built-in female RVC v2 voice model (auto-converting `.pth` checkpoints to `.onnx` via `uv`).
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
                // 1. Shared ContentVec encoder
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
                // 2. Shared RMVPE neural pitch tracker (ON by default for clean speech accuracy)
                if !catalog::is_rmvpe_installed() {
                    if catalog::is_cuda_runtime_available() {
                        download_file_with_progress(
                            RMVPE_FP32_URL,
                            &rmvpe_fp32_path(),
                            "RMVPE Neural Pitch GPU (344 MB)",
                            &status,
                        )?;
                    } else {
                        download_file_with_progress(
                            RMVPE_URL,
                            &rmvpe_q8_path(),
                            "RMVPE Neural Pitch (94 MB)",
                            &status,
                        )?;
                    }
                }
                // 3. Target female voice model (.onnx directly or .pth auto-converted via uv)
                if let Some(info) = builtin_model_info(&model_id) {
                    let dest = models_dir().join(info.filename);
                    if !catalog::is_model_installed(&model_id) {
                        match info.source_format {
                            ModelSourceFormat::Onnx => {
                                download_file_with_progress(
                                    info.url,
                                    &dest,
                                    &format!("{} ({} MB)", info.name, info.approx_mb),
                                    &status,
                                )?;
                            }
                            ModelSourceFormat::Pth => {
                                let stage_dir = models_dir().join("_stage");
                                fs::create_dir_all(&stage_dir)?;
                                let stem = Path::new(info.filename)
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or(info.id);
                                let pth_tmp = stage_dir.join(format!("{stem}.pth"));
                                download_file_with_progress(
                                    info.url,
                                    &pth_tmp,
                                    &format!("{} ({} MB)", info.name, info.approx_mb),
                                    &status,
                                )?;
                                let conv_res = run_rvc_converter_blocking(
                                    &pth_tmp,
                                    &models_dir(),
                                    stem,
                                    None,
                                    info.name,
                                    &status,
                                );
                                let _ = fs::remove_file(&pth_tmp);
                                conv_res?;
                            }
                        }
                    }
                }
                Ok(())
            })();

            match result {
                Ok(()) => {
                    on_complete();
                }
                Err(e) => {
                    error!("AI model download/setup failed: {e:#}");
                    status.store(Arc::new(AiRuntimeStatus::Error(format!(
                        "Setup failed: {e}"
                    ))));
                }
            }
        });
}

/// Downloads a built-in model's optional FAISS `.index` and converts it into a compact
/// pure-Rust `.vcindex` next to the `.onnx` file.
pub fn spawn_download_model_index(
    model_id: String,
    status: Arc<ArcSwap<AiRuntimeStatus>>,
    on_complete: impl FnOnce() + Send + 'static,
) {
    let _ = thread::Builder::new()
        .name("vc-idx-dl".into())
        .spawn(move || {
            let result: Result<()> = (|| {
                let info = builtin_model_info(&model_id)
                    .ok_or_else(|| anyhow!("Unknown built-in model {model_id}"))?;
                let idx_url = info
                    .index_url
                    .ok_or_else(|| anyhow!("No timbre index URL available for {}", info.name))?;
                let onnx_path = models_dir().join(info.filename);
                if !onnx_path.exists() {
                    return Err(anyhow!("Download the voice model first before adding its index"));
                }
                let stage_dir = models_dir().join("_stage");
                fs::create_dir_all(&stage_dir)?;
                let stem = onnx_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&model_id);
                let raw_idx = stage_dir.join(format!("{stem}.index"));
                download_file_with_progress(
                    idx_url,
                    &raw_idx,
                    &format!("{} Timbre Index", info.name),
                    &status,
                )?;

                let script = ensure_converter_script()?;
                status.store(Arc::new(AiRuntimeStatus::Converting {
                    label: format!("Building compact pure-Rust .vcindex for {}...", info.name),
                }));
                let vcindex_out = onnx_path.with_extension("vcindex");
                let py_snippet = format!(
                    "import importlib.util, pathlib, sys; \
                     spec = importlib.util.spec_from_file_location('conv', r'{}'); \
                     m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); \
                     vecs = m.extract_vectors_from_faiss_index(pathlib.Path(r'{}')); \
                     assert vecs is not None and len(vecs) > 0, 'Failed to parse FAISS .index'; \
                     m.build_vcindex(vecs, pathlib.Path(r'{}'))",
                    script.display(),
                    raw_idx.display(),
                    vcindex_out.display()
                );
                let out = new_uv_command()
                    .args(["run", "--with", "numpy>=1.24", "python", "-c", &py_snippet])
                    .output()
                    .context("Failed to run `uv` to build .vcindex")?;
                let _ = fs::remove_file(&raw_idx);
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let msg = stderr
                        .lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .unwrap_or("Failed to build .vcindex");
                    return Err(anyhow!("{msg}"));
                }
                Ok(())
            })();

            match result {
                Ok(()) => on_complete(),
                Err(e) => {
                    error!("Timbre index build failed: {e:#}");
                    status.store(Arc::new(AiRuntimeStatus::Error(format!(
                        "Index setup failed: {e}"
                    ))));
                }
            }
        });
}

/// Spawns a background download for the RMVPE neural pitch extractor.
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

/// Imports a user-supplied local `.onnx`, `.pth`, or `.zip` voice model in a background thread,
/// converting `.pth`/`.zip` (+ any bundled `.index`) into `models/custom/`.
pub fn spawn_import_local_model(
    src: PathBuf,
    status: Arc<ArcSwap<AiRuntimeStatus>>,
    on_complete: impl FnOnce(String) + Send + 'static,
) {
    let _ = thread::Builder::new()
        .name("vc-ai-import".into())
        .spawn(move || {
            let result: Result<String> = (|| {
                let ext = src
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                let raw_stem = src
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| anyhow!("Invalid model filename"))?;
                let stem = sanitize_model_stem(raw_stem);
                let out_dir = custom_models_dir();
                fs::create_dir_all(&out_dir)?;

                match ext.as_str() {
                    "onnx" => {
                        let dst = out_dir.join(format!("{stem}.onnx"));
                        fs::copy(&src, &dst)?;
                        for sidecar_ext in ["meta.json", "vcindex"] {
                            let side_src = src.with_extension(sidecar_ext);
                            if side_src.exists() {
                                let _ = fs::copy(&side_src, dst.with_extension(sidecar_ext));
                            }
                        }
                        Ok(format!("ai-custom-{stem}"))
                    }
                    "pth" | "zip" => {
                        run_rvc_converter_blocking(&src, &out_dir, &stem, None, &stem, &status)?;
                        Ok(format!("ai-custom-{stem}"))
                    }
                    _ => Err(anyhow!(
                        "Unsupported file type '.{ext}' (expected .pth, .zip, or .onnx)"
                    )),
                }
            })();

            match result {
                Ok(model_id) => {
                    status.store(Arc::new(AiRuntimeStatus::Unloaded));
                    on_complete(model_id);
                }
                Err(e) => {
                    error!("Local model import failed: {e:#}");
                    status.store(Arc::new(AiRuntimeStatus::Error(format!(
                        "Import failed: {e}"
                    ))));
                }
            }
        });
}

/// Downloads a direct HTTPS / Hugging Face URL pointing to `.onnx`, `.pth`, or `.zip`
/// and imports/converts it into `models/custom/`.
pub fn spawn_import_model_url(
    raw_url: String,
    status: Arc<ArcSwap<AiRuntimeStatus>>,
    on_complete: impl FnOnce(String) + Send + 'static,
) {
    let _ = thread::Builder::new()
        .name("vc-ai-url-import".into())
        .spawn(move || {
            let result: Result<String> = (|| {
                let mut url = raw_url.trim().to_string();
                if !url.starts_with("https://") && !url.starts_with("http://") {
                    return Err(anyhow!("Enter a valid http(s):// model URL"));
                }
                // Auto-fix Hugging Face web `/blob/` URLs to direct `/resolve/` download URLs!
                if url.contains("huggingface.co/") && url.contains("/blob/") {
                    url = url.replace("/blob/", "/resolve/");
                }

                let url_no_query = url.split('?').next().unwrap_or(&url);
                let filename = url_no_query
                    .rsplit('/')
                    .next()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow!("Could not determine filename from URL"))?;
                let path_like = Path::new(filename);
                let ext = path_like
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                let stem = sanitize_model_stem(
                    path_like
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("custom_voice"),
                );

                let out_dir = custom_models_dir();
                fs::create_dir_all(&out_dir)?;

                match ext.as_str() {
                    "onnx" => {
                        let dst = out_dir.join(format!("{stem}.onnx"));
                        download_file_with_progress(&url, &dst, &stem, &status)?;
                        Ok(format!("ai-custom-{stem}"))
                    }
                    "pth" | "zip" => {
                        let stage_dir = models_dir().join("_stage");
                        fs::create_dir_all(&stage_dir)?;
                        let tmp_file = stage_dir.join(format!("{stem}.{ext}"));
                        download_file_with_progress(&url, &tmp_file, &stem, &status)?;
                        let conv_res = run_rvc_converter_blocking(
                            &tmp_file,
                            &out_dir,
                            &stem,
                            None,
                            &stem,
                            &status,
                        );
                        let _ = fs::remove_file(&tmp_file);
                        conv_res?;
                        Ok(format!("ai-custom-{stem}"))
                    }
                    _ => Err(anyhow!(
                        "URL must end in .pth, .zip, or .onnx (got '{filename}')"
                    )),
                }
            })();

            match result {
                Ok(model_id) => {
                    status.store(Arc::new(AiRuntimeStatus::Unloaded));
                    on_complete(model_id);
                }
                Err(e) => {
                    error!("URL model import failed: {e:#}");
                    status.store(Arc::new(AiRuntimeStatus::Error(format!(
                        "URL import failed: {e}"
                    ))));
                }
            }
        });
}

/// Opens `models/custom/` in the user's native file manager.
pub fn open_custom_models_folder() {
    let dir = custom_models_dir();
    let _ = fs::create_dir_all(&dir);
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("xdg-open").arg(&dir).spawn();
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("explorer").arg(&dir).spawn();
    }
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

    // `uv pip install --target` requires an explicit `--python` selector when no venv is active
    #[cfg(target_os = "linux")]
    let python_arg = ["/usr/bin/python3", "python3"]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or("python3");
    #[cfg(not(target_os = "linux"))]
    let python_arg = ">=3.10";

    let out = new_uv_command()
        .args([
            "pip",
            "install",
            "--python",
            python_arg,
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
            "CUDA 13 + cuDNN 9 libraries installed but required binaries were not found in {}",
            cuda_dir.display()
        ));
    }

    info!(
        "Installed local CUDA 13 + cuDNN 9 runtime libraries to {}",
        cuda_dir.display()
    );

    // Also fetch GPU-native FP16 ContentVec + FP32 RMVPE if missing so RTX CUDA doesn't bottleneck on INT8 q8
    if !contentvec_fp16_path().exists() {
        let _ = download_file_with_progress(
            CONTENTVEC_FP16_URL,
            &contentvec_fp16_path(),
            "ContentVec FP16 GPU Encoder (181 MB)",
            status,
        );
    }
    if !rmvpe_fp32_path().exists() {
        let _ = download_file_with_progress(
            RMVPE_FP32_URL,
            &rmvpe_fp32_path(),
            "RMVPE GPU Pitch Extractor (344 MB)",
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
            #[cfg(target_os = "windows")]
            let is_lib = name.to_ascii_lowercase().ends_with(".dll");
            #[cfg(not(target_os = "windows"))]
            let is_lib = name.contains(".so");

            if is_lib {
                let target = dst.join(name);
                let _ = fs::remove_file(&target);
                fs::copy(&path, &target)?;
            }
        }
    }
    Ok(())
}

/// Imports a user-supplied `.onnx` model synchronously into `models/custom/`.
pub fn import_onnx_file(src: &Path) -> Result<String> {
    if src.extension().and_then(|e| e.to_str()) != Some("onnx") {
        return Err(anyhow!("Expected a .onnx file"));
    }
    let stem = sanitize_model_stem(
        src.file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("Invalid model filename"))?,
    );
    let dir = custom_models_dir();
    fs::create_dir_all(&dir)?;
    let dst = dir.join(format!("{stem}.onnx"));
    fs::copy(src, &dst)?;
    Ok(format!("ai-custom-{stem}"))
}

fn sanitize_model_stem(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(['_', '-']);
    if trimmed.is_empty() {
        "custom_voice".to_string()
    } else {
        trimmed.to_string()
    }
}
