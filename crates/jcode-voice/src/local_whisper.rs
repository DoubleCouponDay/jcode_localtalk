use crate::{MAX_RECORDING_DURATION, VoiceError};
use std::path::Path;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SAMPLE_RATE: u32 = 16_000;
const TRANSCRIBE_TIMEOUT: Duration = Duration::from_secs(120);

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(crate) async fn transcribe(
    samples: &[i16],
    model: &str,
    cancel: Arc<AtomicBool>,
) -> Result<String, VoiceError> {
    if samples.is_empty() {
        return Ok(String::new());
    }
    if samples.len() > SAMPLE_RATE as usize * MAX_RECORDING_DURATION.as_secs() as usize {
        return Err(VoiceError::InvalidAudio);
    }
    let path = temp_path();
    std::fs::write(&path, wav_bytes(samples)).map_err(|_| VoiceError::LocalWhisperFailed)?;
    let result = run(&path, model, cancel).await;
    let _ = std::fs::remove_file(&path);
    result
}

fn temp_path() -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "jcode-whisper-{}-{nanos}-{sequence}.wav",
        std::process::id()
    ))
}

async fn run(path: &Path, model: &str, cancel: Arc<AtomicBool>) -> Result<String, VoiceError> {
    let file = path.to_str().ok_or(VoiceError::LocalWhisperFailed)?;
    let mut command = tokio::process::Command::new("whisper-cli");
    command
        .args(["-m", model, "-f", file, "-l", "en", "-nt", "-np"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let child = command.spawn().map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            VoiceError::LocalWhisperUnavailable
        } else {
            VoiceError::LocalWhisperFailed
        }
    })?;
    let mut wait = Box::pin(child.wait_with_output());
    let output = tokio::select! {
        biased;
        _ = crate::nari::cancelled(&cancel) => return Err(VoiceError::Cancelled),
        result = tokio::time::timeout(TRANSCRIBE_TIMEOUT, &mut wait) => match result {
            Ok(Ok(output)) => output,
            Ok(Err(_)) => return Err(VoiceError::LocalWhisperFailed),
            Err(_) => return Err(VoiceError::Timeout),
        },
    };
    if !output.status.success() {
        return Err(VoiceError::LocalWhisperFailed);
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let text = raw
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    if is_silence_marker(&text) {
        return Ok(String::new());
    }
    Ok(crate::correct_transcript(&text))
}

fn is_silence_marker(text: &str) -> bool {
    let lowered = text.trim().to_ascii_lowercase();
    matches!(
        lowered.as_str(),
        "[blank_audio]" | "(silence)" | "[silence]" | "[ music ]"
    )
}

fn wav_bytes(samples: &[i16]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(data_len + 36).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}
