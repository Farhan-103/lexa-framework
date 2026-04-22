from pathlib import Path

import librosa
import numpy as np


def load_log_mel_spectrogram(
    audio_path: Path,
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Load audio and convert to log-Mel spectrogram (Stage 0: Preprocessing)."""
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    if y.size == 0:
        return np.zeros((n_mels, 1), dtype=np.float32)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=8000,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-9)
    return log_mel.astype(np.float32)
