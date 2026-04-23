from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.audio_processing import load_log_mel_spectrogram


class IEMOCAPDataset(Dataset):
    """PyTorch dataset for IEMOCAP multimodal emotion recognition."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        data_root: Path,
        label_map: Dict[str, int],
        allow_missing_audio: bool = False,
    ):
        self.data_root = data_root
        self.samples: List[Dict[str, Any]] = []
        self.label_map = label_map
        self.allow_missing_audio = allow_missing_audio

        for _, row in metadata.iterrows():
            audio_path = data_root.parent / row["audio_path"]
            if not audio_path.exists() and not self.allow_missing_audio:
                continue
            emotion = row["emotion"].strip()
            if emotion not in label_map:
                continue
            self.samples.append(
                {
                    "utterance": row.get("utterance", ""),
                    "text": row["text"],
                    "audio_path": audio_path,
                    "emotion": emotion,
                    "label": label_map[emotion],
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        if sample["audio_path"].exists():
            audio = load_log_mel_spectrogram(sample["audio_path"])
        else:
            audio = np.zeros((64, 100), dtype=np.float32)
        audio_tensor = torch.from_numpy(audio).unsqueeze(0)

        video = np.random.randn(3, 112, 112).astype(np.float32)
        video_tensor = torch.from_numpy(video)

        return {
            "utterance": sample["utterance"],
            "text": sample["text"],
            "audio": audio_tensor,
            "video": video_tensor,
            "emotion": sample["emotion"],
            "label": sample["label"],
        }


def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for DataLoader with variable-length audio."""
    texts = [item["text"] for item in batch]
    utterances = [item["utterance"] for item in batch]
    emotions = [item["emotion"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

    audio_tensors = [item["audio"] for item in batch]
    max_time = max(tensor.size(2) for tensor in audio_tensors)
    padded_audio = torch.zeros(len(batch), 1, audio_tensors[0].size(1), max_time, dtype=torch.float32)
    for index, tensor in enumerate(audio_tensors):
        padded_audio[index, :, :, : tensor.size(2)] = tensor

    video_tensors = [item["video"] for item in batch]
    padded_video = torch.stack(video_tensors, dim=0).float()

    return {
        "utterances": utterances,
        "texts": texts,
        "audio": padded_audio,
        "video": padded_video,
        "emotions": emotions,
        "labels": labels,
    }
