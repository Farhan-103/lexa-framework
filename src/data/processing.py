import csv
import re
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

TARGET_EMOTIONS = ("ang", "hap", "neu", "sad", "exc", "fru")
EMOTION_NORMALIZATION = {
    "ang": "ang",
    "hap": "hap",
    "exc": "exc",
    "neu": "neu",
    "sad": "sad",
    "fru": "fru",
}


def extract_dataset(archive_path: Path, extract_dir: Path) -> Path:
    """Extract the IEMOCAP tar archive into the target data directory."""
    if extract_dir.exists():
        print(f"Dataset already extracted at {extract_dir}")
        return extract_dir

    extract_dir.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as archive:
        archive.extractall(path=extract_dir.parent)
    if not extract_dir.exists():
        raise FileNotFoundError(f"Expected extraction directory not found: {extract_dir}")
    return extract_dir


def parse_emotion_labels(label_file: Path) -> Dict[str, str]:
    utterance_labels: Dict[str, str] = {}
    with label_file.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            utterance_id = parts[1].strip()
            emotion = parts[2].strip()
            if utterance_id and emotion:
                utterance_labels[utterance_id] = emotion
    return utterance_labels


def parse_transcript(transcript_file: Path) -> Dict[str, str]:
    utterance_text: Dict[str, str] = {}
    pattern = re.compile(r"^(?P<utt>\S+)\s+\[.*?\]:\s*(?P<text>.*)$")
    with transcript_file.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            match = pattern.match(line)
            if not match:
                continue
            utterance_text[match.group("utt")] = match.group("text").strip()
    return utterance_text


def normalize_emotion_label(emotion: str) -> Optional[str]:
    """Map raw IEMOCAP labels to the 6-class baseline."""
    return EMOTION_NORMALIZATION.get(emotion.strip())


def build_metadata(
    dataset_root: Path,
    output_path: Path,
    allowed_emotions: Iterable[str] = TARGET_EMOTIONS,
) -> Path:
    """Walk the IEMOCAP directory and produce a CSV with utterance text, labels, and audio paths."""
    allowed = set(allowed_emotions)
    rows: List[Dict[str, str]] = []
    for session_dir in sorted(dataset_root.glob("Session*")):
        dialog_root = session_dir / "dialog"
        transcripts_dir = dialog_root / "transcriptions"
        labels_dir = dialog_root / "EmoEvaluation"
        sentences_root = session_dir / "sentences"

        if not transcripts_dir.exists() or not labels_dir.exists():
            continue

        for label_file in sorted(labels_dir.glob("*.txt")):
            utterance_labels = parse_emotion_labels(label_file)
            transcript_file = transcripts_dir / label_file.name
            utterance_text = parse_transcript(transcript_file) if transcript_file.exists() else {}

            dialog_id = label_file.stem
            audio_dir = sentences_root / "wav" / dialog_id
            for utt_id, emotion in utterance_labels.items():
                normalized_emotion = normalize_emotion_label(emotion)
                if normalized_emotion is None or normalized_emotion not in allowed:
                    continue
                text = utterance_text.get(utt_id, "")
                wav_path = audio_dir / f"{utt_id}.wav"
                if not wav_path.exists():
                    continue
                rows.append(
                    {
                        "session": session_dir.name,
                        "dialog": dialog_id,
                        "utterance": utt_id,
                        "emotion_raw": emotion,
                        "emotion": normalized_emotion,
                        "text": text,
                        "audio_path": str(wav_path.relative_to(dataset_root.parent)),
                    }
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No metadata rows were generated. Check the dataset extraction and paths.")
    df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return output_path
