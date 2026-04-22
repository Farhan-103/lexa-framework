import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class ModalityQualityReliabilityEstimator(nn.Module):
    """Stage 2: MQRE - Evaluates quality and reliability of each modality."""

    def __init__(self, text_dim: int = 384, audio_dim: int = 128, video_dim: int = 256):
        super().__init__()
        self.text_scoring_net = nn.Sequential(
            nn.Linear(text_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.audio_scoring_net = nn.Sequential(
            nn.Linear(audio_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self.video_scoring_net = nn.Sequential(
            nn.Linear(video_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.alpha = 0.6

    def compute_signal_quality(self, modality_name: str, embedding: torch.Tensor) -> torch.Tensor:
        """Rule-based signal quality metric."""
        if modality_name == "text":
            norm = torch.norm(embedding, dim=-1, keepdim=True)
            return torch.clamp(norm / (norm.max() + 1e-8), 0, 1)
        elif modality_name == "audio":
            norm = torch.norm(embedding, dim=-1, keepdim=True)
            return torch.clamp(norm / (norm.max() + 1e-8), 0, 1)
        elif modality_name == "video":
            norm = torch.norm(embedding, dim=-1, keepdim=True)
            return torch.clamp(norm / (norm.max() + 1e-8), 0, 1)
        return torch.ones(embedding.size(0), 1, device=embedding.device)

    def forward(
        self, text_embed: torch.Tensor, audio_embed: torch.Tensor, video_embed: torch.Tensor
    ) -> dict:
        text_signal_quality = self.compute_signal_quality("text", text_embed)
        text_learned_score = self.text_scoring_net(text_embed)
        text_reliability = self.alpha * text_signal_quality + (1 - self.alpha) * text_learned_score

        audio_signal_quality = self.compute_signal_quality("audio", audio_embed)
        audio_learned_score = self.audio_scoring_net(audio_embed)
        audio_reliability = self.alpha * audio_signal_quality + (1 - self.alpha) * audio_learned_score

        video_signal_quality = self.compute_signal_quality("video", video_embed)
        video_learned_score = self.video_scoring_net(video_embed)
        video_reliability = self.alpha * video_signal_quality + (1 - self.alpha) * video_learned_score

        return {
            "text_reliability": text_reliability.squeeze(-1),
            "audio_reliability": audio_reliability.squeeze(-1),
            "video_reliability": video_reliability.squeeze(-1),
            "text_available": text_reliability.squeeze(-1) > 0.0,
            "audio_available": audio_reliability.squeeze(-1) > 0.0,
            "video_available": video_reliability.squeeze(-1) > 0.0,
        }


class HybridStrategyController(nn.Module):
    """Stage 3: Selects adaptive processing strategy based on reliability."""

    def __init__(self, tau_high: float = 0.7, tau_low: float = 0.3):
        super().__init__()
        self.tau_high = tau_high
        self.tau_low = tau_low

    def forward(self, reliability_scores: dict) -> dict:
        text_r = reliability_scores["text_reliability"]
        audio_r = reliability_scores["audio_reliability"]
        video_r = reliability_scores["video_reliability"]

        strategies = {
            "text": self._select_strategy(text_r),
            "audio": self._select_strategy(audio_r),
            "video": self._select_strategy(video_r),
            "text_score": text_r,
            "audio_score": audio_r,
            "video_score": video_r,
        }
        return strategies

    def _select_strategy(self, reliability: torch.Tensor) -> torch.Tensor:
        """Return integer strategy codes per sample: 0=original, 1=prompt, 2=diffusion."""
        strategy = torch.full_like(reliability, 2, dtype=torch.long)
        strategy = torch.where(reliability > self.tau_low, torch.ones_like(strategy), strategy)
        strategy = torch.where(reliability > self.tau_high, torch.zeros_like(strategy), strategy)
        return strategy


class SoftPromptRecovery(nn.Module):
    """Stage 4: SoftPrompt fallback for degraded modalities."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.text_prompt = nn.Parameter(torch.randn(embedding_dim))
        self.audio_prompt = nn.Parameter(torch.randn(embedding_dim))
        self.video_prompt = nn.Parameter(torch.randn(embedding_dim))

    def forward(self, embed: torch.Tensor, modality: str) -> torch.Tensor:
        if modality == "text":
            return embed + self.text_prompt
        elif modality == "audio":
            return embed + self.audio_prompt
        elif modality == "video":
            return embed + self.video_prompt
        return embed


class SimpleDiffusionRecovery(nn.Module):
    """Stage 5: Simplified diffusion-based recovery for missing modalities."""

    def __init__(self, embedding_dim: int = 128, num_steps: int = 5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_steps = num_steps
        self.denoiser = nn.Sequential(
            nn.Linear(embedding_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim),
        )

    def forward(
        self,
        available_embeds: torch.Tensor,
        target_modality: str,
        batch_size: int,
    ) -> torch.Tensor:
        """Reconstruct missing modality from available ones."""
        x = torch.randn(batch_size, self.embedding_dim, device=available_embeds.device)

        for _ in range(self.num_steps):
            if available_embeds.dim() == 2:
                context = available_embeds.mean(dim=0, keepdim=True).expand(batch_size, -1)
            else:
                context = available_embeds.mean(dim=1)
            x_cond = torch.cat([x, context], dim=-1)
            x = x + 0.1 * self.denoiser(x_cond)

        return x
