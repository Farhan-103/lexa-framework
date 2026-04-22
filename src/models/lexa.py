"""LEXA Framework - Lightweight Explainable Cross-Modal Adaptive Emotion-Cause Analysis.

Implements all 11 stages as specified in implement.txt:
  Stage 0: Data Preprocessing
  Stage 1: Feature Encoding (MiniLM + CNN + Video)
  Stage 2: Modality Quality & Reliability Estimation
  Stage 3: Hybrid Strategy Controller
  Stage 4-5: Adaptive Modality Repair & Recovery
  Stage 6: Adaptive Cross-Attention Fusion
  Stage 7: Multimodal Transformer (Context Modeling)
  Stage 8: Emotion Classification
  Stage 9: Emotion-Cause Reasoning
  Stage 10: Explainability Module
"""

import torch
import torch.nn as nn

from src.encoders import MiniLMTextEncoder, AudioCNNEncoder, LightweightVideoEncoder
from src.stages.reliability_recovery import (
    ModalityQualityReliabilityEstimator,
    HybridStrategyController,
    SoftPromptRecovery,
    SimpleDiffusionRecovery,
)
from src.stages.fusion_context import AdaptiveCrossAttentionNetwork, MultimodalTransformer
from src.stages.reasoning_explainability import EmotionCauseReasoningHead, ExplainabilityModule


class LEXAFramework(nn.Module):
    """Complete LEXA architecture with all 11 stages."""

    def __init__(self, num_classes: int, text_dim: int = 384, audio_dim: int = 128, video_dim: int = 128):
        super().__init__()

        # Stage 1: Lightweight Encoders
        self.text_encoder = MiniLMTextEncoder()
        self.audio_encoder = AudioCNNEncoder(hidden_dim=audio_dim)
        self.video_encoder = LightweightVideoEncoder(hidden_dim=video_dim)

        self.embedding_dim = audio_dim
        self.text_projector = nn.Linear(text_dim, audio_dim)
        self.video_projector = nn.Linear(video_dim, audio_dim)

        # Stage 2: Modality Quality and Reliability Estimator
        self.mqre = ModalityQualityReliabilityEstimator(text_dim=audio_dim, audio_dim=audio_dim, video_dim=audio_dim)

        # Stage 3: Hybrid Strategy Controller
        self.strategy_controller = HybridStrategyController(tau_high=0.7, tau_low=0.3)

        # Stage 4: SoftPrompt Recovery
        self.softprompt_recovery = SoftPromptRecovery(embedding_dim=audio_dim)

        # Stage 5: Diffusion-based Recovery
        self.diffusion_recovery = SimpleDiffusionRecovery(embedding_dim=audio_dim, num_steps=5)

        # Stage 6: Adaptive Cross-Attention Network
        self.fusion_network = AdaptiveCrossAttentionNetwork(embedding_dim=audio_dim, num_heads=4)

        # Stage 7: Multimodal Transformer
        self.context_transformer = MultimodalTransformer(embedding_dim=audio_dim, num_layers=2, num_heads=4)

        # Stage 8: Emotion Classification Head
        self.emotion_classifier = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        # Stage 9: Emotion-Cause Reasoning Head
        self.cause_reasoning = EmotionCauseReasoningHead(embedding_dim=audio_dim)

        # Stage 10: Explainability Module
        self.explainability = ExplainabilityModule(num_emotions=num_classes, embedding_dim=audio_dim)

        self.num_classes = num_classes

    def forward(self, texts: list, audio: torch.Tensor, video: torch.Tensor) -> dict:
        # Stage 1: Feature Encoding
        text_embed = self.text_encoder(texts)
        text_embed = self.text_projector(text_embed)
        audio_embed = self.audio_encoder(audio)
        video_embed = self.video_encoder(video) if video is not None else torch.zeros_like(audio_embed)

        # Stage 2: Modality Quality and Reliability Estimation
        reliability_scores = self.mqre(text_embed, audio_embed, video_embed)

        # Stage 3: Hybrid Strategy Controller
        strategies = self.strategy_controller(reliability_scores)

        # Stage 4-5: Adaptive Modality Repair and Recovery
        text_embed_repaired = self._apply_recovery_strategy(text_embed, "text", strategies["text"], audio_embed, video_embed)
        audio_embed_repaired = self._apply_recovery_strategy(audio_embed, "audio", strategies["audio"], text_embed, video_embed)
        video_embed_repaired = self._apply_recovery_strategy(video_embed, "video", strategies["video"], text_embed, audio_embed)

        # Stage 6: Adaptive Cross-Attention Fusion
        fused_embed = self.fusion_network(text_embed_repaired, audio_embed_repaired, video_embed_repaired, reliability_scores)

        # Stage 7: Context Modeling with Transformer
        context_embed = self.context_transformer(fused_embed.unsqueeze(1)).squeeze(1)

        # Stage 8: Emotion Classification
        emotion_logits = self.emotion_classifier(context_embed)

        # Stage 9: Emotion-Cause Reasoning
        cause_data = self.cause_reasoning(context_embed.unsqueeze(1))

        # Stage 10: Explainability
        explainability_output = self.explainability(emotion_logits, context_embed, reliability_scores, cause_data)

        return {
            "emotion_logits": emotion_logits,
            "emotion_pred": explainability_output["predictions"],
            "confidence": explainability_output["confidence"],
            "cause_data": cause_data,
            "reliability_scores": reliability_scores,
            "explanations": explainability_output["explanations"],
        }

    def _apply_recovery_strategy(
        self,
        embed: torch.Tensor,
        modality: str,
        strategy: torch.Tensor,
        *available_embeds: torch.Tensor,
    ) -> torch.Tensor:
        repaired = []
        for index in range(embed.size(0)):
            code = int(strategy[index].item())
            sample = embed[index : index + 1]
            if code == 0:
                repaired.append(sample)
            elif code == 1:
                repaired.append(self.softprompt_recovery(sample, modality))
            else:
                context_sources = [source[index : index + 1] for source in available_embeds]
                context = torch.cat(context_sources, dim=0)
                repaired.append(self.diffusion_recovery(context, modality, 1))
        return torch.cat(repaired, dim=0)
