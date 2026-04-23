import torch
import torch.nn as nn


class EmotionCauseReasoningHead(nn.Module):
    """Stage 9: Identify emotion-causing utterances via pairwise scoring."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.score_network = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, context_embeds: torch.Tensor) -> dict:
        """Compute pairwise scores and identify causes."""
        batch_size, seq_len, embedding_dim = context_embeds.size()
        scores = []

        for i in range(seq_len):
            current = context_embeds[:, i, :].unsqueeze(1)
            for j in range(i):
                past = context_embeds[:, j, :].unsqueeze(1)
                pair = torch.cat([current, past], dim=-1)
                score = self.score_network(pair)
                scores.append(score.squeeze(-1))

        if scores:
            all_scores = torch.stack(scores, dim=-1)
            cause_indices = torch.argsort(all_scores, dim=-1, descending=True)[:, :3]
        else:
            cause_indices = torch.zeros(batch_size, 1, dtype=torch.long, device=context_embeds.device)

        return {
            "cause_indices": cause_indices,
            "cause_scores": all_scores if scores else torch.zeros(batch_size, 1, device=context_embeds.device),
        }


class ExplainabilityModule(nn.Module):
    """Stage 10: Generate human-interpretable explanations."""

    def __init__(self, num_emotions: int = 4, embedding_dim: int = 128):
        super().__init__()
        self.num_emotions = num_emotions
        self.emotion_names = ["ang", "hap", "neu", "sad", "exc", "fru"]

        self.attention_analyzer = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.explanation_generator = nn.Sequential(
            nn.Linear(embedding_dim + num_emotions + 1, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        )

    def forward(
        self,
        logits: torch.Tensor,
        context_embed: torch.Tensor,
        reliability_scores: dict,
        cause_data: dict,
    ) -> dict:
        """Generate comprehensive explanation."""
        pred_emotion_idx = torch.argmax(logits, dim=-1)
        pred_confidence = torch.softmax(logits, dim=-1).max(dim=-1).values

        attention_weights = torch.softmax(self.attention_analyzer(context_embed), dim=-1)

        reliability_score = (
            reliability_scores["text_reliability"]
            + reliability_scores["audio_reliability"]
            + reliability_scores["video_reliability"]
        ) / 3.0

        explanation_input = torch.cat(
            [context_embed, logits, reliability_score.unsqueeze(-1)],
            dim=-1,
        )
        explanation_embedding = self.explanation_generator(explanation_input)

        explanations = []
        for i, idx in enumerate(pred_emotion_idx):
            emotion_name = self.emotion_names[idx.item()] if idx.item() < len(self.emotion_names) else "unknown"
            confidence_str = f"{pred_confidence[i].item():.2%}"
            cause_str = (
                f"Caused by previous utterance (score: {cause_data['cause_scores'][i, 0].item():.3f})"
                if cause_data["cause_scores"].numel() > 0
                else "No clear cause"
            )
            explanations.append(f"Emotion: {emotion_name} | Confidence: {confidence_str} | {cause_str}")

        return {
            "predictions": pred_emotion_idx,
            "confidence": pred_confidence,
            "attention_weights": attention_weights,
            "reliability_scores": reliability_score,
            "explanations": explanations,
            "explanation_embeddings": explanation_embedding,
        }
