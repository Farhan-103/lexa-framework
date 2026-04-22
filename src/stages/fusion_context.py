import torch
import torch.nn as nn


class AdaptiveCrossAttentionNetwork(nn.Module):
    """Stage 6: Multimodal fusion with cross-attention and reliability-aware gating."""

    def __init__(self, embedding_dim: int = 128, num_heads: int = 4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        self.text_query = nn.Linear(embedding_dim, embedding_dim)
        self.audio_key = nn.Linear(embedding_dim, embedding_dim)
        self.audio_value = nn.Linear(embedding_dim, embedding_dim)

        self.audio_query = nn.Linear(embedding_dim, embedding_dim)
        self.video_key = nn.Linear(embedding_dim, embedding_dim)
        self.video_value = nn.Linear(embedding_dim, embedding_dim)

        self.text_key = nn.Linear(embedding_dim, embedding_dim)
        self.text_value = nn.Linear(embedding_dim, embedding_dim)

        self.gating = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim),
            nn.Sigmoid(),
        )
        self.fusion_projection = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(
        self,
        text_embed: torch.Tensor,
        audio_embed: torch.Tensor,
        video_embed: torch.Tensor,
        reliability_scores: dict,
    ) -> torch.Tensor:
        """Fuse three modalities with batched attention and reliability weighting."""
        text_r = reliability_scores["text_reliability"].unsqueeze(-1)
        audio_r = reliability_scores["audio_reliability"].unsqueeze(-1)
        video_r = reliability_scores["video_reliability"].unsqueeze(-1)

        modality_stack = torch.stack(
            [self.text_query(text_embed), self.audio_query(audio_embed), self.video_key(video_embed)],
            dim=1,
        )
        reliability_stack = torch.stack([text_r, audio_r, video_r], dim=1)
        reliability_norm = reliability_stack / (reliability_stack.sum(dim=1, keepdim=True) + 1e-8)

        query = (modality_stack * reliability_norm).sum(dim=1, keepdim=True)
        scores = torch.matmul(query, modality_stack.transpose(-2, -1)) / (self.embedding_dim ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, modality_stack).squeeze(1)

        weighted_mean = (text_embed * text_r + audio_embed * audio_r + video_embed * video_r) / (
            text_r + audio_r + video_r + 1e-8
        )
        gating_input = torch.cat([text_embed * text_r, audio_embed * audio_r, video_embed * video_r], dim=-1)
        gate = self.gating(gating_input)
        fused = self.fusion_projection(torch.cat([attended, weighted_mean], dim=-1))
        return gate * fused + (1 - gate) * weighted_mean


class MultimodalTransformer(nn.Module):
    """Stage 7: Contextual modeling with multimodal transformer."""

    def __init__(self, embedding_dim: int = 128, num_layers: int = 2, num_heads: int = 4):
        super().__init__()
        self.embedding_dim = embedding_dim

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=256,
            dropout=0.2,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.positional_encoding = nn.Parameter(torch.randn(1, 100, embedding_dim))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """Process sequence of utterance embeddings through transformer."""
        seq_len = sequence.size(1)
        pos_enc = self.positional_encoding[:, :seq_len, :]
        context_aware = self.transformer(sequence + pos_enc)
        return context_aware
