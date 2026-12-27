"""OrderPulseNet: Multi-input, multi-task PyTorch neural network."""

import torch
import torch.nn as nn

FIXED_EMB_DIMS: dict[str, int] = {
    "restaurant_id": 24,
    "zone_id": 12,
    "rider_id": 16,
}


def embedding_dim_for(col: str, vocab_size: int) -> int:
    """Return PRD-specified embedding dimension for a categorical column."""
    if col in FIXED_EMB_DIMS:
        return FIXED_EMB_DIMS[col]
    return min(50, max(2, (vocab_size + 1) // 2))


class OrderPulseNet(nn.Module):
    """Multi-input, multi-task network predicting delay_min and sla_breach_logit."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        num_dense: int,
        text_emb_dim: int = 384,
        text_proj_dim: int = 32,
        use_text: bool = True,
        use_entities: bool = True,
    ) -> None:
        super().__init__()
        self.use_text = use_text
        self.use_entities = use_entities

        self.embeddings = nn.ModuleDict()
        emb_total_dim = 0
        if self.use_entities:
            for col, vsize in vocab_sizes.items():
                edim = embedding_dim_for(col, vsize)
                self.embeddings[col] = nn.Embedding(num_embeddings=vsize, embedding_dim=edim, padding_idx=0)
                emb_total_dim += edim

        self.dense_bn = nn.BatchNorm1d(num_dense)
        self.text_proj = nn.Linear(text_emb_dim, text_proj_dim) if self.use_text else None
        text_out_dim = text_proj_dim if self.use_text else 0

        concat_dim = emb_total_dim + num_dense + text_out_dim
        self.trunk = nn.Sequential(
            nn.Linear(concat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.head_reg = nn.Linear(128, 1)
        self.head_cls = nn.Linear(128, 1)

    def forward(
        self,
        cats: dict[str, torch.Tensor],
        dense: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(delay_pred, breach_logit)``."""
        parts: list[torch.Tensor] = []
        if self.use_entities:
            for col, emb_layer in self.embeddings.items():
                parts.append(emb_layer(cats[col]))

        parts.append(self.dense_bn(dense))

        if self.use_text and self.text_proj is not None:
            parts.append(self.text_proj(text_emb))

        x = torch.cat(parts, dim=1)
        h = self.trunk(x)
        delay_pred = self.head_reg(h).squeeze(-1)
        breach_logit = self.head_cls(h).squeeze(-1)
        return delay_pred, breach_logit
