import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel


class RawByteEncoder(nn.Module):
    """Multi-scale + dilated raw UTF-8 Byte-CNN with masked attention pooling."""

    def __init__(self, vocab_size: int = 258, emb_dim: int = 64, filters: int = 64, out_dim: int = 256):
        super().__init__()
        self.pad_id = 256
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=self.pad_id)
        self.emb_drop = nn.Dropout1d(0.1)

        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, filters, kernel_size=3, padding="same"),
            nn.Conv1d(emb_dim, filters, kernel_size=5, padding="same"),
            nn.Conv1d(emb_dim, filters, kernel_size=7, padding="same"),
            nn.Conv1d(emb_dim, filters, kernel_size=9, padding="same"),
            nn.Conv1d(emb_dim, filters, kernel_size=5, dilation=2, padding="same"),
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(filters) for _ in self.convs])

        concat_dim = filters * len(self.convs)
        self.attn_fc = nn.Linear(concat_dim, 128)
        self.attn_v = nn.Linear(128, 1, bias=False)
        self.proj = nn.Sequential(
            nn.Linear(concat_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, byte_ids: torch.Tensor, byte_mask: torch.Tensor) -> torch.Tensor:
        x = self.emb_drop(self.embedding(byte_ids).transpose(1, 2))
        feats = [F.gelu(bn(conv(x))) for conv, bn in zip(self.convs, self.bns)]
        c = torch.cat(feats, dim=1).transpose(1, 2)

        scores = self.attn_v(torch.tanh(self.attn_fc(c))).squeeze(-1)
        scores = scores.masked_fill(byte_mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return self.proj(torch.sum(c * weights, dim=1))


class RawGuardBT(nn.Module):
    """Normalizer-free dual-branch architecture: Raw Byte-CNN + ByT5-Encoder + Adaptive Gated Fusion."""

    def __init__(
        self,
        byt5_name: str = "google/byt5-small",
        fusion_dim: int = 256,
        modality_dropout: float = 0.15,
    ):
        super().__init__()
        self.modality_dropout = modality_dropout
        self.byte_branch = RawByteEncoder(out_dim=fusion_dim)

        self.ctx_encoder = T5EncoderModel.from_pretrained(byt5_name)
        ctx_hidden = self.ctx_encoder.config.d_model
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_hidden, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )

        self.gate_layer = nn.Linear(fusion_dim * 3, fusion_dim)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def _apply_modality_dropout(self, h_byte: torch.Tensor, h_ctx: torch.Tensor):
        if not self.training or self.modality_dropout <= 0.0:
            return h_byte, h_ctx
        r = torch.rand(h_byte.size(0), 1, device=h_byte.device)
        keep_byte = (r >= self.modality_dropout).float()
        keep_ctx = ((r < self.modality_dropout) | (r >= 2 * self.modality_dropout)).float()
        return h_byte * keep_byte, h_ctx * keep_ctx

    def forward(
        self,
        byte_ids: torch.Tensor,
        byte_mask: torch.Tensor,
        byt5_input_ids: torch.Tensor,
        byt5_attention_mask: torch.Tensor,
    ):
        h_byte = self.byte_branch(byte_ids, byte_mask)

        enc_out = self.ctx_encoder(
            input_ids=byt5_input_ids,
            attention_mask=byt5_attention_mask,
        ).last_hidden_state
        mask_f = byt5_attention_mask.unsqueeze(-1).float()
        mean_enc = (enc_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-6)
        h_ctx = self.ctx_proj(mean_enc)

        h_byte_d, h_ctx_d = self._apply_modality_dropout(h_byte, h_ctx)
        gate_input = torch.cat([h_byte_d, h_ctx_d, h_byte_d * h_ctx_d], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_input))
        h_fused = gate * h_byte_d + (1.0 - gate) * h_ctx_d

        logits = self.classifier(h_fused).squeeze(-1)
        return logits, gate.mean(dim=-1)


class SmoothedBinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, label_smoothing: float = 0.05):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.eps = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        smooth_targets = targets * (1.0 - self.eps) + 0.5 * self.eps

        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)

        bce = F.binary_cross_entropy_with_logits(logits, smooth_targets, reduction="none")
        return (alpha_t * ((1.0 - p_t) ** self.gamma) * bce).mean()
