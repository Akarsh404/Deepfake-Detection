"""
AVFFNet — Audio-Visual Feature Fusion network for deepfake detection.

Architecture matching the trained fusion_best.safetensors checkpoint:

    Visual path:  [B, T_v, 768]  →  vproj (LayerNorm -> Dropout -> Linear(768, 256)) + vpos  →  venc (TransformerEncoder)
    Audio  path:  [B, T_a, 768]  →  aproj (LayerNorm -> Dropout -> Linear(768, 256)) + apos  →  aenc (TransformerEncoder)
    Cross-attn:   a2v (video queries attend to audio), v2a (audio queries attend to video)
    Norms:        nv(hv + cv), na(ha + ca)
    Head:         concat(mean(v'), mean(a'))  →  LayerNorm(512) -> Dropout -> Linear(512, 256) -> GELU -> Dropout -> Linear(256, 1)

Where:
    T_v = 16  (visual tokens / sampled frames)
    T_a = 50  (audio tokens / pooled wav2vec2 steps)
    d_model = 256
    heads = 4
    dim_feedforward = 512
    num_encoder_layers = 1
    norm_first = True
"""

import torch
import torch.nn as nn


class AVFFNet(nn.Module):
    """
    Audio-Visual Feature Fusion network.

    Takes pre-extracted visual and audio features (both [B, T, 768])
    and produces a single logit indicating fake probability (after sigmoid).
    """

    def __init__(
        self,
        dv: int = 768,
        da: int = 768,
        mode: str = "fusion",
        d: int = 256,
        heads: int = 4,
        p: float = 0.3,
        tv: int = 16,
        ta: int = 50,
        mod_drop: float = 0.15,
    ):
        super().__init__()
        self.mode = mode
        self.mod_drop = mod_drop

        # ── Projection layers ────────────────────────────────────
        self.vproj = nn.Sequential(
            nn.LayerNorm(dv),
            nn.Dropout(p),
            nn.Linear(dv, d),
        )
        self.aproj = nn.Sequential(
            nn.LayerNorm(da),
            nn.Dropout(p),
            nn.Linear(da, d),
        )

        # ── Learnable positional encodings ───────────────────────
        self.vpos = nn.Parameter(torch.zeros(1, tv, d))
        self.apos = nn.Parameter(torch.zeros(1, ta, d))

        # ── Self-attention encoders (Pre-LN) ─────────────────────
        enc = lambda: nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=heads,
                dim_feedforward=d * 2,
                dropout=p,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.venc = enc()
        self.aenc = enc()

        # ── Cross-attention ──────────────────────────────────────
        self.a2v = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)  # video queries attend to audio
        self.v2a = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)  # audio queries attend to video

        # ── Post-cross-attention LayerNorms ──────────────────────
        self.nv = nn.LayerNorm(d)
        self.na = nn.LayerNorm(d)

        # ── Classification head ──────────────────────────────────
        n = 2 if mode == "fusion" else 1
        self.head = nn.Sequential(
            nn.LayerNorm(d * n),
            nn.Dropout(p),
            nn.Linear(d * n, d),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(d, 1),
        )

    def forward(
        self,
        v_feats: torch.Tensor,
        a_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through the fusion network.

        Args:
            v_feats: [B, T_v, 768] visual feature sequence
            a_feats: [B, T_a, 768] audio feature sequence

        Returns:
            logits: [B] or [B, 1] raw logit (apply sigmoid for probability)
        """
        if self.mode in ("video", "fusion"):
            hv = self.venc(self.vproj(v_feats) + self.vpos)
        if self.mode in ("audio", "fusion"):
            ha = self.aenc(self.aproj(a_feats) + self.apos)

        if self.mode == "video":
            z = hv.mean(1)
        elif self.mode == "audio":
            z = ha.mean(1)
        else:
            cv, _ = self.a2v(hv, ha, ha)
            ca, _ = self.v2a(ha, hv, hv)
            zv = self.nv(hv + cv).mean(1)
            za = self.na(ha + ca).mean(1)

            if self.training and self.mod_drop > 0:
                r = torch.rand(zv.size(0), 1, device=zv.device)
                zv = zv * (r > self.mod_drop).float()
                za = za * ((r < self.mod_drop) | (r > 2 * self.mod_drop)).float()

            z = torch.cat([zv, za], dim=-1)

        return self.head(z).squeeze(-1)


# Alias for backward compatibility
FusionNet = AVFFNet
