# Python 3.10+ | PyTorch >= 2.1
import torch
import torch.nn as nn


class AgroLSTM(nn.Module):
    """
    Red recurrente LSTM diseñada para capturar la memoria fenológica e hídrica
    estacional (12 meses) de parcelas en Guárico y Portuguesa y extraer una
    representación latente de dinámica climática + el IFA futuro esperado.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 24),
            nn.GELU(),
            nn.Linear(24, 1),
            nn.Sigmoid(),
        )

    def encode(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Devuelve el vector latente del último paso temporal (B, hidden_dim)."""
        out, _ = self.lstm(x_seq)
        return self.layer_norm(out[:, -1, :])

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        latent = self.encode(x_seq)
        return self.head(latent)


class HybridFertilityMLP(nn.Module):
    """
    Perceptrón Multicapa Híbrido que fusiona:
    - Variables geoespaciales y edafoclimáticas instantáneas (input_dim)
    - Embedding temporal extraído por AgroLSTM (latent_dim)
    Produce simultáneamente:
    1. Regresión continua del Índice de Fertilidad Agronómica (IFA in [0, 1])
    2. Logits de clasificación en 4 clases de aptitud de siembra.
    """

    def __init__(
        self,
        spatial_dim: int,
        latent_dim: int = 48,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        total_in = spatial_dim + latent_dim
        self.backbone = nn.Sequential(
            nn.Linear(total_in, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.SiLU(),
        )
        self.ifa_regressor = nn.Sequential(
            nn.Linear(48, 1),
            nn.Sigmoid(),
        )
        self.aptitude_classifier = nn.Linear(48, num_classes)

    def forward(
        self, x_spatial: torch.Tensor, z_temporal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = torch.cat([x_spatial, z_temporal], dim=-1)
        h = self.backbone(fused)
        ifa_pred = self.ifa_regressor(h)
        class_logits = self.aptitude_classifier(h)
        return ifa_pred, class_logits