"""
eas_physics.py - Model Fisika dan Arsitektur PINN untuk UCI 270:
  1. Filter IIR EMA orde-1 (Bagian 4.4 & B.1)
  2. Decoder fisika hukum pangkat + kompensasi drift halus (Bagian 4.4 & B.2)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ema_tau(alpha: float, ts: float = 0.01) -> float:
    """Konstanta waktu ekuivalen filter IIR EMA: tau = -Ts / ln(1 - alpha)."""
    return float(-ts / np.log(1.0 - alpha))


def ema_iir_filter(r: np.ndarray, alpha: float) -> np.ndarray:
    """
    Implementasi mandiri filter IIR EMA orde-1 terhadap selisih resistansi:
        e[k] = (1 - alpha) * e[k-1] + alpha * (r[k] - r[k-1]), e[0] = 0.
    """
    r = np.asarray(r, dtype=np.float64)
    e = np.zeros_like(r, dtype=np.float64)
    one_minus_a = 1.0 - alpha
    for k in range(1, r.shape[0]):
        e[k] = one_minus_a * e[k - 1] + alpha * (r[k] - r[k - 1])
    return e


class PowerLawDriftPINN(nn.Module):
    """
    Regresi ln(c) per gas dengan decoder fisika hukum pangkat dan offset drift halus:
        ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat)

    - Batch 1 bertindak sebagai acuan: delta_s(1) == 0.
    - Parameter beta_s diparameterisasi positif via softplus (hukum pangkat MOX).
    - Ketika physics_enabled=False (baseline data-saja), delta_s(b) dibekukan 0
      dan pelatihan hanya meminimalkan rugi data pada batch 1-2.
    """

    def __init__(
        self,
        n_sensors: int = 16,
        n_batches: int = 10,
        hidden_dim: int = 64,
        in_mean: np.ndarray | None = None,
        in_std: np.ndarray | None = None,
        init_alpha: np.ndarray | None = None,
        init_beta: np.ndarray | None = None,
    ):
        super().__init__()
        self.n_sensors = n_sensors
        self.n_batches = n_batches

        # Statistik normalisasi dari data latih batch 1-2 saja (tanpa kebocoran uji)
        if in_mean is None:
            in_mean = np.zeros(n_sensors, dtype=np.float32)
        if in_std is None:
            in_std = np.ones(n_sensors, dtype=np.float32)
        self.register_buffer("in_mean", torch.tensor(in_mean, dtype=torch.float32))
        self.register_buffer("in_std", torch.tensor(np.maximum(in_std, 1e-4), dtype=torch.float32))

        # Encoder regresi ln(c_hat) dari log-respons terkoreksi drift
        self.encoder = nn.Sequential(
            nn.Linear(n_sensors, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # Parameter fisika decoder: alpha_s dan beta_s > 0
        if init_alpha is None:
            init_alpha = np.full(n_sensors, 6.0, dtype=np.float32)
        if init_beta is None:
            init_beta = np.full(n_sensors, 0.5, dtype=np.float32)
        init_beta_clipped = np.clip(init_beta, 0.05, 5.0)
        # Invers softplus: log(exp(b) - 1)
        raw_beta_init = np.log(np.expm1(init_beta_clipped)).astype(np.float32)

        self.alpha_s = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32))
        self.raw_beta_s = nn.Parameter(torch.tensor(raw_beta_init, dtype=torch.float32))

        # Offset drift delta_s(b) untuk batch 2..10; batch 1 dipatok nol (acuan)
        self.delta_rest = nn.Parameter(torch.zeros(n_batches - 1, n_sensors, dtype=torch.float32))

    @property
    def beta_s(self) -> torch.Tensor:
        return F.softplus(self.raw_beta_s) + 1e-3

    def get_delta_table(self) -> torch.Tensor:
        """Mengembalikan matriks drift ukuran (n_batches, n_sensors) dengan baris 0 = 0."""
        zero_b1 = torch.zeros(1, self.n_sensors, device=self.delta_rest.device, dtype=self.delta_rest.dtype)
        return torch.cat([zero_b1, self.delta_rest], dim=0)

    def forward(
        self,
        log_dr: torch.Tensor,
        batch_idx0: torch.Tensor,
        use_drift_correction: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            log_dr: (N, 16) logaritma Delta R terukur
            batch_idx0: (N,) indeks batch berbasis 0 (0..9)
            use_drift_correction: jika True, kurangi delta_s(b) sebelum encoder

        Returns:
            log_c_hat: (N,) prediksi ln(c)
            log_dr_hat: (N, 16) rekonstruksi decoder fisika ln(Delta R_s)
            delta_batch: (N, 16) offset drift per sampel
        """
        delta_table = self.get_delta_table()  # (10, 16)
        delta_batch = delta_table[batch_idx0]  # (N, 16)

        if use_drift_correction:
            z = log_dr - delta_batch
        else:
            z = log_dr

        z_norm = (z - self.in_mean) / self.in_std
        log_c_hat = self.encoder(z_norm).squeeze(-1)  # (N,)

        # Decoder fisika: ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat)
        log_dr_hat = (
            self.alpha_s.unsqueeze(0)
            + delta_batch
            + self.beta_s.unsqueeze(0) * log_c_hat.unsqueeze(-1)
        )
        return log_c_hat, log_dr_hat, delta_batch

    def smoothness_loss(self) -> torch.Tensor:
        """Regularisasi kehalusan offset drift antar-batch berurutan."""
        delta_table = self.get_delta_table()  # (10, 16)
        diffs = delta_table[1:] - delta_table[:-1]  # (9, 16)
        return torch.mean(diffs ** 2)
