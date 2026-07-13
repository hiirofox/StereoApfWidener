from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import nn


# ============================================================
# Global configuration
# ============================================================



# ============================================================
# Basic utilities
# ============================================================


def next_power_of_two(value: int) -> int:
    if value <= 0:
        raise ValueError("value must be positive")
    return 1 << (value - 1).bit_length()


def inverse_sigmoid(value: float) -> float:
    value = min(max(value, 1.0e-6), 1.0 - 1.0e-6)
    return math.log(value / (1.0 - value))


REFLECTION_COEFFICIENT_LIMIT = 0.975
REFLECTION_COEFFICIENT_MINVAL = 0.1
def reflection_coefficients(
    x: torch.Tensor,
) -> torch.Tensor:
    magnitude = (
        REFLECTION_COEFFICIENT_MINVAL
        + (
            REFLECTION_COEFFICIENT_LIMIT
            - REFLECTION_COEFFICIENT_MINVAL
        )
        * torch.tanh(torch.abs(x))
    )

    return torch.where(
        x >= 0.0,
        magnitude,
        -magnitude,
    )


def inverse_reflection_coefficients(
    k: torch.Tensor,
) -> torch.Tensor:
    magnitude = torch.abs(k)

    normalized = (
        magnitude - REFLECTION_COEFFICIENT_MINVAL
    ) / (
        REFLECTION_COEFFICIENT_LIMIT
        - REFLECTION_COEFFICIENT_MINVAL
    )

    normalized = torch.clamp(
        normalized,
        min=1.0e-8,
        max=1.0 - 1.0e-8,
    )

    x_magnitude = torch.atanh(normalized)

    return torch.where(
        k >= 0.0,
        x_magnitude,
        -x_magnitude,
    )


def build_band_mask(
    fft_length: int,
    sample_rate: float,
    low_hz: float,
    high_hz: float,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    if fft_length <= 0:
        raise ValueError("fft_length must be positive")
    if sample_rate <= 0.0:
        raise ValueError("sample_rate must be positive")
    if not 0.0 <= low_hz < high_hz <= sample_rate * 0.5:
        raise ValueError("invalid frequency band")

    frequencies = torch.fft.rfftfreq(
        fft_length,
        d=1.0 / sample_rate,
        dtype=dtype,
        device=device,
    )

    return (
        (frequencies >= low_hz)
        & (frequencies <= high_hz)
    ).to(dtype=dtype)


def correlation_concentration_loss(
    correlation: torch.Tensor,
    epsilon: float = 1.0e-24,
) -> torch.Tensor:
    """
    Renyi-2 concentration of correlation energy.

        loss = sum(r^4) / sum(r^2)^2

    Supports shape [..., num_lags].
    """
    power = correlation.square()
    total_power = torch.sum(power, dim=-1)
    return torch.sum(power.square(), dim=-1) / (
        total_power.square() + epsilon
    )



def group_delay_from_frequency_response(
    H: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """
    Compute group delay in samples from adjacent frequency bins.

        tau_g(w) = -d phi(w) / d w

    H may have shape [..., num_bins].
    The returned shape is [..., num_bins - 1].

    The phase increment is obtained from:
        angle(H[k+1] * conj(H[k]))

    This avoids an explicit phase unwrap and is differentiable almost
    everywhere. fft_length should be large enough that the phase change
    between adjacent bins remains below pi.
    """
    if H.ndim < 1:
        raise ValueError("H must have at least one dimension")
    if omega.ndim != 1:
        raise ValueError("omega must be rank-1")
    if H.shape[-1] != omega.numel():
        raise ValueError("H and omega have incompatible lengths")
    if omega.numel() < 2:
        raise ValueError("at least two frequency bins are required")

    delta_omega = omega[1:] - omega[:-1]
    phase_increment = torch.angle(
        H[..., 1:] * torch.conj(H[..., :-1])
    )

    return -phase_increment / delta_omega


def group_delay_peak_loss(
    H: torch.Tensor,
    omega: torch.Tensor,
    peak_temperature: float = 8.0,
    epsilon: float = 1.0e-12,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Penalize the maximum group-delay peak relative to the mean.

    For every channel:

        relative_excess = (smooth_peak - mean) / mean
        channel_loss = relative_excess^2

    The returned loss is averaged across the channel dimension. If H has
    shape [batch, channels, bins], the loss shape is [batch]. If H has
    shape [channels, bins], the loss is scalar.

    Returns:
        loss
        mean_group_delay
        exact_peak_group_delay
        smooth_peak_group_delay
    """
    if peak_temperature <= 0.0:
        raise ValueError("peak_temperature must be positive")

    group_delay = group_delay_from_frequency_response(H, omega)

    mean_group_delay = torch.mean(group_delay, dim=-1)
    exact_peak_group_delay = torch.amax(group_delay, dim=-1)

    weights = torch.softmax(
        group_delay / peak_temperature,
        dim=-1,
    )
    smooth_peak_group_delay = torch.sum(
        weights * group_delay,
        dim=-1,
    )

    relative_excess = torch.relu(
        (
            smooth_peak_group_delay
            - mean_group_delay
        )
        / (
            torch.abs(mean_group_delay)
            + epsilon
        )
    )

    per_channel_loss = relative_excess.square()

    if per_channel_loss.ndim == 0:
        loss = per_channel_loss
    else:
        # The final leading dimension before frequency is treated as channel.
        loss = torch.mean(per_channel_loss, dim=-1)

    return (
        loss,
        mean_group_delay,
        exact_peak_group_delay,
        smooth_peak_group_delay,
    )


# ============================================================
# Frequency-domain nested allpass
# ============================================================


def nested_allpass_frequency_response_batch(
    k: torch.Tensor,
    m: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """
    Evaluate the nested allpass response.

    Inputs:
        k: [batch, n] or [n]
        m: [batch, n] or [n], may be continuous
        omega: [num_bins]

    Output:
        H: [batch, num_bins]
    """
    if k.ndim == 1:
        k = k.unsqueeze(0)
    if m.ndim == 1:
        m = m.unsqueeze(0)

    if k.ndim != 2 or m.ndim != 2:
        raise ValueError("k and m must be rank-1 or rank-2 tensors")
    if k.shape != m.shape:
        raise ValueError("k and m must have the same shape")

    batch_size, n = k.shape
    complex_dtype = (
        torch.complex128
        if k.dtype == torch.float64
        else torch.complex64
    )

    H = torch.ones(
        (batch_size, omega.numel()),
        dtype=complex_dtype,
        device=k.device,
    )

    omega_row = omega.unsqueeze(0)
    k_complex = k.to(dtype=complex_dtype)

    for layer in range(n):
        delay = torch.exp(
            -1j * m[:, layer : layer + 1] * omega_row
        ).to(dtype=complex_dtype)

        delayed_H = H * delay
        ki = k_complex[:, layer : layer + 1]

        H = (ki + delayed_H) / (1.0 + ki * delayed_H)

    return H


def band_limited_correlation_batch(
    H1: torch.Tensor,
    H2: torch.Tensor,
    band_mask: torch.Tensor,
    fft_length: int,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Circular band-limited correlation on the frequency grid.

    Inputs H1/H2 are [batch, rfft_bins].
    Output is fftshifted [batch, fft_length].
    """
    if H1.shape != H2.shape:
        raise ValueError("H1 and H2 must have the same shape")

    mask_complex = band_mask.to(dtype=H1.dtype).unsqueeze(0)
    cross_spectrum = H1 * torch.conj(H2) * mask_complex

    correlation = torch.fft.irfft(
        cross_spectrum,
        n=fft_length,
        dim=-1,
    )
    correlation = torch.fft.fftshift(correlation, dim=-1)

    if normalize:
        # Both filters are allpass, so the band-limited autocorrelation
        # at zero lag is determined only by the mask.
        band_energy = torch.fft.irfft(
            band_mask,
            n=fft_length,
        )[0]
        correlation = correlation / torch.clamp(
            band_energy,
            min=1.0e-24,
        )

    return correlation


# ============================================================
# Continuous-m model
# ============================================================


class ContinuousDelayAllpassPair(nn.Module):
    def __init__(
        self,
        n: int,
        max_total_delay: int,
        fft_length: int,
        sample_rate: float,
        low_hz: float,
        high_hz: float,
        group_delay_loss_weight: float = 1.0e-3,
        group_delay_peak_temperature: float = 8.0,
        initial_m1: Sequence[float] | None = None,
        initial_m2: Sequence[float] | None = None,
        min_delay_per_layer: float = 1.0,
        initialization_scale_k: float = 0.2,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()

        if n <= 0:
            raise ValueError("n must be positive")
        if max_total_delay <= n * min_delay_per_layer:
            raise ValueError(
                "max_total_delay must exceed n * min_delay_per_layer"
            )
        if fft_length <= 0 or fft_length & (fft_length - 1):
            raise ValueError("fft_length must be a power of two")

        self.n = int(n)
        self.max_total_delay = float(max_total_delay)
        self.min_delay_per_layer = float(min_delay_per_layer)
        self.min_total_delay = self.n * self.min_delay_per_layer
        self.fft_length = int(fft_length)
        self.sample_rate = float(sample_rate)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.group_delay_loss_weight = float(
            group_delay_loss_weight
        )
        self.group_delay_peak_temperature = float(
            group_delay_peak_temperature
        )

        if self.group_delay_loss_weight < 0.0:
            raise ValueError(
                "group_delay_loss_weight cannot be negative"
            )
        if self.group_delay_peak_temperature <= 0.0:
            raise ValueError(
                "group_delay_peak_temperature must be positive"
            )

        frequencies = torch.fft.rfftfreq(
            self.fft_length,
            d=1.0 / self.sample_rate,
            dtype=dtype,
            device=device,
        )
        omega = 2.0 * torch.pi * frequencies / self.sample_rate
        band_mask = build_band_mask(
            fft_length=self.fft_length,
            sample_rate=self.sample_rate,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
            dtype=dtype,
            device=device,
        )

        self.register_buffer("omega", omega)
        self.register_buffer("band_mask", band_mask)

        self.x1 = nn.Parameter(
            initialization_scale_k
            * torch.randn(self.n, dtype=dtype, device=device)
        )
        self.x2 = nn.Parameter(
            initialization_scale_k
            * torch.randn(self.n, dtype=dtype, device=device)
        )

        if initial_m1 is None:
            initial_m1 = [0.9 * max_total_delay / self.n] * self.n
        if initial_m2 is None:
            initial_m2 = list(reversed(initial_m1))

        if len(initial_m1) != self.n or len(initial_m2) != self.n:
            raise ValueError("initial_m1 and initial_m2 must have length n")

        initial_total = 0.5 * (sum(initial_m1) + sum(initial_m2))
        initial_total = min(
            max(initial_total, self.min_total_delay + 1.0e-3),
            self.max_total_delay - 1.0e-3,
        )

        total_fraction = (
            (initial_total - self.min_total_delay)
            / (self.max_total_delay - self.min_total_delay)
        )
        self.raw_total = nn.Parameter(
            torch.tensor(
                inverse_sigmoid(total_fraction),
                dtype=dtype,
                device=device,
            )
        )

        def delays_to_logits(values: Sequence[float]) -> torch.Tensor:
            adjusted = torch.tensor(
                values,
                dtype=dtype,
                device=device,
            )
            adjusted = torch.clamp(
                adjusted - self.min_delay_per_layer,
                min=1.0e-6,
            )
            proportions = adjusted / torch.sum(adjusted)
            return torch.log(proportions)

        self.raw_m1 = nn.Parameter(delays_to_logits(initial_m1))
        self.raw_m2 = nn.Parameter(delays_to_logits(initial_m2))

    def continuous_delays(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_delay = self.min_total_delay + (
            self.max_total_delay - self.min_total_delay
        ) * torch.sigmoid(self.raw_total)

        allocatable = total_delay - self.min_total_delay

        m1 = self.min_delay_per_layer + allocatable * torch.softmax(
            self.raw_m1,
            dim=0,
        )
        m2 = self.min_delay_per_layer + allocatable * torch.softmax(
            self.raw_m2,
            dim=0,
        )

        return m1, m2, total_delay

    def calculate_signals(self) -> dict[str, torch.Tensor]:
        k1 = reflection_coefficients(self.x1)
        k2 = reflection_coefficients(self.x2)
        m1, m2, total_delay = self.continuous_delays()

        H1 = nested_allpass_frequency_response_batch(
            k1,
            m1,
            self.omega,
        )
        H2 = nested_allpass_frequency_response_batch(
            k2,
            m2,
            self.omega,
        )

        correlation = band_limited_correlation_batch(
            H1,
            H2,
            self.band_mask,
            self.fft_length,
            normalize=True,
        )[0]

        correlation_loss = correlation_concentration_loss(
            correlation
        )

        H_pair = torch.stack(
            (H1[0], H2[0]),
            dim=0,
        )
        (
            group_delay_loss,
            mean_group_delay,
            peak_group_delay,
            smooth_peak_group_delay,
        ) = group_delay_peak_loss(
            H_pair,
            self.omega,
            peak_temperature=(
                self.group_delay_peak_temperature
            ),
        )

        loss = (
            correlation_loss
            + self.group_delay_loss_weight
            * group_delay_loss
        )
        max_abs = torch.amax(torch.abs(correlation))

        return {
            "k1": k1,
            "k2": k2,
            "m1": m1,
            "m2": m2,
            "total_delay": total_delay,
            "correlation": correlation,
            "loss": loss,
            "correlation_loss": correlation_loss,
            "group_delay_loss": group_delay_loss,
            "mean_group_delay": mean_group_delay,
            "peak_group_delay": peak_group_delay,
            "smooth_peak_group_delay": smooth_peak_group_delay,
            "max_abs_correlation": max_abs,
        }

    def objective(self) -> tuple[torch.Tensor, torch.Tensor]:
        signals = self.calculate_signals()
        return signals["loss"], signals["max_abs_correlation"]


# ============================================================
# Fixed integer-m model for final k refinement
# ============================================================


class FixedIntegerDelayAllpassPair(nn.Module):
    def __init__(
        self,
        m1: Sequence[int],
        m2: Sequence[int],
        initial_k1: torch.Tensor,
        initial_k2: torch.Tensor,
        fft_length: int,
        sample_rate: float,
        low_hz: float,
        high_hz: float,
        group_delay_loss_weight: float,
        group_delay_peak_temperature: float,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        super().__init__()

        if len(m1) != len(m2):
            raise ValueError("m1 and m2 must have the same length")

        self.n = len(m1)
        self.fft_length = int(fft_length)
        self.sample_rate = float(sample_rate)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.group_delay_loss_weight = float(
            group_delay_loss_weight
        )
        self.group_delay_peak_temperature = float(
            group_delay_peak_temperature
        )

        if self.group_delay_loss_weight < 0.0:
            raise ValueError(
                "group_delay_loss_weight cannot be negative"
            )
        if self.group_delay_peak_temperature <= 0.0:
            raise ValueError(
                "group_delay_peak_temperature must be positive"
            )

        frequencies = torch.fft.rfftfreq(
            self.fft_length,
            d=1.0 / self.sample_rate,
            dtype=dtype,
            device=device,
        )
        omega = 2.0 * torch.pi * frequencies / self.sample_rate
        band_mask = build_band_mask(
            fft_length=self.fft_length,
            sample_rate=self.sample_rate,
            low_hz=self.low_hz,
            high_hz=self.high_hz,
            dtype=dtype,
            device=device,
        )

        self.register_buffer("omega", omega)
        self.register_buffer("band_mask", band_mask)
        self.register_buffer(
            "m1",
            torch.tensor(m1, dtype=dtype, device=device),
        )
        self.register_buffer(
            "m2",
            torch.tensor(m2, dtype=dtype, device=device),
        )

        self.x1 = nn.Parameter(
            inverse_reflection_coefficients(
                initial_k1.to(dtype=dtype, device=device)
            )
        )
        self.x2 = nn.Parameter(
            inverse_reflection_coefficients(
                initial_k2.to(dtype=dtype, device=device)
            )
        )

    def calculate_signals(self) -> dict[str, torch.Tensor]:
        k1 = reflection_coefficients(self.x1)
        k2 = reflection_coefficients(self.x2)

        H1 = nested_allpass_frequency_response_batch(
            k1,
            self.m1,
            self.omega,
        )
        H2 = nested_allpass_frequency_response_batch(
            k2,
            self.m2,
            self.omega,
        )

        correlation = band_limited_correlation_batch(
            H1,
            H2,
            self.band_mask,
            self.fft_length,
            normalize=True,
        )[0]

        correlation_loss = correlation_concentration_loss(
            correlation
        )

        H_pair = torch.stack(
            (H1[0], H2[0]),
            dim=0,
        )
        (
            group_delay_loss,
            mean_group_delay,
            peak_group_delay,
            smooth_peak_group_delay,
        ) = group_delay_peak_loss(
            H_pair,
            self.omega,
            peak_temperature=(
                self.group_delay_peak_temperature
            ),
        )

        loss = (
            correlation_loss
            + self.group_delay_loss_weight
            * group_delay_loss
        )
        max_abs = torch.amax(torch.abs(correlation))

        return {
            "k1": k1,
            "k2": k2,
            "correlation": correlation,
            "loss": loss,
            "correlation_loss": correlation_loss,
            "group_delay_loss": group_delay_loss,
            "mean_group_delay": mean_group_delay,
            "peak_group_delay": peak_group_delay,
            "smooth_peak_group_delay": smooth_peak_group_delay,
            "max_abs_correlation": max_abs,
        }

    def objective(self) -> tuple[torch.Tensor, torch.Tensor]:
        signals = self.calculate_signals()
        return signals["loss"], signals["max_abs_correlation"]


# ============================================================
# Optimizer helpers
# ============================================================


def optimize_continuous_model(
    model: ContinuousDelayAllpassPair,
    num_adam_cycles: int,
    num_lbfgs_cycles: int,
    adam_lr_k: float,
    adam_lr_m: float,
    lbfgs_lr: float,
    lbfgs_inner_iterations: int,
) -> None:
    adam = torch.optim.AdamW(
        [
            {"params": [model.x1, model.x2], "lr": adam_lr_k},
            {
                "params": [model.raw_total, model.raw_m1, model.raw_m2],
                "lr": adam_lr_m,
            },
        ],
        weight_decay=0.0,
    )

    for cycle in range(1, num_adam_cycles + 1):
        adam.zero_grad(set_to_none=True)
        loss, _ = model.objective()
        loss.backward()
        adam.step()

        if cycle % 10 == 0 or cycle == num_adam_cycles:
            with torch.no_grad():
                signals = model.calculate_signals()
            print(
                f"Continuous AdamW {cycle:4d}/{num_adam_cycles}  "
                f"loss={signals['loss'].item():.10f}  "
                f"corr={signals['correlation_loss'].item():.10f}  "
                f"gd={signals['group_delay_loss'].item():.8f}  "
                f"gdPeak=({signals['peak_group_delay'][0].item():.2f},"
                f"{signals['peak_group_delay'][1].item():.2f})  "
                f"max|r|={signals['max_abs_correlation'].item():.10f}  "
                f"total={signals['total_delay'].item():.4f}"
            )

    if num_lbfgs_cycles <= 0:
        return

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=lbfgs_lr,
        max_iter=lbfgs_inner_iterations,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-12,
        tolerance_change=1.0e-14,
    )

    for cycle in range(1, num_lbfgs_cycles + 1):
        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            closure_loss, _ = model.objective()
            closure_loss.backward()
            return closure_loss

        lbfgs.step(closure)

        if cycle % 10 == 0 or cycle == num_lbfgs_cycles:
            with torch.no_grad():
                signals = model.calculate_signals()
            print(
                f"Continuous L-BFGS {cycle:4d}/{num_lbfgs_cycles}  "
                f"loss={signals['loss'].item():.10f}  "
                f"corr={signals['correlation_loss'].item():.10f}  "
                f"gd={signals['group_delay_loss'].item():.8f}  "
                f"gdPeak=({signals['peak_group_delay'][0].item():.2f},"
                f"{signals['peak_group_delay'][1].item():.2f})  "
                f"max|r|={signals['max_abs_correlation'].item():.10f}  "
                f"total={signals['total_delay'].item():.4f}"
            )


def optimize_fixed_model(
    model: FixedIntegerDelayAllpassPair,
    num_adam_cycles: int,
    num_lbfgs_cycles: int,
    adam_lr: float,
    lbfgs_lr: float,
    lbfgs_inner_iterations: int,
) -> None:
    adam = torch.optim.AdamW(
        model.parameters(),
        lr=adam_lr,
        weight_decay=0.0,
    )

    for cycle in range(1, num_adam_cycles + 1):
        adam.zero_grad(set_to_none=True)
        loss, _ = model.objective()
        loss.backward()
        adam.step()

        if cycle % 10 == 0 or cycle == num_adam_cycles:
            with torch.no_grad():
                signals = model.calculate_signals()
            print(
                f"Integer AdamW    {cycle:4d}/{num_adam_cycles}  "
                f"loss={signals['loss'].item():.10f}  "
                f"corr={signals['correlation_loss'].item():.10f}  "
                f"gd={signals['group_delay_loss'].item():.8f}  "
                f"gdPeak=({signals['peak_group_delay'][0].item():.2f},"
                f"{signals['peak_group_delay'][1].item():.2f})  "
                f"max|r|={signals['max_abs_correlation'].item():.10f}"
            )

    if num_lbfgs_cycles <= 0:
        return

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=lbfgs_lr,
        max_iter=lbfgs_inner_iterations,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1.0e-12,
        tolerance_change=1.0e-14,
    )

    for cycle in range(1, num_lbfgs_cycles + 1):
        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            closure_loss, _ = model.objective()
            closure_loss.backward()
            return closure_loss

        lbfgs.step(closure)

        if cycle % 10 == 0 or cycle == num_lbfgs_cycles:
            with torch.no_grad():
                signals = model.calculate_signals()
            print(
                f"Integer L-BFGS   {cycle:4d}/{num_lbfgs_cycles}  "
                f"loss={signals['loss'].item():.10f}  "
                f"corr={signals['correlation_loss'].item():.10f}  "
                f"gd={signals['group_delay_loss'].item():.8f}  "
                f"gdPeak=({signals['peak_group_delay'][0].item():.2f},"
                f"{signals['peak_group_delay'][1].item():.2f})  "
                f"max|r|={signals['max_abs_correlation'].item():.10f}"
            )


# ============================================================
# Joint delay-pair scaling
# ============================================================


def scale_delay_pair_with_common_factor(
    m1: torch.Tensor,
    m2: torch.Tensor,
    target_max_total_delay: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Scale the two already-matched delay tables with ONE common factor.

    The larger channel total is moved to target_max_total_delay.  The same
    factor is applied to every delay in both channels, so all within-channel
    ratios and all cross-channel delay relationships are preserved.

        scale = target / max(sum(m1), sum(m2))
        scaled_m1 = scale * m1
        scaled_m2 = scale * m2

    No MinDelay is imposed here.  Integer realization later still requires
    every rounded delay to be at least one sample.
    """
    if m1.ndim != 1 or m2.ndim != 1:
        raise ValueError("m1 and m2 must be rank-1 tensors")
    if m1.numel() != m2.numel():
        raise ValueError("m1 and m2 must have the same length")
    if target_max_total_delay < m1.numel():
        raise ValueError(
            "target_max_total_delay must be at least the number of layers"
        )
    if torch.any(m1 <= 0.0) or torch.any(m2 <= 0.0):
        raise ValueError("all continuous delays must be positive")

    total1 = torch.sum(m1)
    total2 = torch.sum(m2)
    pair_max_total = torch.maximum(total1, total2)

    scale = m1.new_tensor(float(target_max_total_delay)) / pair_max_total

    return m1 * scale, m2 * scale, scale


# ============================================================
# Exhaustive floor/ceil rounding
# ============================================================


@dataclass(frozen=True)
class RoundedCandidate:
    m1: tuple[int, ...]
    m2: tuple[int, ...]

    @property
    def total1(self) -> int:
        return sum(self.m1)

    @property
    def total2(self) -> int:
        return sum(self.m2)


def generate_floor_ceil_candidates(
    m1_continuous: Sequence[float],
    m2_continuous: Sequence[float],
    target_max_total_delay: int,
    max_total_delay_difference: int,
) -> list[RoundedCandidate]:
    """
    Enumerate floor/ceil choices after joint scaling.

    Constraints:
      * every integer m is at least one sample;
      * neither channel exceeds target_max_total_delay;
      * the larger of the two totals equals target_max_total_delay;
      * the two totals remain within max_total_delay_difference.

    With the original shared-total continuous model, both scaled totals are
    equal to the target, so this normally reduces to exact totals on both
    channels.  The more general form also remains valid if that model is
    changed later.
    """
    n = len(m1_continuous)
    if len(m2_continuous) != n:
        raise ValueError("m1 and m2 must have the same length")
    if target_max_total_delay < n:
        raise ValueError(
            "target_max_total_delay must be at least the number of layers"
        )
    if max_total_delay_difference < 0:
        raise ValueError("max_total_delay_difference cannot be negative")

    choices: list[list[int]] = []
    for value in list(m1_continuous) + list(m2_continuous):
        lower = max(1, math.floor(value))
        upper = max(1, math.ceil(value))
        choices.append(sorted(set((lower, upper))))

    candidates: set[RoundedCandidate] = set()

    for values in itertools.product(*choices):
        m1 = tuple(int(v) for v in values[:n])
        m2 = tuple(int(v) for v in values[n:])
        total1 = sum(m1)
        total2 = sum(m2)

        if total1 > target_max_total_delay:
            continue
        if total2 > target_max_total_delay:
            continue
        if max(total1, total2) != target_max_total_delay:
            continue
        if abs(total1 - total2) > max_total_delay_difference:
            continue

        candidates.add(RoundedCandidate(m1=m1, m2=m2))

    if not candidates:
        raise RuntimeError(
            "No floor/ceil candidate satisfies the jointly scaled total-delay "
            "constraints.  Increase max_total_delay_difference or use a "
            "larger target_max_total_delay if some scaled layer is below one."
        )

    return sorted(
        candidates,
        key=lambda candidate: (
            abs(candidate.total1 - candidate.total2),
            -(candidate.total1 + candidate.total2),
            candidate.m1,
            candidate.m2,
        ),
    )


def evaluate_rounded_candidates(
    candidates: Sequence[RoundedCandidate],
    k1: torch.Tensor,
    k2: torch.Tensor,
    omega: torch.Tensor,
    band_mask: torch.Tensor,
    fft_length: int,
    group_delay_loss_weight: float,
    group_delay_peak_temperature: float,
    batch_size: int = 64,
) -> tuple[RoundedCandidate, float, float]:
    if not candidates:
        raise ValueError("candidates cannot be empty")

    best_candidate: RoundedCandidate | None = None
    best_loss = float("inf")
    best_max_abs = float("inf")

    n = k1.numel()

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        batch_count = len(batch)

        m1_batch = torch.tensor(
            [candidate.m1 for candidate in batch],
            dtype=k1.dtype,
            device=k1.device,
        )
        m2_batch = torch.tensor(
            [candidate.m2 for candidate in batch],
            dtype=k1.dtype,
            device=k1.device,
        )

        k1_batch = k1.unsqueeze(0).expand(batch_count, n)
        k2_batch = k2.unsqueeze(0).expand(batch_count, n)

        H1 = nested_allpass_frequency_response_batch(
            k1_batch,
            m1_batch,
            omega,
        )
        H2 = nested_allpass_frequency_response_batch(
            k2_batch,
            m2_batch,
            omega,
        )

        correlation = band_limited_correlation_batch(
            H1,
            H2,
            band_mask,
            fft_length,
            normalize=True,
        )

        correlation_losses = correlation_concentration_loss(
            correlation
        )

        H_pair = torch.stack(
            (H1, H2),
            dim=1,
        )
        (
            group_delay_losses,
            _,
            _,
            _,
        ) = group_delay_peak_loss(
            H_pair,
            omega,
            peak_temperature=group_delay_peak_temperature,
        )

        losses = (
            correlation_losses
            + group_delay_loss_weight
            * group_delay_losses
        )
        maxima = torch.amax(torch.abs(correlation), dim=-1)

        local_index = int(torch.argmin(losses).item())
        local_loss = float(losses[local_index].item())

        if local_loss < best_loss:
            best_loss = local_loss
            best_max_abs = float(maxima[local_index].item())
            best_candidate = batch[local_index]

    if best_candidate is None:
        raise RuntimeError("candidate evaluation failed")

    return best_candidate, best_loss, best_max_abs


# ============================================================
# Exact integer time-domain evaluation
# ============================================================


def pad_right(x: torch.Tensor, target_length: int) -> torch.Tensor:
    if target_length < x.numel():
        raise ValueError("target_length is too small")
    if target_length == x.numel():
        return x
    return torch.cat(
        (
            x,
            torch.zeros(
                target_length - x.numel(),
                dtype=x.dtype,
                device=x.device,
            ),
        )
    )


def delay_polynomial(x: torch.Tensor, delay: int) -> torch.Tensor:
    return torch.cat(
        (
            torch.zeros(delay, dtype=x.dtype, device=x.device),
            x,
        )
    )


def nested_allpass_ba(
    k: torch.Tensor,
    m_values: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    b = torch.ones(1, dtype=k.dtype, device=k.device)
    a = torch.ones(1, dtype=k.dtype, device=k.device)

    for ki, mi in zip(k, m_values):
        delayed_b = delay_polynomial(b, int(mi))
        target_length = max(a.numel(), delayed_b.numel())
        padded_a = pad_right(a, target_length)
        padded_delayed_b = pad_right(delayed_b, target_length)

        b_new = ki * padded_a + padded_delayed_b
        a_new = padded_a + ki * padded_delayed_b
        b, a = b_new, a_new

    return b, a


def fft_convolve_truncated(
    x: torch.Tensor,
    y: torch.Tensor,
    output_length: int,
) -> torch.Tensor:
    full_length = x.shape[-1] + y.shape[-1] - 1
    fft_length = next_power_of_two(full_length)
    X = torch.fft.rfft(x, n=fft_length, dim=-1)
    Y = torch.fft.rfft(y, n=fft_length, dim=-1)
    result = torch.fft.irfft(X * Y, n=fft_length, dim=-1)
    return result[..., :output_length]


def reciprocal_power_series_fft(
    a: torch.Tensor,
    output_length: int,
) -> torch.Tensor:
    g = 1.0 / a[..., 0:1]
    current_length = 1

    while current_length < output_length:
        target_length = min(current_length * 2, output_length)
        ag = fft_convolve_truncated(
            a[..., :target_length],
            g,
            target_length,
        )
        correction = torch.cat(
            (2.0 - ag[..., 0:1], -ag[..., 1:]),
            dim=-1,
        )
        g = fft_convolve_truncated(g, correction, target_length)
        current_length = target_length

    return g


def impulse_response_from_ba_fft(
    b: torch.Tensor,
    a: torch.Tensor,
    length: int,
) -> torch.Tensor:
    inverse_a = reciprocal_power_series_fft(a.unsqueeze(0), length)
    result = fft_convolve_truncated(
        b.unsqueeze(0)[..., :length],
        inverse_a,
        length,
    )
    return result[0]


def impulse_response_from_k(
    k: torch.Tensor,
    m_values: Sequence[int],
    length: int,
) -> torch.Tensor:
    b, a = nested_allpass_ba(k, m_values)
    return impulse_response_from_ba_fft(b, a, length)


def full_cross_correlation_fft(
    x: torch.Tensor,
    y: torch.Tensor,
    sample_rate: float,
    low_hz: float,
    high_hz: float,
    normalize: bool,
) -> torch.Tensor:
    full_length = x.numel() + y.numel() - 1
    fft_length = next_power_of_two(full_length)

    X = torch.fft.rfft(x, n=fft_length)
    Y = torch.fft.rfft(y, n=fft_length)
    band_mask = build_band_mask(
        fft_length,
        sample_rate,
        low_hz,
        high_hz,
        dtype=X.real.dtype,
        device=x.device,
    )

    X_band = X * band_mask
    Y_band = Y * band_mask
    correlation_circular = torch.fft.irfft(
        X_band * torch.conj(Y_band),
        n=fft_length,
    )

    if normalize:
        x_band = torch.fft.irfft(X_band, n=fft_length)
        y_band = torch.fft.irfft(Y_band, n=fft_length)
        denominator = torch.sqrt(
            torch.sum(x_band.square())
            * torch.sum(y_band.square())
            + 1.0e-24
        )
        correlation_circular = correlation_circular / denominator

    negative = correlation_circular[-(y.numel() - 1) :]
    nonnegative = correlation_circular[: x.numel()]
    return torch.cat((negative, nonnegative))


# ============================================================
# Full optimization pipeline
# ============================================================


def optimize_m_and_k(
    n: int = 6,
    max_total_delay: int = 40000,
    target_max_total_delay: int = 200,
    max_total_delay_difference: int = 0,
    initial_m1: Sequence[float] | None = None,
    initial_m2: Sequence[float] | None = None,
    frequency_fft_length: int = 8192,
    sample_rate: float = 48000.0,
    low_hz: float = 500.0,
    high_hz: float = 5000.0,
    group_delay_loss_weight: float = 1.0e-3,
    group_delay_peak_temperature: float = 8.0,
    continuous_adam_cycles: int = 200,
    continuous_lbfgs_cycles: int = 40,
    continuous_adam_lr_k: float = 3.0e-2,
    continuous_adam_lr_m: float = 5.0e-2,
    continuous_lbfgs_lr: float = 0.5,
    continuous_lbfgs_inner_iterations: int = 5,
    rounding_batch_size: int = 64,
    integer_adam_cycles: int = 80,
    integer_lbfgs_cycles: int = 20,
    integer_adam_lr: float = 2.0e-2,
    integer_lbfgs_lr: float = 0.5,
    integer_lbfgs_inner_iterations: int = 5,
    impulse_response_length: int = 4096,
    width_test: float = 0.35,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device | None = None,
) -> dict[str, object]:
    if target_max_total_delay < n:
        raise ValueError(
            "target_max_total_delay must be at least n because integer m >= 1"
        )
    if max_total_delay <= n:
        raise ValueError("max_total_delay must exceed n")

    if device is None:
        selected_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        selected_device = torch.device(device)

    torch.manual_seed(seed)
    if selected_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    continuous_model = ContinuousDelayAllpassPair(
        n=n,
        max_total_delay=max_total_delay,
        fft_length=frequency_fft_length,
        sample_rate=sample_rate,
        low_hz=low_hz,
        high_hz=high_hz,
        group_delay_loss_weight=group_delay_loss_weight,
        group_delay_peak_temperature=group_delay_peak_temperature,
        initial_m1=initial_m1,
        initial_m2=initial_m2,
        min_delay_per_layer=1.0,
        initialization_scale_k=0.2,
        dtype=dtype,
        device=selected_device,
    )

    print("Device:", selected_device)
    print("Stage 1: loosely bounded continuous m and k search")
    print("Search MaxTotalDelay:", max_total_delay)
    print("Target MaxTotalDelay:", target_max_total_delay)
    print("Frequency FFT length:", frequency_fft_length)
    print("Band:", low_hz, "to", high_hz, "Hz")
    print(
        "Group-delay loss weight:",
        group_delay_loss_weight,
    )
    print(
        "Group-delay peak temperature:",
        group_delay_peak_temperature,
        "samples",
    )
    print()

    optimize_continuous_model(
        continuous_model,
        num_adam_cycles=continuous_adam_cycles,
        num_lbfgs_cycles=continuous_lbfgs_cycles,
        adam_lr_k=continuous_adam_lr_k,
        adam_lr_m=continuous_adam_lr_m,
        lbfgs_lr=continuous_lbfgs_lr,
        lbfgs_inner_iterations=continuous_lbfgs_inner_iterations,
    )

    with torch.no_grad():
        continuous_signals = continuous_model.calculate_signals()
        continuous_k1 = continuous_signals["k1"].detach()
        continuous_k2 = continuous_signals["k2"].detach()
        continuous_m1 = continuous_signals["m1"].detach()
        continuous_m2 = continuous_signals["m2"].detach()

        scaled_m1, scaled_m2, common_scale = (
            scale_delay_pair_with_common_factor(
                continuous_m1,
                continuous_m2,
                target_max_total_delay=target_max_total_delay,
            )
        )

    print("\nContinuous result")
    print("m1 =", continuous_m1.cpu().numpy())
    print("m2 =", continuous_m2.cpu().numpy())
    print("sum(m1) =", float(torch.sum(continuous_m1).item()))
    print("sum(m2) =", float(torch.sum(continuous_m2).item()))
    print("k1 =", continuous_k1.cpu().numpy())
    print("k2 =", continuous_k2.cpu().numpy())
    print("loss =", float(continuous_signals["loss"].item()))
    print(
        "correlation concentration loss =",
        float(continuous_signals["correlation_loss"].item()),
    )
    print(
        "group-delay peak loss =",
        float(continuous_signals["group_delay_loss"].item()),
    )
    print(
        "mean group delay =",
        continuous_signals["mean_group_delay"].cpu().numpy(),
    )
    print(
        "peak group delay =",
        continuous_signals["peak_group_delay"].cpu().numpy(),
    )
    print(
        "normalized max|r| =",
        float(continuous_signals["max_abs_correlation"].item()),
    )

    print("\nStage 2a: jointly scale the matched m pair")
    print("common scale =", float(common_scale.item()))
    print("scaled m1 =", scaled_m1.cpu().numpy())
    print("scaled m2 =", scaled_m2.cpu().numpy())
    print("sum(scaled m1) =", float(torch.sum(scaled_m1).item()))
    print("sum(scaled m2) =", float(torch.sum(scaled_m2).item()))

    print("\nStage 2b: exhaustive floor/ceil rounding")
    candidates = generate_floor_ceil_candidates(
        scaled_m1.cpu().tolist(),
        scaled_m2.cpu().tolist(),
        target_max_total_delay=target_max_total_delay,
        max_total_delay_difference=max_total_delay_difference,
    )
    print("Valid rounding candidates:", len(candidates))

    best_candidate, rounded_loss, rounded_max_abs = (
        evaluate_rounded_candidates(
            candidates,
            continuous_k1,
            continuous_k2,
            continuous_model.omega,
            continuous_model.band_mask,
            frequency_fft_length,
            group_delay_loss_weight=group_delay_loss_weight,
            group_delay_peak_temperature=(
                group_delay_peak_temperature
            ),
            batch_size=rounding_batch_size,
        )
    )

    print("Best rounded m1 =", best_candidate.m1)
    print("Best rounded m2 =", best_candidate.m2)
    print("sum(m1) =", best_candidate.total1)
    print("sum(m2) =", best_candidate.total2)
    print("Rounded loss before k refinement =", rounded_loss)
    print("Rounded normalized max|r| =", rounded_max_abs)

    print("\nStage 3: fixed integer m, refine k")
    integer_model = FixedIntegerDelayAllpassPair(
        m1=best_candidate.m1,
        m2=best_candidate.m2,
        initial_k1=continuous_k1,
        initial_k2=continuous_k2,
        fft_length=frequency_fft_length,
        sample_rate=sample_rate,
        low_hz=low_hz,
        high_hz=high_hz,
        group_delay_loss_weight=group_delay_loss_weight,
        group_delay_peak_temperature=group_delay_peak_temperature,
        dtype=dtype,
        device=selected_device,
    )

    optimize_fixed_model(
        integer_model,
        num_adam_cycles=integer_adam_cycles,
        num_lbfgs_cycles=integer_lbfgs_cycles,
        adam_lr=integer_adam_lr,
        lbfgs_lr=integer_lbfgs_lr,
        lbfgs_inner_iterations=integer_lbfgs_inner_iterations,
    )

    with torch.no_grad():
        integer_signals = integer_model.calculate_signals()
        final_k1 = integer_signals["k1"].detach()
        final_k2 = integer_signals["k2"].detach()

        y1 = impulse_response_from_k(
            final_k1,
            best_candidate.m1,
            impulse_response_length,
        )
        y2 = impulse_response_from_k(
            final_k2,
            best_candidate.m2,
            impulse_response_length,
        )

        raw_correlation = full_cross_correlation_fft(
            y1,
            y2,
            sample_rate,
            low_hz,
            high_hz,
            normalize=False,
        )
        normalized_correlation = full_cross_correlation_fft(
            y1,
            y2,
            sample_rate,
            low_hz,
            high_hz,
            normalize=True,
        )

        lags = torch.arange(
            -(impulse_response_length - 1),
            impulse_response_length,
            dtype=torch.int64,
            device=selected_device,
        )
        max_index = int(
            torch.argmax(torch.abs(normalized_correlation)).item()
        )

        scaled_k1 = width_test * final_k1
        scaled_k2 = width_test * final_k2
        y1_width = impulse_response_from_k(
            scaled_k1,
            best_candidate.m1,
            impulse_response_length,
        )
        y2_width = impulse_response_from_k(
            scaled_k2,
            best_candidate.m2,
            impulse_response_length,
        )
        width_correlation = full_cross_correlation_fft(
            y1_width,
            y2_width,
            sample_rate,
            low_hz,
            high_hz,
            normalize=True,
        )

    result = {
        "search_max_total_delay": int(max_total_delay),
        "target_max_total_delay": int(target_max_total_delay),
        "common_delay_scale": float(common_scale.item()),
        "continuous_m1": continuous_m1.cpu(),
        "continuous_m2": continuous_m2.cpu(),
        "scaled_continuous_m1": scaled_m1.cpu(),
        "scaled_continuous_m2": scaled_m2.cpu(),
        "m1": best_candidate.m1,
        "m2": best_candidate.m2,
        "total_delay1": best_candidate.total1,
        "total_delay2": best_candidate.total2,
        "k1": final_k1.cpu(),
        "k2": final_k2.cpu(),
        "frequency_loss": float(integer_signals["loss"].item()),
        "frequency_correlation_loss": float(
            integer_signals["correlation_loss"].item()
        ),
        "frequency_group_delay_loss": float(
            integer_signals["group_delay_loss"].item()
        ),
        "mean_group_delay1": float(
            integer_signals["mean_group_delay"][0].item()
        ),
        "mean_group_delay2": float(
            integer_signals["mean_group_delay"][1].item()
        ),
        "peak_group_delay1": float(
            integer_signals["peak_group_delay"][0].item()
        ),
        "peak_group_delay2": float(
            integer_signals["peak_group_delay"][1].item()
        ),
        "frequency_normalized_max_abs_correlation": float(
            integer_signals["max_abs_correlation"].item()
        ),
        "time_raw_max_abs_correlation": float(
            torch.amax(torch.abs(raw_correlation)).item()
        ),
        "time_normalized_max_abs_correlation": float(
            torch.amax(torch.abs(normalized_correlation)).item()
        ),
        "max_correlation_lag": int(lags[max_index].item()),
        "energy_y1": float(torch.sum(y1.square()).item()),
        "energy_y2": float(torch.sum(y2.square()).item()),
        "width": float(width_test),
        "width_normalized_max_abs_correlation": float(
            torch.amax(torch.abs(width_correlation)).item()
        ),
    }

    return result


# ============================================================
# Example
# ============================================================

def print_cpp_parameters(
    result: Dict[str, object],
) -> None:
    m1 = tuple(
        int(value)
        for value in result["m1"]
    )

    m2 = tuple(
        int(value)
        for value in result["m2"]
    )

    k1 = result["k1"].detach().cpu().reshape(-1)
    k2 = result["k2"].detach().cpu().reshape(-1)

    n = len(m1)

    if len(m2) != n:
        raise ValueError(
            "m1 和 m2 的长度不同。"
        )

    if k1.numel() != n or k2.numel() != n:
        raise ValueError(
            "m 和 k 的长度不同。"
        )

    max_delay = max(
        max(m1),
        max(m2),
    )

    # 由于 C++ 中使用：
    #
    #     index & (MaxDelayLength - 1)
    #
    # 所以缓冲长度必须是 2 的整数次幂，
    # 并且严格大于最大的 m。
    MaxDelayLength = next_power_of_two(
        max_delay + 1
    )

    def format_int_array(
        name: str,
        values: tuple[int, ...],
    ) -> str:
        content = ", ".join(
            str(value)
            for value in values
        )

        return (
            f"int {name}[{len(values)}] = "
            f"{{ {content} }};"
        )

    def format_float_array(
        name: str,
        values: torch.Tensor,
    ) -> str:
        content = ", ".join(
            f"{float(value):.8f}f"
            for value in values
        )

        return (
            f"float {name}[{values.numel()}] = "
            f"{{ {content} }};"
        )

    print("\n// ========================================")
    print("// Optimized APF stereo widener parameters")
    print("// ========================================")

    print(
        "constexpr static int "
        f"MaxDelayLength = {MaxDelayLength};"
    )

    print(
        f"constexpr static int n = {n};"
    )

    print(format_int_array("m1", m1))
    print(format_int_array("m2", m2))

    print(format_float_array("k1", k1))
    print(format_float_array("k2", k2))

    print(
        f"// Total delay channel 1: {sum(m1)} samples"
    )

    print(
        f"// Total delay channel 2: {sum(m2)} samples"
    )


if __name__ == "__main__":
    SearchMaxTotalDelay = 40000
    TargetMaxTotalDelay = 400

    # Both initial tables have total delay 180 samples.
    # They are only initial values; m is optimized continuously.
    initial_m1 = [100, 100, 100, 100, 100]
    initial_m2 = [100, 100, 100, 100, 100]

    result = optimize_m_and_k(
        n=5,
        max_total_delay=SearchMaxTotalDelay,
        target_max_total_delay=TargetMaxTotalDelay,
        max_total_delay_difference=0,
        initial_m1=initial_m1,
        initial_m2=initial_m2,
        frequency_fft_length=32768,
        sample_rate=48000.0,
        low_hz=20.0,
        high_hz=20000.0,
        group_delay_loss_weight=1.0e-3,
        group_delay_peak_temperature=0.2,
        continuous_adam_cycles=600,
        continuous_lbfgs_cycles=150,
        continuous_adam_lr_k=0.05,
        continuous_adam_lr_m=0.05,
        continuous_lbfgs_lr=0.85,
        continuous_lbfgs_inner_iterations=5,
        rounding_batch_size=64,
        integer_adam_cycles=80,
        integer_lbfgs_cycles=40,
        integer_adam_lr=2.0e-2,
        integer_lbfgs_lr=0.5,
        integer_lbfgs_inner_iterations=5,
        impulse_response_length=16384,
        width_test=0.5,
        seed=100127,
        dtype=torch.float64,
        device=None,
    )

    print("\nOptimization finished")
    print("search max total delay =", result["search_max_total_delay"])
    print("target max total delay =", result["target_max_total_delay"])
    print("common delay scale =", result["common_delay_scale"])
    print(
        "scaled continuous m1 =",
        result["scaled_continuous_m1"].numpy(),
    )
    print(
        "scaled continuous m2 =",
        result["scaled_continuous_m2"].numpy(),
    )
    print("continuous m1 =", result["continuous_m1"].numpy())
    print("continuous m2 =", result["continuous_m2"].numpy())
    print("integer m1 =", result["m1"])
    print("integer m2 =", result["m2"])
    print("total delay 1 =", result["total_delay1"])
    print("total delay 2 =", result["total_delay2"])
    print("k1 =", result["k1"].numpy())
    print("k2 =", result["k2"].numpy())
    print("total frequency loss =", result["frequency_loss"])
    print(
        "frequency concentration loss =",
        result["frequency_correlation_loss"],
    )
    print(
        "frequency group-delay peak loss =",
        result["frequency_group_delay_loss"],
    )
    print(
        "mean group delay =",
        (
            result["mean_group_delay1"],
            result["mean_group_delay2"],
        ),
    )
    print(
        "peak group delay =",
        (
            result["peak_group_delay1"],
            result["peak_group_delay2"],
        ),
    )
    print(
        "frequency normalized max|r12| =",
        result["frequency_normalized_max_abs_correlation"],
    )
    print(
        "finite-IR raw max|r12| =",
        result["time_raw_max_abs_correlation"],
    )
    print(
        "finite-IR normalized max|r12| =",
        result["time_normalized_max_abs_correlation"],
    )
    print("lag of max|r12| =", result["max_correlation_lag"], "samples")
    print("finite energy y1 =", result["energy_y1"])
    print("finite energy y2 =", result["energy_y2"])
    print("Width test")
    print("width =", result["width"])
    print(
        "scaled normalized max|r12| =",
        result["width_normalized_max_abs_correlation"],
    )
    print_cpp_parameters(result)