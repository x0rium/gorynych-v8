"""Smooth singularity-free Padé rational activations & 4-archetype initialization."""

import mlx.core as mx

# 4 functional Padé archetypes discovered in HYDRA-GR-KAN spectral analysis:
# [a0, a1, a2, a3, b1, b2] for F(x) = (a0 + a1*x + a2*x^2 + a3*x^3) / (1 + sqrt((b1*x + b2*x^2)^2 + 1e-4))
PADE_ARCHETYPES = [
    [0.00, 0.50, 0.45, 0.14, -0.05, 0.05],  # Arch 0: Super-quadratic / cubic amplifier
    [0.00, 0.50, 0.35, 0.08,  0.00, 0.12],  # Arch 1: Sharp one-sided SiLU/ReLU detector
    [0.00, 0.25, 0.45, 0.02,  0.00, 0.16],  # Arch 2: Even U-shaped |x|-like detector
    [0.00, 0.85, 0.05, 0.02,  0.00, 0.25],  # Arch 3: Soft saturating odd tanh compressor
]

PADE_UNIFORM_INIT = [0.00, 0.50, 0.35, 0.08, 0.00, 0.12]
PADE_GLA_INIT = [1.00, 0.50, 0.10, 0.02, 0.00, 0.10]     # F(0)=1 -> phi(0)=1.001, matching ELU+1 (v3-v5)
PADE_SIGNED_INIT = [0.00, 1.00, 0.00, 0.05, 0.00, 0.15]  # Odd zero-centered Padé(3,2) for full S^{DK-1} orthogonality (v6!)


def pade_rational(x: mx.array, coeffs: mx.array) -> mx.array:
    """Evaluate smooth singularity-free Padé(3, 2) rational function.

    Args:
        x: Input tensor of any shape broadcastable with coeffs[..., 0].
        coeffs: Tensor with last dim == 6: [a0, a1, a2, a3, b1, b2].
    """
    a0 = coeffs[..., 0]
    a1 = coeffs[..., 1]
    a2 = coeffs[..., 2]
    a3 = coeffs[..., 3]
    b1 = coeffs[..., 4]
    b2 = coeffs[..., 5]
    x2 = x * x
    num = a0 + x * (a1 + x * (a2 + x * a3))
    q = x * (b1 + x * b2)
    den = 1.0 + mx.sqrt(q * q + 1e-4)
    return num / den


def pade_positive_kernel(x: mx.array, coeffs: mx.array) -> mx.array:
    """Strictly positive per-head Padé kernel: phi(x) = F(x)^2 + 1e-3."""
    f = pade_rational(x, coeffs)
    return f * f + 1e-3


def init_expert_pade(n_experts: int, n_groups: int, diverse: bool = True) -> mx.array:
    """Return [n_experts, n_groups, 6] Padé coefficient tensor."""
    rows = []
    for e in range(n_experts):
        c = PADE_ARCHETYPES[e & 3] if diverse else PADE_UNIFORM_INIT
        rows.append([c for _ in range(n_groups)])
    return mx.array(rows, dtype=mx.float32)


def init_gla_pade(n_heads: int, signed: bool = False) -> mx.array:
    """Return [n_heads, 6] Padé kernel coefficient tensor (positive or v6 signed orthogonal)."""
    row = PADE_SIGNED_INIT if signed else PADE_GLA_INIT
    return mx.array([row for _ in range(n_heads)], dtype=mx.float32)
