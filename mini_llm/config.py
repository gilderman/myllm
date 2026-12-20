"""Widths for the nano model. The module graph does not change when these grow."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    vocab_size: int = 8
    d_model: int = 4
    n_layers: int = 1
    n_heads: int = 2
    n_kv_heads: int = 1
    head_dim: int = 2
    d_ff: int = 2
    max_seq: int = 8
    rope_theta: float = 10_000.0
    rms_eps: float = 1e-5
    lr: float = 0.08

    def __post_init__(self) -> None:
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even so RoPE has pairs")

    def param_count(self) -> int:
        """Learned weights. RoPE, the mask, softmax, SiLU, and residuals add none."""
        per_layer = (
            self.d_model
            + self.d_model * (self.n_heads * self.head_dim)
            + self.d_model * (self.n_kv_heads * self.head_dim)
            + self.d_model * (self.n_kv_heads * self.head_dim)
            + (self.n_heads * self.head_dim) * self.d_model
            + self.d_model
            + self.d_model * self.d_ff
            + self.d_model * self.d_ff
            + self.d_ff * self.d_model
        )
        # Token embed is tied with the LM head, so it is counted once.
        return self.vocab_size * self.d_model + per_layer * self.n_layers + self.d_model


NANO = Config()
