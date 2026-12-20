"""Draw the next token from softmax(logits / temperature)."""

import torch

from mini_llm.trace import Trace
from mini_llm.vocab import LABELS


def sample_token(
    logits: torch.Tensor,
    temperature: float,
    module_trace: Trace,
    generator: torch.Generator | None = None,
) -> int:
    vector = logits.float().view(-1)
    if temperature <= 1e-6:
        probs = torch.softmax(vector, dim=-1)
        chosen = int(torch.argmax(vector).item())
    else:
        probs = torch.softmax(vector / temperature, dim=-1)
        chosen = int(torch.multinomial(probs, 1, generator=generator).item())
    module_trace.record(
        "sampler",
        {
            "logits": (vector, "activation"),
            "probs": (probs, "activation"),
        },
        meta={
            "vocab": LABELS,
            "temperature": temperature,
            "chosen": chosen,
            "chosen_label": LABELS[chosen],
        },
    )
    return chosen
