"""One pass of abb through every module. Each step receives the previous step's tensor."""

import torch

from mini_llm.catalog import specs_by_id
from mini_llm.config import Config, NANO
from mini_llm.model import MiniLM
from mini_llm.modules.loss import token_loss
from mini_llm.modules.sample import sample_token
from mini_llm.trace import Trace
from mini_llm.vocab import LABELS

STORY = ["BOS", "a", "b", "b"]

TABLE = torch.tensor(
    [
        [0.2, 0.2, 0.2, 0.2],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.5, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
    ]
)


def build_lesson(cfg: Config | None = None) -> dict:
    cfg = cfg or NANO
    trace = Trace("lesson", specs_by_id(cfg), "lesson", STORY)
    ids = [0, 2, 3, 3]
    trace.record(
        "tokenizer",
        {"ids": (torch.tensor(ids), "activation")},
        meta={
            "text": "abb",
            "tokens": STORY,
            "pieces": [{"label": STORY[i], "id": ids[i]} for i in range(4)],
            "note": (
                "The input is abb. It becomes the numbers 0, 2, 3, 3. "
                "A live run can use up to 8 tokens and adds the end mark when there is room. This lesson stays on four tokens and leaves the end mark out."
            ),
        },
    )
    model = _lesson_model(cfg)
    tokens = torch.tensor([ids])
    with torch.no_grad():
        logits = model(tokens, trace, STORY)
        token_loss(logits, tokens, trace, STORY)
        sample_token(logits[:, -1], 1.0, trace, torch.Generator().manual_seed(0))
    _annotate(trace)
    payload = trace.to_dict()
    trace.release()
    payload["param_count"] = cfg.param_count()
    payload["tokens"] = STORY
    payload["step"] = 0
    payload["loss_history"] = []
    payload["text"] = "abb"
    return payload


def _lesson_model(cfg: Config) -> MiniLM:
    """Fixed 0/1 weights so each handoff stays readable. The graph is the real model."""
    model = MiniLM(cfg)
    with torch.no_grad():
        model.embed.weight.copy_(TABLE)
        attn = model.blocks[0].attn
        attn.norm.weight.copy_(torch.tensor([1.0, 1.0, 1.0, 2.0]))
        attn.q.weight.copy_(torch.eye(4))
        attn.k.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        attn.v.weight.copy_(torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
        attn.out.weight.copy_(torch.eye(4))
        mlp = model.blocks[0].mlp
        mlp.norm.weight.copy_(torch.ones(4))
        mlp.gate.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        mlp.up.weight.copy_(torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
        mlp.down.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.0, 0.5]]))
        model.final_norm.weight.copy_(torch.ones(4))
    return model


def _annotate(trace: Trace) -> None:
    why = {
        "embed": "Lesson text is abb only: ids 0, 2, 3, 3 and shape [1, 4, 4]. Train mode uses different rows and stays on Train when you click the module list.",
        "block.0.attn.rmsnorm": "In this lesson the learned amounts are 1, 1, 1, and 2. The start token's last number is doubled. Training would start these amounts at 1 and change them from the mistakes.",
        "block.0.attn.q": "In this lesson the query table leaves each row unchanged, so the query is the same four numbers that arrived. Those four query rows go on to the turn step.",
        "block.0.attn.k": "In this lesson the key is the first two numbers of each row. Those keys go on to the turn step.",
        "block.0.attn.v": "In this lesson the value is the last two numbers of each row. Those values wait until the blend step.",
        "block.0.attn.rope": "The first token is not turned. The next tokens turn by about 57, 115, and 172 degrees.",
        "block.0.attn.cache": "All four rows are saved. A later new token would reuse these rows and add one new row.",
        "block.0.attn.repeat": "Same pipeline as large models up to this point; only the counts are tiny. One KV head is copied onto both query heads—see “In a real model” in the sidebar for scale and a paper link.",
        "block.0.attn.scores": "Each query is compared with every key. The result is made a little smaller. Each head ends with a 4 by 4 table of match scores.",
        "block.0.attn.mask": "Scores for tokens that come later are blocked. The next step will give those blocked cells no share.",
        "block.0.attn.softmax": "Each row of scores becomes shares that add up to 1. Blocked cells stay at 0.",
        "block.0.attn.mix": "Each value is multiplied by its share, and the scaled values are added into one blend for each token and each head.",
        "block.0.attn.out": "The two head blends are placed side by side. In this lesson the output table leaves that joined row unchanged.",
        "block.0.attn.residual": "The starting four numbers are still here. The attention update is added onto them, slot by slot.",
        "block.0.mlp.rmsnorm": "Each row is given a steady size again. In this lesson the learned amounts are all 1.",
        "block.0.mlp.gate": "In this lesson the gate is the first two numbers of each row.",
        "block.0.mlp.up": "In this lesson the candidate is the last two numbers of each row.",
        "block.0.mlp.silu": "Each gate number is bent. Large positive numbers stay close to themselves. Negative numbers are pushed toward zero.",
        "block.0.mlp.mul": "The bent gate multiplies the candidate, slot by slot.",
        "block.0.mlp.down": "The two kept numbers are turned back into four numbers. That is the feed-forward update.",
        "block.0.mlp.residual": "The numbers from after attention are still here. The feed-forward update is added onto them.",
        "final.rmsnorm": "Each row is given a steady size one last time. In this lesson the learned amounts are all 1.",
        "lm_head": "Each row is compared with all eight vocabulary rows. The eight results are the scores for the next token.",
        "loss": "The start token is checked against a, and each of the first two b tokens is checked against the next b. A higher chance on the true next token means a smaller wrongness.",
        "sampler": "The last token's eight scores become chances, and one token is picked.",
    }
    for event in trace.events:
        note = why.get(event["module"])
        if note:
            event["meta"]["note"] = note

