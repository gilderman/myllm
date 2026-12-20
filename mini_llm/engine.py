"""Forward, one training step, and cached generation."""

from dataclasses import asdict

import torch

from mini_llm.catalog import pipeline, specs_by_id
from mini_llm.config import NANO, Config
from mini_llm.model import MiniLM
from mini_llm.modules.cache import CacheStack
from mini_llm.modules.loss import token_loss
from mini_llm.modules.sample import sample_token
from mini_llm.trace import Trace
from mini_llm.vocab import BOS, CONTENT, EOS, LABELS, decode, encode, labels_for


class Engine:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or NANO
        self.specs = specs_by_id(self.cfg)
        self._runs = 0
        self.reset()

    def reset(self) -> None:
        torch.manual_seed(0)
        self.model = MiniLM(self.cfg)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=0.0)
        self.step = 0
        self.loss_history: list[float] = []
        self.sample_rng = torch.Generator().manual_seed(2)

    def architecture(self) -> dict:
        return {
            "param_count": self.cfg.param_count(),
            "config": asdict(self.cfg),
            "vocab": LABELS,
            "pipeline": [asdict(spec) for spec in pipeline(self.cfg)],
            "weights": self.model.weight_report(),
            "task": "Repeat whichever symbol comes first, then emit EOS. A step trains on all six symbols and shows a.",
        }

    def forward_text(self, text: str) -> dict:
        ids = encode(text, self.cfg.max_seq, add_eos=True)
        labels = labels_for(ids)
        trace = self._trace("forward", labels)
        self._tokenize(trace, ids, labels, text)
        with torch.no_grad():
            self.model(torch.tensor([ids]), trace, labels)
        return self._payload(trace, text)

    def train_steps(self, steps: int) -> dict:
        last: dict | None = None
        for _ in range(steps):
            last = self.train_step()
        assert last is not None
        return last

    def train_step(self) -> dict:
        rows = [[BOS, symbol, symbol, symbol, symbol, symbol, symbol, EOS] for symbol in CONTENT]
        labels = labels_for(rows[0])
        tokens = torch.tensor(rows)
        trace = self._trace("train", labels)
        self._tokenize(trace, rows[0], labels, decode(rows[0]))
        logits = self.model(tokens, trace, labels)
        loss = token_loss(logits, tokens, trace, labels)
        trace.events[-1]["meta"]["note"] = (
            "The loss is the mean over a through f. This picture is the a sequence. "
            "Position t is scored against the token at t+1."
        )
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        trace.collect_grads()
        self.opt.step()
        trace.collect_updates()
        trace.release()
        value = float(loss.detach())
        self.step += 1
        self.loss_history.append(value)
        payload = self._payload(trace, decode(rows[0]))
        payload["loss"] = value
        return payload

    def generate(self, text: str, max_new: int, temperature: float) -> dict:
        ids = encode(text, self.cfg.max_seq, add_eos=False)
        if len(ids) >= self.cfg.max_seq:
            raise ValueError(
                f"The prompt already uses all {self.cfg.max_seq} positions. Leave room for a new token."
            )
        max_new = max(1, min(max_new, self.cfg.max_seq - len(ids)))
        cache = CacheStack(self.cfg.n_layers)
        frames: list[dict] = []
        full_ids = list(ids)
        current = list(ids)
        produced: list[int] = []
        with torch.no_grad():
            while True:
                labels = labels_for(current)
                trace = self._trace("generate", labels)
                self._tokenize(trace, current, labels, decode(full_ids))
                logits = self.model(torch.tensor([current]), trace, labels, cache)
                room = self.cfg.max_seq - len(full_ids)
                picked = None
                if room > 0 and len(produced) < max_new:
                    picked = sample_token(logits[:, -1], temperature, trace, self.sample_rng)
                payload = self._payload(trace, decode(full_ids))
                payload["label"] = "prompt" if not produced else LABELS[current[0]]
                payload["picked"] = None if picked is None else {"id": picked, "label": LABELS[picked]}
                frames.append(payload)
                if picked is None or picked == EOS:
                    if picked == EOS:
                        full_ids.append(picked)
                    break
                full_ids.append(picked)
                produced.append(picked)
                if len(full_ids) >= self.cfg.max_seq:
                    break
                current = [picked]
        return {
            "mode": "generate",
            "param_count": self.cfg.param_count(),
            "temperature": temperature,
            "prompt": labels_for(ids),
            "sequence": labels_for(full_ids),
            "text": decode(full_ids),
            "frames": frames,
            "step": self.step,
            "loss_history": self.loss_history[-200:],
        }

    def _trace(self, mode: str, labels: list[str]) -> Trace:
        self._runs += 1
        return Trace(mode, self.specs, f"{mode}-{self._runs}", labels)

    def _tokenize(self, trace: Trace, ids: list[int], labels: list[str], text: str) -> None:
        trace.record(
            "tokenizer",
            {"ids": (torch.tensor(ids), "activation")},
            meta={
                "text": text,
                "tokens": labels,
                "pieces": [{"label": labels[i], "id": int(ids[i])} for i in range(len(ids))],
            },
        )

    def _payload(self, trace: Trace, text: str) -> dict:
        data = trace.to_dict()
        data.update(
            {
                "param_count": self.cfg.param_count(),
                "text": text,
                "step": self.step,
                "loss_history": [round(value, 4) for value in self.loss_history[-200:]],
            }
        )
        return data
