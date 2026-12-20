"""Shape, parameter, mask, and learning checks for the nano model."""

import json

import torch

from mini_llm.catalog import pipeline
from mini_llm.config import NANO
from mini_llm.engine import Engine
from mini_llm.lesson import build_lesson


def _ids(run: dict, skip: set[str] | None = None) -> list[str]:
    skip = skip or set()
    return [event["module"] for event in run["events"] if event["module"] not in skip]


def main() -> None:
    engine = Engine()
    expect = NANO.param_count()
    assert expect == 116, expect
    counted = sum(p.numel() for p in engine.model.parameters())
    assert counted == 116, counted
    report = engine.model.weight_report()
    assert sum(row["params"] for row in report) == 116

    catalog = [spec.module for spec in pipeline(NANO)]
    lesson = build_lesson()
    assert _ids(lesson) == catalog, _ids(lesson)
    json.dumps(lesson)

    forward = engine.forward_text("abbc")
    assert _ids(forward) == [module for module in catalog if module not in {"loss", "sampler"}]
    softmax = next(event for event in forward["events"] if event["module"].endswith("attn.softmax"))
    row0 = softmax["tensors"]["out"]["values"][0][0][0]
    assert row0[0] > 0.99, row0
    assert all(value is None or value < 1e-5 for value in row0[1:])
    json.dumps(forward)

    trained = engine.train_steps(40)
    assert "loss" in _ids(trained)
    assert "sampler" not in _ids(trained)
    assert engine.loss_history[-1] < engine.loss_history[0] - 0.5, engine.loss_history[-1]
    start, end = engine.loss_history[0], engine.loss_history[-1]

    engine.reset()
    generated = engine.generate("a", max_new=3, temperature=0.0)
    assert generated["frames"], generated
    assert generated["frames"][0]["events"][-1]["module"] == "sampler"
    cache_modules = [
        event
        for frame in generated["frames"]
        for event in frame["events"]
        if event["module"].endswith("attn.cache")
    ]
    assert cache_modules[0]["meta"]["cached_before"] == 0
    if len(cache_modules) > 1:
        assert cache_modules[1]["meta"]["cached_before"] >= 1

    logits = engine.model(torch.tensor([[0, 2, 2, 1]]), engine._trace("probe", ["BOS", "a", "a", "EOS"]), ["BOS", "a", "a", "EOS"])
    assert tuple(logits.shape) == (1, 4, 8)
    print(f"ok  params={counted}  loss {start:.3f} -> {end:.3f}  modules={len(catalog)}")


if __name__ == "__main__":
    main()
