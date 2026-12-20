"""Eight-token alphabet: start, end, and six symbols."""

LABELS = ["BOS", "EOS", "a", "b", "c", "d", "e", "f"]
BOS = 0
EOS = 1
CONTENT = list(range(2, len(LABELS)))
CHAR_TO_ID = {label: i for i, label in enumerate(LABELS) if len(label) == 1}


def labels_for(ids: list[int]) -> list[str]:
    return [LABELS[i] for i in ids]


def encode(text: str, max_seq: int, add_eos: bool) -> list[int]:
    chars: list[int] = []
    for ch in text.lower():
        if ch in CHAR_TO_ID:
            chars.append(CHAR_TO_ID[ch])
        elif ch.isspace():
            continue
        else:
            known = " ".join(sorted(CHAR_TO_ID))
            raise ValueError(f"Unknown character {ch!r}. This alphabet is: {known}")
    ids = [BOS, *chars]
    if add_eos and len(ids) < max_seq and ids[-1] != EOS:
        ids.append(EOS)
    if len(ids) > max_seq:
        ids = ids[:max_seq]
    if len(ids) < 2:
        raise ValueError("Type at least one symbol: a b c d e f")
    return ids


def decode(ids: list[int]) -> str:
    return "".join(LABELS[i] for i in ids if i not in (BOS, EOS))
