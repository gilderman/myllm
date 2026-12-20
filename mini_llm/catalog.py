"""Names, formulas, and picture kinds for every part of the model.

The visualizer builds its map from this list. Adding a part means adding a spec
and recording a trace under the same id.
"""

from dataclasses import dataclass

from mini_llm.config import Config


@dataclass(frozen=True)
class Spec:
    module: str
    title: str
    group: str
    visual: str
    role: str
    formula: str
    why: str = ""
    points: tuple[str, ...] = ()
    real_model: str = ""
    real_model_href: str = ""
    icon: str = ""


def pipeline(cfg: Config) -> list[Spec]:
    specs: list[Spec] = []

    def add(
        module: str,
        title: str,
        group: str,
        visual: str,
        role: str,
        formula: str,
        why: str,
        points: tuple[str, ...] = (),
        real_model: str = "",
        real_model_href: str = "",
    ) -> None:
        specs.append(
            Spec(module, title, group, visual, role, formula, why, points, real_model, real_model_href)
        )

    add(
        "tokenizer",
        "Tokenizer",
        "Input",
        "tokens",
        "The model cannot work with letters. This step looks each piece up in a short fixed list and writes down that piece's number. Everything after this uses those numbers.",
        "each piece becomes its number in the list",
        "Later steps add and multiply. Letters cannot be added. Turning each piece into a number gives the model something it can calculate with.",
        (
            "The list has eight pieces: BOS, EOS, and the letters a through f.",
            "BOS means the text is starting. EOS means the text is ending.",
            "BOS is number 0, EOS is 1, a is 2, and b is 3.",
            "The lesson text abb becomes 0, 2, 3, 3. The first 0 is the start mark.",
        ),
    )
    add(
        "embed",
        "Embedding",
        "Input",
        "lookup",
        "Each number from the tokenizer copies one row of a table. That row is four numbers the model can change while learning. Those four numbers are how this token is represented from here on. Nothing is multiplied yet.",
        "copy the table row that belongs to this token",
        "A token's number is only a name tag. The model needs a small bundle of numbers for that token, so a and b can be treated differently, and so learning can change what each token means.",
        (
            "The table has one row for each of the eight tokens, and four numbers in each row.",
            "Token a copies the row for a. If b appears twice, that same row is copied twice.",
            "The four copied rows leave together, one row for each position.",
            "The lesson table is filled in by hand so the copy is easy to see. In training these numbers start random and change from the mistakes.",
            "Lesson uses abb: shape [1, 4, 4]. Train uses six rows at once (aaaaaaa, bbbbbbb, …): shape [6, 8, 4]. The list on the left only picks which module to inspect; it does not switch you to abb.",
        ),
    )

    for i in range(cfg.n_layers):
        attn = "Attention" if cfg.n_layers == 1 else f"Block {i + 1} · attention"
        mlp = "Feed-forward" if cfg.n_layers == 1 else f"Block {i + 1} · feed-forward"
        p = f"block.{i}"
        rms_formula = "make the row a steady size, then let each slot grow or shrink"
        rms_role = (
            "Each token is a row of four numbers. This step gives that row a steady size. "
            "It finds how big the row is, divides every number by that size, then multiplies each slot by a learned amount. "
            "The pattern of the row stays. The overall size is reset."
        )
        rms_points = (
            "How big the row is: square each number, average those squares, then take the square root of that average. A tiny amount is added first so a row of zeros is safe.",
            "Dividing by that size keeps the row pointing the same way and stops one token from being huge just because its numbers are large.",
            "The learned amount is one number per slot, and every token uses the same four amounts.",
            "In this lesson the first attention amounts are 1, 1, 1, and 2, so the last slot of the start token is doubled.",
        )
        add(
            f"{p}.attn.rmsnorm",
            "RMSNorm",
            attn,
            "scale",
            rms_role,
            rms_formula,
            "One token's numbers can be much larger than another's. If that size swings freely, the next multiplies jump around. This step puts every token on a steady scale before attention reads it.",
            rms_points,
        )
        add(
            f"{p}.attn.q",
            "Query",
            attn,
            "matmul",
            "This token arrives as four numbers. A small table of learned numbers mixes them into four new numbers. Each new number is made the same way: pair the token's numbers with one table row, multiply the pairs, and add the results. The four new numbers are the query. They are the question this token will ask: what earlier information would help?",
            "one query number = multiply matching pairs, then add",
            "A token often needs help from tokens that came before it. The query is the question it asks. Later steps use that question to decide which earlier tokens to listen to.",
            (
                "Pairing means first with first, second with second, and so on.",
                "The table has four rows, so the query has four numbers.",
                "The query is not the letter itself. It is a rewritten list of numbers used only for looking back.",
                "In this lesson the table is set so the query comes out the same as the numbers that arrived. Training starts from random numbers.",
            ),
        )
        add(
            f"{p}.attn.k",
            "Key",
            attn,
            "matmul",
            "The same four numbers arrive again. A different learned table mixes them into two numbers. Those two numbers are the key: the label this token offers, so another token's question can tell whether this is a useful match.",
            "one key number = multiply matching pairs, then add",
            "A question needs something to match against. The key is what this token offers to that question.",
            (
                "This table has two rows, so each key has two numbers.",
                "Later, a query is compared with these keys. A strong match means the two lists agree.",
                "In this lesson the key is simply the first two numbers that arrived.",
            ),
        )
        add(
            f"{p}.attn.v",
            "Value",
            attn,
            "matmul",
            "The same four numbers arrive a third time. Another learned table mixes them into two numbers. Those two numbers are the value: the information this token can hand to a token that chooses to listen.",
            "one value number = multiply matching pairs, then add",
            "Finding a match is only half the job. After the model decides who to listen to, it still needs the information itself. The value is that information.",
            (
                "The value also has two numbers.",
                "Values are not used to decide the match. They are collected after the match is decided.",
                "In this lesson the value is simply the last two numbers that arrived.",
            ),
        )
        add(
            f"{p}.attn.rope",
            "RoPE",
            attn,
            "rotate",
            "A query or a key with two numbers can be drawn as an arrow. This step turns that arrow by an amount that depends on the token's place in the line. The arrow keeps its length. After the turn, the same two tokens match differently if they sit in different places.",
            "turn the query arrow and the key arrow by this token's place",
            "The same tokens in a different order can mean different things. The numbers alone do not know where a token sits. Turning the arrows lets a match depend on order.",
            (
                "The first token is not turned. Each later token is turned farther.",
                "The second token turns by about 57 degrees, the third by about 115, and the fourth by about 172.",
                "Queries and keys are turned. Values are left alone.",
                "This step has no learned numbers.",
            ),
        )
        add(
            f"{p}.attn.cache",
            "KV cache",
            attn,
            "cache",
            "The keys and values are saved. This lesson pass saves all four rows. When the model later writes one more token, the earlier rows can be reused, and only the new row has to be made.",
            "save every key and value made so far",
            "When the model writes the next token, the earlier tokens have not changed. Saving their keys and values avoids doing that work again.",
            (
                "Each saved row is one token's key and that token's value.",
                "This lesson has no earlier tokens, so every row is new.",
                "Saving does not change the numbers.",
            ),
        )
        add(
            f"{p}.attn.repeat",
            "Repeat keys",
            attn,
            "duplicate",
            "This model looks back in two ways at once. Those two looks are called heads. There is only one set of keys and one set of values. This step copies that set so both heads can read it.",
            "copy the one set of keys and values for both heads",
            "Attention could use one pass over the line, but two parallel passes often work better. Each pass is a head. Heads use different queries, so they can weigh earlier tokens differently and each build its own blend. This model still builds keys and values only once, then copies them so both heads can read the same labels and the same information.",
            (
                "Query already gave head 0 and head 1 separate questions. Repeat does not create the second head; it only duplicates keys and values.",
                "The copy is the same numbers, not a new calculation.",
                "Head 0 and head 1 both receive the same key rows and the same value rows.",
                "After Scores, softmax, and mix, each head has its own blend. Output projection joins those blends back into four numbers.",
            ),
            real_model=(
                "Production decoder models run the same attention pipeline: query, key, value, position turn, cache, "
                "then grouped-query broadcast when there are fewer key–value heads than query heads, then scores, mask, "
                "softmax, and the value mix. This lesson uses 2 query heads, 1 key–value head, and width 2; Llama-class "
                "models often use dozens of query heads, fewer key–value heads, and head width 64 or 128 over long "
                "contexts. The repeat is a broadcast copy in code, not a new matmul."
            ),
            real_model_href="https://arxiv.org/abs/2305.13245",
        )
        add(
            f"{p}.attn.scores",
            "Scores",
            attn,
            "grid",
            "Each query is compared with every key. The comparison multiplies matching numbers and adds them. A larger result means the two lists agree more. That result is then made a bit smaller, the same way for every pair, so the scores stay in a comfortable range. Each head ends with a small table of scores: one row for each asking token, one column for each token it might read.",
            "match score = multiply matching pairs, add, then shrink a little",
            "Before a token can borrow information, it needs a number for how well each earlier token matches its question. The score is that match.",
            (
                "For two numbers, the comparison is first times first, plus second times second.",
                "The shrink uses the square root of 2, about 1.41. Every score is divided by that.",
                "A row is one asking token. A column is one token it might read.",
                "Later tokens are still in this table. The next step blocks them.",
            ),
        )
        add(
            f"{p}.attn.mask",
            "Causal mask",
            attn,
            "mask",
            "A token may look at itself and at tokens before it. It may not look at a token that comes later. Those later scores are marked as blocked, so the next step will give them no share.",
            "a later token's score is blocked",
            "The model is learning to guess the next token, so it must not peek at the answer. Blocking later tokens forces each token to use only what came before, the same rule used when writing new text.",
            (
                "The start token may look only at itself.",
                "The last b may look at all four tokens.",
                "A blocked cell is marked so it cannot win a share.",
            ),
        )
        add(
            f"{p}.attn.softmax",
            "Softmax",
            attn,
            "bars",
            "One row of scores is turned into shares. Each allowed token gets a share, a higher score gets a larger share, and the shares add up to 1. A blocked token gets a share of 0. The shares say how much of each allowed token this position will take.",
            "turn one row of scores into shares that add up to 1",
            "Raw scores can be negative, and they are not yet portions of attention. Turning them into shares lets the next step take a little from one token and a lot from another.",
            (
                "First the largest allowed score is subtracted from the row. That keeps the next calculation from getting huge, and it does not change the shares.",
                "Each remaining score is turned into a positive amount. A bigger score becomes a bigger amount.",
                "Each amount is divided by the total, so the row adds up to 1.",
            ),
        )
        add(
            f"{p}.attn.mix",
            "Mix values",
            attn,
            "mix",
            "Each allowed value is multiplied by its share, and those scaled values are added together. The result is one blended pair of numbers: the information this token gathered from the tokens it was allowed to read.",
            "blend = each value times its share, then add",
            "Knowing who to listen to is not enough. This step collects the information, taking more from tokens with a large share and less from tokens with a small share.",
            (
                "The shares for one asking token add up to 1.",
                "A share of 0 leaves that value out. A share near 1 passes that value through.",
                "Each head makes its own blend. The next step joins the two blends.",
            ),
        )
        add(
            f"{p}.attn.out",
            "Output projection",
            attn,
            "matmul",
            "The two heads each made two numbers. They are placed side by side, so the token is four numbers again. A learned table mixes those four numbers into four new numbers. That result is the attention update, the change that will be added back onto the token.",
            "one update number = multiply matching pairs, then add",
            "The two heads each gathered their own blend. The rest of the model expects one list of four numbers. This step joins the blends and lets learned numbers combine what the heads found.",
            (
                "Head 0's two numbers become the first two slots. Head 1's two numbers become the last two slots.",
                "In this lesson the table leaves the joined numbers unchanged.",
            ),
        )
        add(
            f"{p}.attn.residual",
            "Residual add",
            attn,
            "add",
            "The token still has the four numbers it had at the start of attention. The attention update is added onto those numbers, slot by slot. The token keeps what it already knew, and the new information is written on top.",
            "new numbers = old numbers + attention update",
            "Attention should add what it found. If it replaced the token entirely, useful earlier information could be lost. Adding keeps both.",
            (
                "First slot plus first slot, second plus second, and the same for the other two.",
                "The numbers being added onto are the embedding rows, from before attention.",
            ),
        )
        add(
            f"{p}.mlp.rmsnorm",
            "RMSNorm",
            mlp,
            "scale",
            rms_role,
            rms_formula,
            "Attention changed the size of the numbers. The next maps work more steadily when each token is put back on an even scale, so this reset happens again.",
            rms_points,
        )
        add(
            f"{p}.mlp.gate",
            "Gate projection",
            mlp,
            "matmul",
            "This token's four numbers are mixed by a learned table into two numbers. Those two numbers are the gate. They will decide how much of the next result to keep. This step looks at this token only.",
            "one gate number = multiply matching pairs, then add",
            "After a token has gathered context from earlier tokens, it still needs to rethink its own numbers. The gate is a switch: keep this part, or turn it down.",
            (
                "Four numbers become two gate numbers.",
                "The gate is not the final result yet. The next steps bend it and use it to scale the candidate.",
                "In this lesson the gate is the first two numbers that arrived.",
            ),
        )
        add(
            f"{p}.mlp.up",
            "Up projection",
            mlp,
            "matmul",
            "The same four numbers are mixed by a second learned table into two other numbers. Those two numbers are the candidate: the content this token is offering. The gate will decide how much of it survives.",
            "one candidate number = multiply matching pairs, then add",
            "A switch needs something to let through. The candidate is that content.",
            (
                "The candidate also has two numbers.",
                "Gate and candidate are made from the same token, with two different tables.",
                "In this lesson the candidate is the last two numbers that arrived.",
            ),
        )
        add(
            f"{p}.mlp.silu",
            "SiLU",
            mlp,
            "curve",
            "Each gate number is bent on its own. A large positive number stays almost the same. A number near zero becomes smaller. A negative number is pushed toward zero. The bent gate is what will scale the candidate.",
            "bend each gate number",
            "A plain multiply treats every gate the same way and cannot make a sharp keep-or-drop choice. Bending the gate lets weak signals fade and strong positive signals pass.",
            (
                "The picture shows the bend as a curve. Each dot is one gate number of the selected token.",
                "This step has no learned numbers.",
            ),
        )
        add(
            f"{p}.mlp.mul",
            "Gate multiply",
            mlp,
            "gate",
            "Each bent gate number multiplies the candidate number in the same slot. If the gate is near 0, that part of the candidate is turned off. If the gate is near 1, that part passes.",
            "kept amount = bent gate times candidate",
            "The switch and the content have to meet. Multiplying lets the token keep the parts the gate allowed and turn down the parts the gate shut.",
            (
                "First slot times first slot, and second slot times second slot.",
            ),
        )
        add(
            f"{p}.mlp.down",
            "Down projection",
            mlp,
            "matmul",
            "The kept amount has two numbers, and the token's running list has four. A learned table turns the two numbers back into four. That result is the feed-forward update.",
            "one update number = multiply matching pairs, then add",
            "The kept amount is shorter than the token's list. This step writes the result back into four numbers, so it can be added onto the token.",
            (
                "In this lesson the first kept number goes to the first slot, the second goes to the second slot, and half of each goes to the last two slots.",
            ),
        )
        add(
            f"{p}.mlp.residual",
            "Residual add",
            mlp,
            "add",
            "The token still has the four numbers from after attention. The feed-forward update is added onto them, slot by slot. The result is the token that leaves this block.",
            "new numbers = old numbers + feed-forward update",
            "The feed-forward should add a correction. The token should keep the numbers it already had. Adding does both.",
            (
                "The numbers being added onto are the ones from after attention, not the rescaled rows that fed the gate.",
            ),
        )

    add(
        "final.rmsnorm",
        "Final RMSNorm",
        "Output",
        "scale",
        "The token's four numbers arrive from the block. They are given a steady size one last time, the same way as before, so the comparison with the vocabulary is not won just by being large.",
        rms_formula,
        "Before the model compares this token with the vocabulary, the numbers should sit on a steady scale. Otherwise a list could win just by being large.",
        (
            "The steps are the same as the earlier scale steps.",
            "In this lesson the last learned amounts are all 1, so they do not change the divided row.",
        ),
    )
    add(
        "lm_head",
        "LM head",
        "Output",
        "logits",
        "The token's four numbers are compared with every row of the embedding table. Each comparison multiplies matching numbers and adds them. The result is one score for each vocabulary token. A higher score means the model leans more toward that token as the next one.",
        "score for a token = multiply matching pairs, then add",
        "The model still holds four numbers, and the answer has to be a token. This step gives every token in the list a score, so the model can say which next token it leans toward.",
        (
            "There are eight vocabulary tokens, so each position gets eight scores.",
            "A score is not yet a chance. The next steps can turn scores into chances.",
            "The table is the same table used at the start. Those numbers are stored once.",
        ),
    )
    add(
        "loss",
        "Loss",
        "Training",
        "loss",
        "Each position is checked against the token that actually comes next. The scores are turned into chances. The loss is a wrongness number: it is small when the true next token got a high chance, and large when that chance was small. The training loss is the average of those wrongness numbers.",
        "wrongness grows when the true next token got a small chance",
        "Learning needs one number that says how wrong the guess was. Training then changes the learned numbers to make that wrongness smaller.",
        (
            "In this lesson, the start token should be followed by a, the first b should be followed by b, and the second b should be followed by b.",
            "The last position has no next token here, so it is not checked.",
            "If the true token had chance 1, the wrongness would be 0.",
        ),
    )
    add(
        "sampler",
        "Sampler",
        "Generate",
        "sample",
        "Writing new text uses the last position's scores. Temperature changes how strongly the favorite stands out. The scores become chances, and one token is picked from those chances.",
        "pick one token from the chances",
        "At the end the model has scores, and writing needs an actual next token. Picking one lets the text continue.",
        (
            "Temperature 1 leaves the scores as they are.",
            "A lower temperature makes the favorite more likely. A higher temperature spreads the chances out.",
            "The lesson uses temperature 1 and a fixed starting point for the pick, so the picture stays the same.",
        ),
    )
    from dataclasses import replace

    icons = {
        "tokenizer": "letters",
        "embed": "table",
        "final.rmsnorm": "scale",
        "lm_head": "scores",
        "loss": "target",
        "sampler": "pick",
    }
    real = {
        "tokenizer": "A real model does not use an eight-letter list. It splits text into pieces from a list of tens of thousands of pieces, and one word can become several pieces.",
        "embed": "A real model copies a much wider row, often thousands of numbers, and it keeps one row for every piece in that large list.",
        "block.0.attn.rmsnorm": "A real model does the same steady-size step. The row is much wider, so the same divide-and-scale touches many more slots.",
        "block.0.attn.q": "A real model builds a query the same way, by multiplying and adding. It does this for many heads, and each head is wider than the two numbers used here.",
        "block.0.attn.k": "A real model builds keys the same way. It often keeps fewer key heads than query heads, and each key is wider than two numbers.",
        "block.0.attn.v": "A real model builds values the same way. The value is still the information handed on after the match, only with more numbers in each head.",
        "block.0.attn.rope": "A real model usually turns the query and key the same way, using each token's place in the line. The arrows are wider, and the turn still leaves the length unchanged.",
        "block.0.attn.cache": "A real model saves keys and values the same way. It may keep thousands of earlier tokens, so the next token does not rebuild that whole past.",
        "block.0.attn.repeat": "A real model often has many query heads and fewer key and value heads. The copy is the same idea: each query head reads a shared key and value head. Llama-style models often use dozens of query heads and head width 64 or 128.",
        "block.0.attn.scores": "A real model compares queries and keys with the same multiply-and-add. The table is larger, because the line is longer and each head is wider.",
        "block.0.attn.mask": "A real model uses the same rule while writing: a token may read itself and earlier tokens, and it may not read a later token.",
        "block.0.attn.softmax": "A real model turns each score row into shares that add up to 1, the same way. A blocked later token still gets a share of 0.",
        "block.0.attn.mix": "A real model blends values by those shares the same way. Each head makes its own blend, and those blends are joined afterward.",
        "block.0.attn.out": "A real model joins the head blends and mixes them with a learned table, the same way. The table is much larger because the model width is much larger than 4.",
        "block.0.attn.residual": "A real model adds the attention update onto the token's current numbers, the same way, so the token keeps what it already held.",
        "block.0.mlp.rmsnorm": "A real model puts the row back on a steady size before the feed-forward, the same way. The row is wider than four numbers.",
        "block.0.mlp.gate": "A real feed-forward usually widens the token a lot, often to several times the model width. This model makes only two gate numbers, so the picture stays small enough to read.",
        "block.0.mlp.up": "A real model builds the candidate with a second wide table, the same idea as the gate. Here the candidate is only two numbers.",
        "block.0.mlp.silu": "Many real models bend the gate with this same curve. Some use a different bend. The point stays the same: weak gate numbers fade, and strong positive ones pass.",
        "block.0.mlp.mul": "A real model multiplies the bent gate by the candidate slot by slot, the same way, so the gate can keep or turn down each part.",
        "block.0.mlp.down": "A real model writes the kept numbers back to the model width with a learned table. Here that width is 4. In a real model it is much larger.",
        "block.0.mlp.residual": "A real model adds the feed-forward update onto the numbers from after attention, the same way.",
        "final.rmsnorm": "A real model does this last steady-size step too, on a much wider row, before the vocabulary comparison.",
        "lm_head": "A real model compares the token with every vocabulary row the same way. That list is usually tens of thousands of pieces, not eight.",
        "loss": "A real model uses the same wrongness idea: the true next piece should have received a high chance. The average is taken over many examples and many positions.",
        "sampler": "A real generator often keeps only the likeliest pieces before it picks, using a cutoff such as top-k or top-p. This sampler uses temperature and then picks from all eight tokens.",
    }
    filled = []
    for spec in specs:
        icon = icons.get(spec.module)
        if icon is None:
            tail = spec.module.rsplit(".", 1)[-1]
            icon = {
                "rmsnorm": "scale",
                "q": "query",
                "k": "key",
                "v": "value",
                "rope": "turn",
                "cache": "save",
                "repeat": "copy",
                "scores": "grid",
                "mask": "block",
                "softmax": "bars",
                "mix": "blend",
                "out": "join",
                "residual": "plus",
                "gate": "switch",
                "up": "widen",
                "silu": "curve",
                "mul": "times",
                "down": "shrink",
            }.get(tail, "dot")
        filled.append(replace(
            spec,
            icon=icon,
            real_model=real.get(spec.module, spec.real_model),
            real_model_href=spec.real_model_href or (
                "https://arxiv.org/abs/2305.13245" if spec.module.endswith("attn.repeat") else ""
            ),
        ))
    return filled


def specs_by_id(cfg: Config) -> dict[str, Spec]:
    return {spec.module: spec for spec in pipeline(cfg)}
