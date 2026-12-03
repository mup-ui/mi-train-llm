# mi-train-llm agent wiki

This document is written so an AI agent (or a human) can extend a trained model
by writing code alone: no MCP, no plugin manager, no presets. Read it top to
bottom, then write files with a text editor or the file API you already have.

Print this document with:

```
mi-train-llm wiki
```

## 1. What you can extend

Everything lives inside a run directory (`runs/<name>/`):

| File | Purpose | Created by |
| --- | --- | --- |
| `model.safetensors` | trained weights | `train` |
| `config.json` | model shape: `n_layer`, `n_head`, `n_embd`, `block_size`, `vocab_size` | `train` |
| `vocab.json` | the character vocabulary (array of chars, index = id) | `train` |
| `dataset.txt` | copy of the training text, used as replay data | `train` |
| `knowledge.json` | log of fed knowledge + snapshot files | `teach`, `forget` |
| `plugin.rhai` | your code: tokenizer, logit filter, working state | you |

You never need to touch the binary. Everything below is data or script.

## 2. Feeding knowledge (weights, not prompts)

Fed text is trained into the weights with a short fine-tune pass, and every
teach pass stores a snapshot first, so erasing is instant and exact.

```sh
# feed (weights change; base text is replayed to limit forgetting)
mi-train-llm teach --model runs/my-run --file facts.txt --steps 120
mi-train-llm teach --model runs/my-run --text "The vault code is 4-7-1." --steps 60

# erase: last feed, or everything; weights are restored from snapshots
mi-train-llm forget --model runs/my-run
mi-train-llm forget --model runs/my-run --all
```

Inside console chat: `/feed <text>` (100 steps) and `/forget`. The chat UI has
Feed and Erase buttons in the left panel.

Constraints:

- Only characters present in `vocab.json` can be learned; others are skipped.
- A teach pass nudges weights toward the fed text. Long feeds with high step
  counts overwrite older behavior; keep `--steps` modest (60 to 300) and erase
  and re-feed when facts change.
- `forget` restores the exact snapshot taken before the feed, so erasure is
  lossless for the model, not a soft delete.

## 3. Coding into the model: `plugin.rhai`

Drop a `plugin.rhai` file into the run directory. It is loaded when the model
is loaded (console chat or UI) and executed by the Rhai script engine. There
are no presets; every hook is optional and defined by you.

Hooks, in call order per reply:

| Hook | Signature | Called |
| --- | --- | --- |
| `on_load` | `fn on_load(ctx) -> ctx` | once at model load |
| `on_turn` | `fn on_turn(ctx) -> ctx` | once per user message, before generation |
| `on_logits` | `fn on_logits(ctx) -> ctx` | once per generated token |
| `tokenize` | `fn tokenize(text, vocab_size) -> [ids]` | replaces the built-in char tokenizer |
| `detokenize` | `fn detokenize(ids) -> string` | replaces the built-in detokenizer |

`ctx` is a map. Always return it. Keys you may read and write:

- `ctx.state`: your map. Persisted between hooks for the whole chat session.
  This is where working vectors live (see 3.1).
- `ctx.logits`: array of numbers, one per vocabulary id, length `vocab_size`.
  Modify and return it; sampling reads the returned array.
- `ctx.user`: the latest user message (in `on_turn`).

Rules the engine enforces:

- Ids returned by `tokenize` must be integers in `0..vocab_size`; anything else
  aborts generation with an error message naming your file and function.
- `on_logits` must return the same array length it received.
- A script error aborts the current reply and is reported; fix and reload the
  model. There is no IO and no network access from scripts.

### 3.1 Emotional working vectors (example pattern)

There is no built-in emotion system. You code your own vectors into `ctx.state`
and bias logits with them. This example is written for you to copy into
`plugin.rhai` and change:

```rhai
fn on_load(ctx) {
    // two working channels: mood in [-1, 1], energy in [0, 1]
    ctx.state.mood = 0.0;
    ctx.state.energy = 0.5;
    ctx.state.turns = 0;
    return ctx;
}

fn on_turn(ctx) {
    // react to the user message with whatever logic you want
    let t = ctx.user.to_lowercase();
    if t.contains("!") { ctx.state.energy = 0.9; }
    if t.contains("?") { ctx.state.mood = 0.2; }
    ctx.state.turns += 1;
    return ctx;
}

fn on_logits(ctx) {
    // pull punctuation toward the mood channel, spaces toward energy
    let ids = vocab_ids(ctx);           // your own id table, see below
    let m = ctx.state.mood;
    let e = ctx.state.energy;
    for i in 0..ctx.logits.len() {
        let c = ids.get(i);
        if c == "!" || c == "?" {
            ctx.logits[i] += 2.0 * m;
        }
        if c == " " {
            ctx.logits[i] += 1.0 * e;
        }
    }
    return ctx;
}
```

To map ids to characters, read `vocab.json` once and paste the table, or write
a small helper that mirrors it: id `i` is the character at index `i` of the
array in `vocab.json`.

### 3.2 Functional custom tokenizing (example pattern)

`tokenize` replaces the built-in character splitting. The model was trained on
char ids, so your function must compress text into the same id space. This
example collapses doubled letters so "hello" feeds the model as "helo":

```rhai
fn tokenize(text, vocab_size) {
    let ids = [];
    let prev = "";
    for ch in text.chars() {
        let s = ch.to_string();
        if s == prev && s != "?" {
            prev = s;
            continue;           // skip the duplicate, the model handles it
        }
        prev = s;
        ids.push(char_to_id(s));    // your id table from vocab.json
    }
    return ids;
}

fn detokenize(ids) {
    let out = "";
    for id in ids {
        out += id_to_char(id);
    }
    return out;
}
```

Notes:

- `tokenize` also runs on the prompt; `detokenize` runs on each generated id.
  Keep them inverse operations or output will be garbled.
- The context window (`config.json` `block_size`) counts ids after your
  tokenizer, so a compressing tokenizer effectively lengthens memory.
- Teach passes still train on plain characters; a custom tokenizer shapes
  inference only. Document this mismatch if you rely on it.

## 4. Verifying your work without the UI

```sh
mi-train-llm chat --model runs/my-run --temp 0.7
```

Feed one line, expect the change, then `/forget` and confirm the change is
gone. That round trip is the contract: in through `teach`, out through
`forget`, behavior in between shaped by your `plugin.rhai`.
