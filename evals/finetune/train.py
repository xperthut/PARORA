#!/usr/bin/env python
# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-10
# =============================================================================
"""
S19: LoRA fine-tune with mlx-lm on build_dataset.py's rendered rows.

mlx-lm's own chat dataset would re-render the messages with the Hugging Face
template, which is not the text Ollama serves (see ollama_render.py). This
wrapper hands mlx-lm a dataset of the pre-rendered prompt + completion
tokens, with the prompt masked out of the loss, and otherwise runs the stock
`mlx_lm lora` trainer with lora.yaml (any CLI flag overrides it).

Rows longer than --max-seq-length are dropped, not truncated: mlx-lm cuts
from the end, which would remove the very completion being learned.

The loss runs lm_head only on the completion positions (completion_loss).
The stock loss runs it on every position: for a 12k-token prompt this is a
12k x 152k-vocab matmul of about 6.6 TFLOP, plus its backward, all for
positions the mask then zeroes. A GPU kernel that long trips macOS's GPU
watchdog while the display is in use ("Command buffer execution failed:
Impacting Interactivity"), which killed run 1 on its first step. The loss
value is the same. main() also sets MLX_MAX_OPS_PER_BUFFER=1 for the same
watchdog.

Those make the watchdog rarer, not impossible, so the trainer is our own
loop (resumable_train: the stock compiled step) that saves a resume point
every 16 iters; train_loop.sh restarts it after a crash. A resumed run is
bit-identical to one that never stopped (stress test: 4 longest rows, a real
watchdog crash plus a kill -9, adapters max diff 0.0).

    bash evals/finetune/train_loop.sh          # normal use: restarts on crash
    ~/miniconda3/envs/parora-ft/bin/python evals/finetune/train.py \
        --data evals/finetune/work/data --adapter-path evals/finetune/work/adapters/run1
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


class RenderedDataset:
    """(tokens, prompt_length) per row; mlx-lm masks tokens before the offset."""

    longest_completion = 0      # over every dataset built; sizes completion_loss

    def __init__(self, data, tokenizer, max_len):
        self.rows, self.dropped = [], 0
        for d in data:
            p = tokenizer.encode(d["prompt_text"])
            c = tokenizer.encode(d["completion_text"])
            if len(p) + len(c) > max_len:
                self.dropped += 1
                continue
            self.rows.append((p + c, len(p)))
            RenderedDataset.longest_completion = max(RenderedDataset.longest_completion, len(c))

    def process(self, d):
        return d

    def __getitem__(self, i):
        return self.rows[i]

    def __len__(self):
        return len(self.rows)


def completion_loss(model, batch, lengths):
    """mlx-lm's default_loss, with lm_head applied only where the mask is on.

    The step is mx.compile'd, so the slice cannot depend on a value read back
    from the GPU: gather a fixed K positions from offset-1 on (K = longest
    completion, rounded up) and mask the ones past the row's end. Same
    positions as default_loss: target t counts when offset <= t+1 <= length.
    """
    import mlx.core as mx
    import mlx.nn as nn

    k = -(-(RenderedDataset.longest_completion + 1) // 128) * 128
    inputs, targets = batch[:, :-1], batch[:, 1:]
    h = model.model(inputs)
    n = targets.shape[1]
    idx = lengths[:, 0:1] - 1 + mx.arange(k)[None]
    valid = idx <= lengths[:, 1:] - 1
    idx = mx.clip(idx, 0, n - 1)
    hs = mx.take_along_axis(h, mx.broadcast_to(idx[..., None], (*idx.shape, h.shape[-1])), axis=1)
    tg = mx.take_along_axis(targets, idx, axis=1)
    if model.args.tie_word_embeddings:
        logits = model.model.embed_tokens.as_linear(hs)
    else:
        logits = model.lm_head(hs)
    ce = nn.losses.cross_entropy(logits, tg) * valid
    ntoks = valid.sum()
    return ce.astype(mx.float32).sum() / ntoks, ntoks


ATTN_CHUNK = int(os.environ.get("PARORA_FT_ATTN_CHUNK", "1024"))   # 0 = off


def chunked_attention(stock):
    """Causal self-attention in query blocks of ATTN_CHUNK, during training only.

    One fused attention kernel over a 12k-token row (and its backward) runs
    long enough to trip the GPU watchdog when the user is at the machine.
    Block i attends to keys [0, end_i) under a causal mask: the same
    result, as several shorter kernels. Inference (a KV cache) and short rows
    go to the stock function.
    """
    import mlx.core as mx

    def sdpa(queries, keys, values, cache, scale, mask, sinks=None):
        n = queries.shape[2]
        if not ATTN_CHUNK or cache is not None or sinks is not None or n <= ATTN_CHUNK \
                or not (isinstance(mask, str) and mask == "causal") or keys.shape[2] != n:
            return stock(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)
        out = []
        for s in range(0, n, ATTN_CHUNK):
            e = min(s + ATTN_CHUNK, n)
            # "causal" with fewer queries than keys aligns bottom-right:
            # query s+i sees keys 0..s+i. (An explicit arange mask here gave
            # wrong training losses inside the compiled step.)
            out.append(mx.fast.scaled_dot_product_attention(
                queries[:, :, s:e], keys[:, :, :e], values[:, :, :e], scale=scale, mask="causal"))
        return mx.concatenate(out, axis=2)

    return sdpa


CKPT_EVERY = int(os.environ.get("PARORA_FT_CKPT_EVERY", "16"))    # iters between resume points
SEED = {"seed": 0}                                                  # lora.yaml's, set in main()


def _say(msg):
    print(msg, flush=True)


def _save_resume(rdir, model, optimizer, it, trained_tokens):
    """Write a resume point atomically: files go to ckpt-<it>/, then meta.json
    (replaced in one rename) points at it. A crash mid-save leaves the old
    pointer and the old directory intact."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    sub = f"ckpt-{it:07d}"
    d = rdir / sub
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    mx.save_safetensors(str(d / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    mx.save_safetensors(str(d / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
    tmp = rdir / "meta.json.tmp"
    tmp.write_text(json.dumps({"it": it, "trained_tokens": trained_tokens, "dir": sub}))
    os.replace(tmp, rdir / "meta.json")
    for old in rdir.iterdir():
        if old.is_dir() and old.name != sub:
            shutil.rmtree(old, ignore_errors=True)
        elif old.name.startswith("._"):         # exFAT AppleDouble sidecars
            old.unlink(missing_ok=True)


def _load_resume(rdir, model, optimizer):
    """Restore adapters + optimizer state from the last resume point.
    Returns (it, trained_tokens); (0, 0) when there is none."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    meta_file = rdir / "meta.json"
    if not meta_file.exists():
        return 0, 0
    meta = json.loads(meta_file.read_text())
    d = rdir / meta["dir"]
    want = dict(tree_flatten(model.trainable_parameters()))
    got = mx.load(str(d / "adapters.safetensors"))
    if set(got) != set(want):
        raise SystemExit(f"resume: adapter keys in {d} do not match the model (other lora.yaml?)")
    for k, v in got.items():
        if v.shape != want[k].shape:
            raise SystemExit(f"resume: {k} is {v.shape} in {d}, model wants {want[k].shape}")
    model.load_weights(list(got.items()), strict=False)
    ost = mx.load(str(d / "optimizer.safetensors"))
    # tree_unflatten rebuilds model.layers as a list with {} for the frozen
    # layers; init() then keeps every non-empty entry and marks it initialized.
    optimizer.state = tree_unflatten(list(ost.items()))
    optimizer.init(model.trainable_parameters())
    if set(dict(tree_flatten(optimizer.state))) != set(ost):
        raise SystemExit(f"resume: optimizer state in {d} does not match the model")
    mx.eval(model.parameters(), optimizer.state)
    return meta["it"], meta.get("trained_tokens", 0)


def resumable_train(model, optimizer, train_dataset, val_dataset=None, args=None,
                    loss=completion_loss, training_callback=None, **_):
    """mlx-lm's trainer.train with the same compiled step, plus resume points.

    Every CKPT_EVERY iters at an optimizer-update boundary (no partial
    gradients pending) it saves adapters, optimizer state (incl. step, so the
    lr schedule continues) and the iter to <adapter_path>/resume/; on start
    it loads them and skips the batches already trained. The batch order is a
    pure function of (seed, epoch), and mx.random is reseeded at every resume
    point, so a resumed run sees the same rows and dropout masks as one that
    never stopped.
    """
    import time
    from functools import partial

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.nn.utils import average_gradients
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.tuner import trainer
    from mlx_lm.utils import maybe_set_recommended_wired_limit

    maybe_set_recommended_wired_limit()
    seed = SEED["seed"]
    adapter_file = Path(args.adapter_file)
    rdir = adapter_file.parent / "resume"
    meta_file = rdir / "meta.json"
    if meta_file.exists() and json.loads(meta_file.read_text()).get("done"):
        _say(f"already finished ({meta_file} says done); delete {rdir} to train again")
        return
    accum = args.grad_accumulation_steps
    if CKPT_EVERY % accum:
        raise SystemExit(f"PARORA_FT_CKPT_EVERY={CKPT_EVERY} must be a multiple of "
                         f"grad_accumulation_steps={accum}")

    start, trained_tokens = _load_resume(rdir, model, optimizer)
    if start:
        _say(f"resume from iter {start} (optimizer step {int(optimizer.step)}, "
             f"{trained_tokens} trained tokens)")
    mx.random.seed(seed * 1_000_003 + start)

    if args.grad_checkpoint:
        trainer.grad_checkpoint(model.layers[0])
    loss_value_and_grad = nn.value_and_grad(model, loss)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(batch, prev_grad, do_update):
        (lvalue, toks), grad = loss_value_and_grad(model, *batch)
        if prev_grad is not None:
            grad = tree_map(lambda x, y: x + y, grad, prev_grad)
        if do_update:
            grad = average_gradients(grad)
            if accum > 1:
                grad = tree_map(lambda x: x / accum, grad)
            optimizer.update(model, grad)
            grad = None
        return lvalue, toks, grad

    def batches():
        # One stock iterate_batches per epoch, seeded per epoch: it seeds
        # numpy and draws the permutation before its first yield, so nothing
        # else (validation) can shift the order.
        epoch = 0
        while True:
            yield from trainer.iterate_batches(dataset=train_dataset, batch_size=args.batch_size,
                                               max_seq_length=args.max_seq_length, seed=seed + epoch)
            epoch += 1

    # Validation on a fixed subset (the stock one draws a new one each check).
    val_batches = partial(trainer.iterate_batches, seed=seed)

    def save_adapters(it):
        w = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(adapter_file), w)
        if it is not None:
            mx.save_safetensors(str(adapter_file.parent / f"{it:07d}_adapters.safetensors"), w)

    data = batches()
    for _ in range(start):
        next(data)
    model.train()
    grad_accum = None
    for it in range(start + 1, args.iters + 1):
        batch = next(data)
        if val_dataset and ((it == 1 and not start) or it % args.steps_per_eval == 0
                            or it == args.iters):
            tic = time.perf_counter()
            val_loss = trainer.evaluate(model=model, dataset=val_dataset, loss=loss,
                                        batch_size=args.batch_size, num_batches=args.val_batches,
                                        max_seq_length=args.max_seq_length,
                                        iterate_batches=val_batches)
            model.train()
            _say(f"{it} val {val_loss:.4f} ({time.perf_counter() - tic:.0f} s)")

        tic = time.perf_counter()
        lvalue, toks, grad_accum = step(batch, grad_accum, it % accum == 0)
        mx.eval(state, lvalue, toks, grad_accum)
        trainer._clear_cache(args.clear_cache_threshold)
        dt = time.perf_counter() - tic
        toks = toks.item()
        trained_tokens += toks
        try:
            lr = optimizer.learning_rate.item()
        except Exception:
            lr = float("nan")
        _say(f"{it} train {lvalue.item():.4f} lr {lr:.3e} tok/s {toks / dt:.1f} "
             f"s/it {dt:.1f} peak {mx.get_peak_memory() / 1e9:.1f} GB")

        if it % args.steps_per_save == 0:
            save_adapters(it)
            _say(f"{it} saved {adapter_file.parent / f'{it:07d}_adapters.safetensors'}")
        if it % CKPT_EVERY == 0 and it % accum == 0 and it < args.iters:
            _save_resume(rdir, model, optimizer, it, trained_tokens)
            mx.random.seed(seed * 1_000_003 + it)

    save_adapters(None)
    rdir.mkdir(parents=True, exist_ok=True)
    tmp = rdir / "meta.json.tmp"
    tmp.write_text(json.dumps({"it": args.iters, "trained_tokens": trained_tokens, "done": True}))
    os.replace(tmp, meta_file)
    for old in rdir.iterdir():
        if old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
    _say(f"done: {args.iters} iters, {trained_tokens} trained tokens, {adapter_file}")


def main():
    # Commit every op in its own Metal command buffer. Even with
    # completion_loss, MLX's default batching of ops into a buffer still
    # tripped the watchdog at iter ~20 of run 1. On the 4 longest rows the
    # cost is nil (265 s vs 262 s), with identical losses.
    os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1")
    from mlx_lm import lora
    from mlx_lm.tuner import datasets

    max_len = 16384
    for i, a in enumerate(sys.argv):
        if a == "--max-seq-length":
            max_len = int(sys.argv[i + 1])
    stock = datasets.create_dataset

    def create(data, tokenizer, config):
        if data and "prompt_text" in data[0]:
            ds = RenderedDataset(data, tokenizer, max_len)
            print(f"  {len(ds)} rows" + (f", {ds.dropped} over {max_len} tokens dropped"
                                         if ds.dropped else ""))
            return ds
        return stock(data, tokenizer, config)

    datasets.create_dataset = create
    from mlx_lm.models import qwen2
    qwen2.scaled_dot_product_attention = chunked_attention(qwen2.scaled_dot_product_attention)
    lora.train = resumable_train
    stock_train_model = lora.train_model

    def train_model(args, *a, **kw):
        SEED["seed"] = args.seed
        return stock_train_model(args, *a, **kw)

    lora.train_model = train_model
    if "-c" not in sys.argv and "--config" not in sys.argv:
        sys.argv[1:1] = ["--config", str(HERE / "lora.yaml")]
    lora.main()


if __name__ == "__main__":
    main()
