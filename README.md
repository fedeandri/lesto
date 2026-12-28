Lesto is a fast inference engine for Gemma 4 on Apple silicon Macs.

It is an independent project, developed and tested by one person. It is still before version 1.0, so settings can change between releases, and support is best effort. I built it to learn how inference engines work, and because I build AI text and voice agents and wanted a local alternative to OpenAI models, fast enough to replace them in those agents. It is Gemma 4 only for now because most of the agents I build for my clients speak Italian, and of the models I tested, Gemma 4 speaks the best Italian natively. I may add other models later, if I find one worth testing.

Project page: https://lestoengine.com/

Lesto starts from [mlx-serve](https://github.com/ddalcu/mlx-serve) by David Dalcu, a much broader project. I removed every other model family, media type and platform, then tuned what was left for Gemma 4 text. If you need images or other models, use mlx-serve or [mlx-lm](https://github.com/ml-explore/mlx-lm).

On an M4 Pro, one user at a time, Lesto 0.33.0 decoded Gemma 4 26B-A4B 12.9 to 30.9% faster than five other Mac engines at a 1k-token prompt, and 13.8 to 61.4% faster at 8k, without a drafter and all on the same standard 4-bit checkpoint (measured in December 2026).

- Runs offline, with no Python and no account, behind an HTTP API for chat, tool calls, JSON schemas and reasoning.
- Apple silicon Macs, M1 or later; tested on M3 Pro and M4 Pro. Download a binary for macOS 14 or later, or build from source.
- [A 4-bit checkpoint](https://huggingface.co/xpressionist/lesto-gemma-4-26b-a4b-text-4bit) made for it: closer to the source model than the standard 4-bit, and faster on Latin-script languages: plain decoding ran 5 to 6% faster on 0.33.0 (table below, separate runs).
- Text only, Gemma 4 only for now. A request with image, video or audio content gets an HTTP 400. [docs/changes-from-mlx-serve.md](docs/changes-from-mlx-serve.md) says what changed from mlx-serve 26.10.3.

## Speed

Lesto 0.33.0 with Gemma 4 26B-A4B, on 70 English and Italian conversations of three turns (`scripts/bench-sets/general-70`), prompts of about 1k, 8k and 16k tokens. One user at a time, greedy, on an M4 Pro with 20 GPU cores and 64 GB, macOS 26.7.2, measured 2026-12-27 (bench method 5):

| Lesto 0.33.0 | Decode tok/s, 1k / 8k / 16k | First text s, 1k / 8k / 16k | First text on later turns s, 1k / 8k / 16k |
|---|---:|---:|---:|
| Standard 4-bit checkpoint, plain | 87.7 / 81.9 / 77.9 | 1.10 / 9.25 / 17.99 | 0.23 / 0.29 / 0.36 |
| Standard 4-bit checkpoint + drafter | 115.3 / 103.2 / 91.1 | 1.10 / 9.31 / 18.01 | 0.23 / 0.30 / 0.36 |
| The checkpoint below, plain | 93.4 / 86.7 / 82.1 | 1.09 / 9.22 / 18.01 | 0.24 / 0.30 / 0.34 |
| The checkpoint below + drafter | 122.9 / 111.6 / 99.5 | 1.09 / 9.25 / 18.04 | 0.24 / 0.30 / 0.35 |

- Each number is a median: decode over all turns of that length whose reply has 64 tokens or more, first text over the first turns, which read the whole prompt. The two checkpoints were measured in separate runs and write different replies.
- **Same replies with the drafter:** on each checkpoint all 210 replies with the drafter are byte-identical to plain decoding.
- **How much faster with the drafter,** in paired runs with 95% intervals: on the checkpoint below 31.5% at 1k [28.6, 34.0], 26.2% at 8k [21.9, 29.5] and 18.7% at 16k [15.7, 22.1]; on the standard checkpoint 32.8% [29.7, 35.8], 25.7% [23.6, 30.3] and 14.5% [10.8, 19.3].

To run it yourself, and for the rules a published number follows: [docs/benchmark.md](docs/benchmark.md).

### Against other engines, December 2026

The other engines have not been measured on the conversations above. This comparison uses another prompt, a reading task over Chapter I of Charles Darwin's *On the Origin of Species* (bench method 2), one text and one question per prompt size, so its rows compare only with each other: 15 cold requests per prompt size for a 200-token reply, each engine with its default flags, one user at a time, and the standard 4-bit checkpoint unless the row says otherwise. Lesto ran without its drafter (`--no-drafter`), except in the first row. The drafter's speed depends on the text, so that row holds for this text and these questions; the table above measures the drafter over many conversations.

All engines were measured in one run on 2026-12-27, on the same machine and macOS: Lesto 0.33.0 and the latest releases of the others on that day.

| Engine | Decode tok/s, 1k / 8k | First text s, 1k / 8k | 200-token reply s, 1k / 8k | First text on later turns s, 1k / 8k |
|---|---:|---:|---:|---:|
| Lesto 0.33.0, with the checkpoint below + drafter | 123.6 / 112.5 | 1.22 / 8.01 | 2.84 / 9.82 | 0.18 / 0.21 |
| Lesto 0.33.0, with the checkpoint below | 93.6 / 87.8 | 1.22 / 7.96 | 3.35 / 10.23 | 0.18 / 0.21 |
| Lesto 0.33.0 | 88.7 / 83.2 | 1.22 / 8.06 | 3.47 / 10.45 | 0.18 / 0.21 |
| mlx-serve 26.12.6 | 78.6 / 67.8 | 1.30 / 8.45 | 3.84 / 11.34 | 0.19 / 0.24 |
| vllm-mlx 0.7.0 | 77.3 / 73.1 | 1.37 / 9.81 | 3.95 / 12.53 | 1.52 / 10.24 |
| mlx-vlm 0.8.6 | 76.7 / 72.8 | 1.37 / 9.83 | 3.97 / 12.57 | 1.51 / 10.23 |
| oMLX 0.8.9 | 69.9 / 51.5 | 1.51 / 9.49 | 4.36 / 13.35 | 0.41 / 0.59 |
| mlx-lm 0.32.2 | 67.7 / 60.5 | 1.42 / 10.30 | 4.35 / 13.64 | 0.23 / 0.27 |

Each engine loaded the MLX it ships with or was installed with: Lesto 0.32.3, oMLX 0.32.5, the other four 0.33.0.

On the same standard checkpoint, Lesto's lead is in decoding. It read a long prompt a little faster than mlx-serve: at 8k, Lesto showed first text 0.39 seconds sooner, and a whole 200-token reply took Lesto about 8% less time there. Several users at once were not measured.

A second launch of the whole benchmark, the following night, agreed with the first: at 1k Lesto 0.33.0 decoded at least 5% faster than each other engine in each of the 3 rounds of both launches. To run it yourself: [docs/benchmark.md](docs/benchmark.md).

## Drafter

With the [assistant drafter](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-assistant-bf16) Google ships for Gemma 4 26B-A4B (`mlx-community/gemma-4-26B-A4B-it-assistant-bf16`, about 0.87 GB, quantized to 4 bits at load), Lesto drafts tokens ahead and checks them with the full model, so decoding gets faster and every accepted token is the one the full model picks:

```bash
lesto serve --model <lesto checkpoint dir> --drafter <drafter dir>
```

Peak memory, on the checkpoint below with the drafter and every flag at its default, measured with 0.33.0 on an M4 Pro with 64 GB: 19.76 GB on a 16k prompt and 19.54 GB at 8k with the default 2,048-token prefill chunk. At an 8,192-token chunk, the default before 0.33.0, an earlier build peaked at 24.05 GB at 16k and 22.01 GB at 8k; there the first token with 2,048 came 0.6% later at 16k and level at 1k and 8k.

With a drafter loaded on that model, every request drafts by default, at block size 3 (two drafts a round; `--draft-block-size <n>` sets another), and these switches are on, each turned off with `<name>=0`:

- `LESTO_DRAFTER_FUSED_SEAMS`
- `LESTO_VERIFY_SEAMS`
- `LESTO_DEFERRED_TURN_CLEAR`
- `LESTO_DEFERRED_CACHE_COMMIT`
- `LESTO_DRAFTER_LAYERS_4BIT`
- `LESTO_DRAFTER_HEAD_4BIT`
- `LESTO_DRAFTER_HEAD_4BIT_FULL_VOCAB`: on a checkpoint without a Latin keep list, such as the standard 4-bit checkpoint, the drafter's tied head runs in 4 bits over the whole vocabulary; replies stay identical because the full model checks every drafted token (`LESTO_DRAFTER_HEAD_4BIT_FULL_VOCAB=0` turns it off)
- `LESTO_DRAFTER_LOW_RANK_HEAD`: the drafter's greedy draft scores every head row on 320 directions first, then only the 256 best rows with the served 4-bit head; the full model checks every drafted token, so replies stay identical. The directions are built into the binary, and a path as the switch's value reads others from a file: [docs/drafter-low-rank-head.md](docs/drafter-low-rank-head.md)
- `LESTO_DRAFTER_NO_SNAPSHOT` (a round the rollback can serve takes no cache snapshot; `LESTO_DRAFTER_NO_SNAPSHOT=0` turns it off)
- `LESTO_VERIFY_ROW_QMM`, `LESTO_VERIFY_ROW_MOE`, `LESTO_VERIFY_ROW_ATTN` and `LESTO_VERIFY_ROW_HEAD`: the check computes each drafted row exactly as decoding one token at a time would, so a drafting request's reply is the one its own token-by-token decode gives, with no token flipped by rounding
- `LESTO_VERIFY_ATTN_ROWS`, `LESTO_VERIFY_ROUTER_ROWS`, `LESTO_GATEUP_ROWS_SWAP` and `LESTO_VERIFY_QMV_ROWS`: the same exact check with fewer dispatches where the shapes allow (all rows' attention together, all rows routed in one call, a faster expert grid, and the projections of 2 or 3 rows in one multi-row kernel; any other block keeps one call a row), each row still bit for bit its own one-token step
- `LESTO_VERIFY_ATTN_PASS1_PAIRED`, `LESTO_GATEUP_ROWS_UNION` and `LESTO_DOWNRED_ROWS_SPLIT`: faster kernels for the check's 2- and 3-row blocks (the attention's first pass computes both query heads of a pair from one read of the cache, an expert two rows picked is read once for both, and the expert down projection spreads a row's experts over more of the GPU); each gives the bits of the kernel it replaces, and any other block keeps that kernel
- `LESTO_DRAFTER_LOOP_GUARD_PER_TOKEN`: a drafting round stops a repetition loop at the token where token-by-token decode would stop it

With these defaults a drafting request decodes its single rows on MLX's own one-row kernel, as a request without the drafter does. `LESTO_DECODE_LANES` (a drafting request decodes its single rows on the check's split-K kernel) serves only with `LESTO_VERIFY_QMV_ROWS=0`; it rounds a drafting request's sums in a different order from a request without the drafter, so the two can word a reply differently (133 of 210 replies on general text), and blind readers comparing the two found no loss of meaning (read with `LESTO_HEAD_SHORTLIST=1`).

A request opts out with `"enable_drafter": false`. A request that asks for logprobs, a grammar or a penalty never drafts. Without a drafter, or on another model, every switch above stays off (except `LESTO_GATEUP_ROWS_SWAP`, `LESTO_VERIFY_ATTN_PASS1_PAIRED`, `LESTO_GATEUP_ROWS_UNION` and `LESTO_DOWNRED_ROWS_SPLIT`, which act only inside the check and give the same bits either way).

Prompt lookup decoding (PLD, drafting from n-gram matches in the prompt and the reply) is off by default from 0.30.0; `--pld` turns it on, and a request can ask with `"enable_pld": true`. With no drafter loaded, replies with PLD on were found not identical to plain decoding on general text (122 of 210 identical), and the cause is under investigation, so it stays opt-in until a fix makes them identical. A request the drafter serves never uses PLD, so drafting requests are unaffected.

At two or more drafts a round (block size 3 and up) Lesto keeps drafting for the whole request: on this model that is faster overall with identical replies. At block size 2, if a request's per-draft acceptance rate falls below 0.50 after a warm-up of 10 verify rounds, Lesto stops drafting for the rest of it (`SPEC_GATE_WARMUP` from 1 to 64 overrides the warm-up). `LESTO_DRAFTER_NO_GATE=0` keeps that check at every block size (warm-up 5 above block size 2), and `=1` turns it off at every block size.

Two more switches are off by default, because they can change replies:

- `LESTO_HEAD_SHORTLIST=1` picks each token from a 2-bit scan of the output head, then rescores the best 64 at 4 bits. It is off by default and gives no gain with the drafter today: with the drafter, decoding on 0.33.0 is 0.7 to 1.0% slower with the switch than without it (general-70, 1k to 16k prompts, M4 Pro, measured 2026-12-27). It can change a reply. On public math and knowledge tests (GSM8K-Platinum, MMLU-ProX-Lite in English and Italian) it scores the same as without it, so it carries the Same quality label. Its 2-bit scan runs on MLX's `qmv_wide` kernel by default, with or without a drafter (`LESTO_HEAD_WIDE_ROWS=0` restores `qmv`).
- `LESTO_TOPK_SCHEDULE=<k1>:<n>:<k2>` (for example `8:16:6`) routes fewer experts per token after the first n reply tokens and changes some replies. With a drafter it changes more replies; use it only for measurements.

Draft-ahead is on by default where supported:

- `LESTO_DRAFT_AHEAD` is on by default (`LESTO_DRAFT_AHEAD=0` turns it off; when set, any value other than `1` turns it off). It works only for greedy requests without repetition, presence or frequency penalties, at block size 3, on GPUs whose Metal architecture name ends in `s` (the M4 Pro's class), with `LESTO_DECODE_ATTN_ONEROW` on (its default) and neither `MLX_SDPA_BLOCKS` nor `MLX_SDPA_D512_MIN_KL` set. It never runs with a quantized KV cache or `LESTO_DRAFTER_CACHE_VIEW_OFF=1`. Where it does not run, the switch changes nothing. At startup, when the switch is on, Lesto logs `[draft-ahead] on block=3` if the block size, GPU and switches allow the path, or `[draft-ahead] inactive: <reason>` if they rule it out; when the switch is off, neither line is logged. Draft-ahead now also covers 1 to 1,020 cached tokens before the check (up to 1,023 rows after it). `LESTO_DRAFT_AHEAD_SHORT=0` disables only this range (unset or exactly `1` enables it). Rounds at 1,021 to 1,023 skip draft-ahead; the existing route starts at 1,024. The drafter builds the next round's two drafts on the GPU right behind the full model's check, even with the sliding ring on. Lesto uses them only if the check confirms the expected position and next token. If Lesto cannot roll back after a partial acceptance, it discards the drafts and takes the usual restore and re-run path. Unused drafts cost extra GPU work. In the long range, masked sliding-window attention is not bit-identical to the usual unmasked call, so drafts and acceptance rates can differ. With the default switches, replies cannot change because only the full model's check picks tokens. A switch that already changes replies, such as `LESTO_TOPK_SCHEDULE`, can change more of them. An MLX error raised while the host builds or submits the drafts ahead fails the request like any other MLX error. A failure on the GPU side of the drafts' own command buffer still fails the request, like any other GPU failure.

On Gemma 4, with or without a drafter, the sliding-window layers keep only their last rows of key and value cache in a ring by default (keep plus one prefill chunk) instead of the whole context, so a cached conversation takes less memory, and the ring keeps the first 256 rows as a sink so a cached entry can still be restored on a later request.

On Gemma 4 26B-A4B, prompts are read in chunks of at most 2,048 tokens by default (other models keep 8,192). Automatic lowering on long contexts or tight memory can still step below 2,048, a trailing piece under 512 tokens still joins the chunk before it, and because floating-point rounding differs across chunk boundaries, some greedy replies change on prompts longer than one chunk. To restore 8,192-token chunks, pass `--prefill-chunk 8192` (still lowered on long contexts) or set `LESTO_PREFILL_CHUNK=8192` (not lowered on long contexts); both are still lowered to 1,024 while another reply is being written (unless `--prefill-decode-share 0` turns that sharing off) and to 256 for prompt logprobs.

With `--prefix-cache-disk`, Lesto uses the SSD prefix cache and leaves the ring off. If you also set `LESTO_SLIDING_RING=1`, the ring stays on and the disk tier stays off, as long as the model can run the ring; when it cannot, the ring stays off and the disk tier stays on, and the start-up log says which.

- `LESTO_SLIDING_RING=0` turns the sliding ring off and keeps the full key and value cache on every layer.
- `LESTO_SLIDING_RING_SINK=0` turns off the 256-row sink while keeping the ring on.
- `LESTO_ROUTER_SPLIT_PIN=1` (off by default) fixes the order in which the MoE router's projection sums its partial results on prefills of 64 or more rows, so that order no longer depends on the number of rows. Use it when comparing replies across different prefill lengths or cache splits; it may change replies.

## The checkpoint

Engine and checkpoint are developed together. [The checkpoint](https://huggingface.co/xpressionist/lesto-gemma-4-26b-a4b-text-4bit) is a 14.2 GB 4-bit quantization of Gemma 4 26B-A4B, in standard MLX format, with two changes:

- **Attention and dense layers rounded with more care.** They stay at 4 bits; the rounding weighs each input by how much it matters in sample text. On one next-token test against the source model, lower is closer: the standard 4-bit scores 0.308, this one 0.140, the 8-bit 0.023. The [card](https://huggingface.co/xpressionist/lesto-gemma-4-26b-a4b-text-4bit) has the counts and their limits.
- **A Latin-script output head.** Lesto scores only the output tokens whose text is Latin script, so it reads fewer weights for each token and decodes faster. It is on by default with this checkpoint. **Replies in other scripts need it off:** set `LESTO_LATIN_HEAD_OFF=1` for Russian, Chinese, Arabic, Greek, Vietnamese or emoji, or those replies come out wrong. It also leaves out some Latin letters, such as the Azerbaijani ə and the dotted letters used for Sanskrit names (ṣ, ṃ): in an English or Italian reply such a name can come out misspelled unless the head is off. The card lists what I checked.

## Install

The binary runs on macOS 14 or later and leaves out MLX's kernels for M5 chips; on an M5, build from source to get them. The 0.33.0 binary gave the same replies as the source build on an M4 Pro in all 24 turns I compared, 12 on each checkpoint. It is not signed with an Apple Developer ID, so a copy downloaded with a browser needs the `xattr` line:

```bash
curl -LO https://github.com/fedeandri/lesto/releases/latest/download/lesto-macos14-arm64.tar.gz
tar xzf lesto-macos14-arm64.tar.gz
cd lesto-macos14-arm64
xattr -dr com.apple.quarantine .
./zig-out/bin/lesto --version
```

Each release lists the tarball's SHA-256.

## Build

You need an Apple silicon Mac on macOS 26, Xcode 26.2 or later and [Homebrew](https://brew.sh) with CMake (`brew install cmake`). Xcode 26 ships the Metal compiler as a separate download, which the first build needs:

```bash
xcodebuild -downloadComponent MetalToolchain   # once
./scripts/fetch-zig.sh          # the pinned Zig into .zig-toolchain/
export PATH="$PWD/.zig-toolchain:$PATH"
scripts/build-mlx.sh            # the vendored MLX and mlx-c sources in lib/
zig build -Doptimize=ReleaseFast
```

The binary is `zig-out/bin/lesto` and needs macOS 26.2. The commands it knows are `serve`, `tune`, `clear-dense-ne`, `--help` and `--version`.

A build for macOS 14 is made on a macOS 26 Mac, in a separate copy of the tree where the first three commands above have run (the script needs `zig` on `PATH`): `scripts/build-macos14.sh <out-dir>` (Xcode 26.5 or later). It builds MLX itself and checks that the binary and its libraries target macOS 14.0.

## Run

Lesto loads MLX-format models. MLX conversions of Gemma 4 are published on [Hugging Face](https://huggingface.co/mlx-community); put each model's folder under one directory, for example `~/models`:

```bash
./zig-out/bin/lesto serve --model-dir ~/models --port 11234
```

`--model-dir <dir>` is that folder; the server discovers the models at start and loads one on the first request that names it. `--port` defaults to 11234. `lesto --help` lists every flag. `lesto --version` prints the Lesto version and the mlx-serve release it is based on.

**The server binds `0.0.0.0` by default**, so it is reachable from the local network. Use `--host 127.0.0.1` to keep it on the machine, and `--api-key <token>` to require a key; see [SECURITY.md](SECURITY.md).

Without `--model-dir`, Lesto discovers models under `~/.lesto/models`. Logs go to `~/.lesto/logs/lesto-<port>.log` and saved prefixes persist under `~/.lesto/kv-cache`.

**Updating?** Stop a background tune with `lesto tune --stop` before updating. Lesto refuses to start with an old environment switch set and prints its new `LESTO_*` name or marks it removed or unknown. It no longer reads the old folder. Before the first start, run `mv ~/.mlx-serve ~/.lesto` if the new folder does not exist. Copy it instead if you still run an older Lesto or mlx-serve on this Mac. `model-settings.json` names each model by its full path, so change the paths of models and drafters that moved with the folder; until then their settings are ignored. A table from an earlier `lesto tune` no longer matches this version: run `lesto tune` again, or `lesto tune --background` if you use the background tune.

`LESTO_KEEP_RESIDENT_S=<seconds>` (1 to 3600, off by default) asks Metal to keep the model's memory wired for that many seconds after the last inference request finishes. This requires at least 12 GB of RAM outside MLX's residency sets and 4 GB available; memory pressure or unloading the last model ends the hold early.

`LESTO_DENSE_ON_NE=1` (off by default; macOS 15 or later, Gemma 4 26B-A4B in 4 bits) runs each layer's dense part on the Neural Engine while a prompt of at least 800 new tokens is read, beside the experts on the GPU. It reads at most 2,048 tokens at a time, like the default, but a final piece under 512 tokens is read on its own, and neither a wider `--prefill-chunk`, tight memory nor a reply being written at the same time changes the size. Long contexts, a narrower `--prefill-chunk` and prompt logprobs still lower it.

- **First use:** Lesto builds 30 Core ML models from the checkpoint under `~/.lesto` (about 1.07 GB; macOS may keep another 1.09 GB per copy). `lesto clear-dense-ne` removes Lesto's files.
- **Startup:** Lesto waits for the engine to be ready before answering. It allows up to 5 minutes to build or replace the models and 60 seconds on later starts.
- **Replies can differ.** The engine rounds differently. The GPU handles layers near the engine's 16-bit limit.
- **If the engine fails or times out,** Lesto uses the GPU until you restart the server. The limit for each call or layer load is 2 seconds. Lesto reads each conversation again once, then reuses the GPU's saved prefixes.

## Tuning for your Mac (`lesto tune`)

For Gemma 4 26B-A4B, Lesto's multi-row MoE expert kernels (gate/up and down) can each be launched in several thread layouts. They serve a drafter's check only where its exact path is off (`LESTO_VERIFY_ROW_MOE=0`): with the defaults, a drafting request's check runs its experts on the exact kernels above, which these layouts and `lesto tune` do not change. Lesto ships built-in layouts for two GPU generations (not phones) and turns them on by default: a layout pair chosen on an M4 Pro for the M4 generation, and for the M3 generation a down-kernel layout with the array body chosen on an M3 Pro (its gate/up keeps the previous layout). Every other Mac keeps the previous layouts. `lesto tune` searches the layouts on your own Mac instead and, for the down kernel, which of its two bodies to run (the same arithmetic written two ways, one faster on some GPUs). It keeps a choice only if the kernel's outputs are identical, bit for bit, to the served kernel's, so replies do not change. It writes the result to `~/.lesto/tune/kernel-plans.json`, and `lesto serve` reads that file at its next start. A table written by 0.26.0 is refused after the upgrade (the log says `unknown_schema`); run `lesto tune` again to write a new one.

The tune starts GPU work only while you are away: no input for 5 minutes by default, on AC power, not in Low Power Mode and with no thermal pressure. It stops within seconds of the next key press, mouse move, unplugging or Low Power Mode, throws away the batch it was timing and picks up where it stopped the next time the Mac is idle.

```bash
lesto tune                       # tune in this terminal, waiting for idle windows
lesto tune --background          # install a LaunchAgent that tunes while the Mac is idle
lesto tune --stop                # remove the LaunchAgent and stop a running tune
lesto tune --show                # the table, the layouts the engine would use, the progress
lesto tune --verify              # re-check the table's layouts after a macOS update
lesto tune --reset               # delete the table and the progress
lesto tune --idle-minutes 10     # a longer wait before a window opens (default 5)
```

`--background` shows a macOS "Background Items Added" notice for `lesto`; `lesto tune --stop` removes the agent, and the agent removes itself when it is done. A table applies at the next `lesto serve` start: a running server keeps the layouts it chose at its first MoE load.

To go back to the previous layouts, either of these is enough, and neither deletes anything:

- `LESTO_KERNEL_TABLE=off` makes `lesto serve` ignore the local table (a path in that variable names another table file to read);
- `LESTO_MOE_ROWS_LAYOUT=0` turns the MoE rows layouts off altogether, built-in ones included.

[docs/kernel-tune.md](docs/kernel-tune.md) has the table format, the checks, the exit codes and the LaunchAgent.

## HTTP API

| Route | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat, with streaming, tool calls, JSON schemas and reasoning |
| `POST /v1/embeddings` | Embeddings |
| `GET /v1/models` | The models found under `--model-dir` |
| `POST /v1/models/rescan` | Look for models again |
| `GET /v1/load-progress` | Progress of a model that is loading |
| `GET /health`, `HEAD /` | Liveness |
| `GET /props` | Server and model properties |
| `GET /metrics`, `GET /metrics.json` | Counters |
| `POST /tokenize`, `POST /detokenize` | The loaded model's tokenizer |

An unknown path answers 404. A request whose `model` is empty, `lesto` or an unknown name such as `gpt-4` reaches the default model. With `--api-key` set, requests from other machines need the key, and a login page asks for it.

## Acknowledgements

Lesto builds on mlx-serve by David Dalcu, and a small fix found here went back to it ([PR #1042](https://github.com/ddalcu/mlx-serve/pull/1042), in 26.11.2). It also builds on [MLX](https://github.com/ml-explore/mlx), [mlx-c](https://github.com/ml-explore/mlx-c), [mlx-lm](https://github.com/ml-explore/mlx-lm), [jinja.cpp](https://github.com/wangzhaode/jinja.cpp), [nlohmann/json](https://github.com/nlohmann/json), [Sushi](https://github.com/beamivalice/sushi), [oMLX](https://github.com/jundot/omlx), [MTPLX](https://github.com/youssofal/mtplx), [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) and [TensorFold](https://github.com/ashhart/TensorFold). [NOTICE](NOTICE) lists every third-party work with its license and what Lesto took from it.

## License

MIT, see [LICENSE](LICENSE). Bundled third-party code keeps its own license: [NOTICE](NOTICE) lists it with the required attributions, and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) has the Apache license text.

Lesto is an independent project and is not affiliated with, sponsored by, or endorsed by Google LLC or Apple Inc. Gemma is a trademark of Google LLC. Apple, Mac and Apple silicon are trademarks of Apple Inc., registered in the U.S. and other countries and regions. Lesto does not include Gemma model weights; Google releases Gemma 4 under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
