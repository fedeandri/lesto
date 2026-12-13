Lesto is an inference engine that runs Gemma 4 models on Apple silicon Macs.

It is a personal experiment, shared as it is. I built it to learn how inference engines work, and because I build AI text and voice agents and wanted a local alternative to OpenAI models, fast enough to replace them in those agents. It is Gemma 4 only for now because most of the agents I build for my clients speak Italian, and of the models I tested, Gemma 4 speaks the best Italian natively. I may add other models later, if I find one worth testing.

Lesto starts from [mlx-serve](https://github.com/ddalcu/mlx-serve) by David Dalcu, a much broader project. I removed every other model family, media type and platform, then tuned what was left for Gemma 4 text. If you need images, other models or a maintained product, use mlx-serve or [mlx-lm](https://github.com/ml-explore/mlx-lm).

On an M4 Pro, one user at a time, Lesto 0.27.1 decoded Gemma 4 26B-A4B 22 to 31% faster than five other Mac engines at a 1k-token prompt, and 30 to 61% faster at 8k (measured with the earlier benchmark prompt).

- Runs offline, with no Python and no account, behind an HTTP API for chat, tool calls, JSON schemas and reasoning.
- Apple silicon Macs, M1 or later; tested on M3 Pro and M4 Pro. Download a binary for macOS 14 or later, or build from source.
- [A 4-bit checkpoint](https://huggingface.co/xpressionist/lesto-gemma-4-26b-a4b-text-4bit) made for it: closer to the source model than the standard 4-bit, and about 5% faster on Latin-script languages.
- Text only, Gemma 4 only for now. A request with image, video or audio content gets an HTTP 400. [docs/changes-from-mlx-serve.md](docs/changes-from-mlx-serve.md) says what changed from mlx-serve 26.10.3.

## Speed

Gemma 4 26B-A4B, `mlx-community`'s standard 4-bit checkpoint unless the row says otherwise. Each engine ran with its default flags, one at a time, serving one user at a time: 15 cold requests per prompt size for a 200-token reply. M4 Pro, 20 GPU cores, 64 GB, macOS 26.7.2, with the plain Lesto rows run with `--no-drafter`. The two tables use different prompts, so compare rows only within a table.

Lesto 0.30.1, a reading task over Chapter I of Charles Darwin's *On the Origin of Species* (bench method 2):

| Engine | Decode tok/s, 1k / 8k | First text s, 1k / 8k | 200-token reply s, 1k / 8k | First text on later turns s, 1k / 8k |
|---|---:|---:|---:|---:|
| Lesto 0.30.1, standard 4-bit checkpoint | 88.5 / 81.8 | 1.22 / 7.95 | 3.47 / 10.39 | 0.18 / 0.22 |
| Lesto 0.30.1, the checkpoint below | 93.6 / 86.6 | 1.22 / 7.88 | 3.35 / 10.17 | 0.18 / 0.22 |
| Lesto 0.30.1, the checkpoint below + standard drafter | 109.3 / 97.3 | 1.22 / 7.89 | 3.04 / 9.92 | 0.18 / 0.22 |

On the standard checkpoint the 8k decode speed depends on the reply's text: replies fall into a group near 76 tok/s and one near 81.5, on 0.28.0 and 0.27.1 alike, so that one 8k number moves by about 5% between launches of the same binary. The 1k numbers and the checkpoint below at 8k are stable. The drafter's gain varied between the benchmark's rounds.

Lesto 0.27.1 and five other engines, the earlier prompt: the other engines measured on 2026-11-06 at their latest releases of that day, Lesto 0.27.1 on 2026-11-23 on the same machine and macOS with the same method:

| Engine | Decode tok/s, 1k / 8k | First text s, 1k / 8k | 200-token reply s, 1k / 8k | First text on later turns s, 1k / 8k |
|---|---:|---:|---:|---:|
| Lesto 0.27.1, the checkpoint below | 93.0 / 85.6 | 1.28 / 8.89 | 3.42 / 11.21 | 0.18 / 0.23 |
| Lesto 0.27.1 | 88.0 / 81.3 | 1.28 / 8.87 | 3.54 / 11.32 | 0.18 / 0.23 |
| mlx-serve 26.11.2 | 71.9 / 51.7 | 1.37 / 9.37 | 4.13 / 13.22 | 0.19 / 0.26 |
| oMLX 0.7.4.dev1 | 69.1 / 50.4 | 1.57 / 10.51 | 4.45 / 14.46 | 0.36 / 0.53 |
| vllm-mlx 0.6.0 | 68.7 / 51.1 | 1.40 / 10.40 | 4.29 / 14.29 | 1.52 / 10.89 |
| mlx-vlm 0.7.12 | 68.4 / 50.7 | 1.40 / 10.43 | 4.31 / 14.35 | 1.53 / 10.90 |
| mlx-lm 0.32.2 | 67.3 / 62.6 | 1.44 / 10.90 | 4.39 / 14.10 | 0.23 / 0.28 |

In that comparison Lesto's lead is in decoding. It read a long prompt a little faster than mlx-serve: at 8k, Lesto showed first text 0.5 seconds sooner, and a whole 200-token reply took Lesto about 14% less time there. Several users at once were not measured.

On 2026-11-06 a second launch of the whole benchmark agreed with the first, and the gap between Lesto and each engine held in each of the 3 rounds, on both this standard checkpoint and the one below without its Latin-script head, which the other engines do not use. Lesto 0.27.1's rows come from its release run, which measured it against 0.21.1 in 3 rounds: decoding was level (93.0 against 93.1 tok/s at 1k on the checkpoint below), first text at 8k came about 7% sooner in every round, and 0.21.1 decoded as fast as in its own release run of 2026-11-13 (93.1 tok/s), so the days compare. To run it yourself: [docs/benchmark.md](docs/benchmark.md).

### General benchmark (bench method 3)

A second benchmark serves 70 English and Italian conversations (1k to 16k tokens, 210 turns) from `scripts/bench-sets/general-70`, hashes every reply, and puts one label on every Lesto row: **Exact** (the replies are byte-identical to plain decoding of the same checkpoint, checked inside each run) or **Same quality** (an opt-in mode whose replies may differ and whose paired quality-suite loss stays within a stated margin). Other engines run the same conversations and carry their reply hashes and quality scores, with no label. The method, the labels, the margin and how to rerun and compare hashes are in [docs/benchmark.md](docs/benchmark.md). No results are published here yet; the tables below stay empty until a run is.

| Lesto row | Label | Decode tok/s |
|---|---|---:|
| Standard checkpoint, plain | | |
| Standard checkpoint, drafter | | |
| Lesto checkpoint, plain | | |
| Lesto checkpoint, drafter | | |

| Other engine | Decode tok/s | Reply hashes | Quality |
|---|---:|---|---|
| mlx-lm | | | |
| mlx-vlm | | | |
| mlx-serve | | | |
| vllm-mlx | | | |
| oMLX | | | |

## Drafter

With the [assistant drafter](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-assistant-bf16) Google ships for Gemma 4 26B-A4B (`mlx-community/gemma-4-26B-A4B-it-assistant-bf16`, about 0.87 GB, quantized to 4 bits at load), Lesto drafts tokens ahead and checks them with the full model, so decoding gets faster and every accepted token is the one the full model picks:

```bash
lesto serve --model <lesto checkpoint dir> --drafter <drafter dir>
```

Peak memory, on the checkpoint below with every flag at its default: about 27.7 GB with the drafter at a 16k prompt, against 26.6 GB without it.

With a drafter loaded on that model, every request drafts by default, at block size 2 (one draft a round; `--draft-block-size <n>` sets another), and these switches are on, each turned off with `<name>=0`:

- `MLX_SERVE_DRAFTER_FUSED_SEAMS`
- `MLX_SERVE_VERIFY_SEAMS`
- `MLX_SERVE_DEFERRED_TURN_CLEAR`
- `MLX_SERVE_DEFERRED_CACHE_COMMIT`
- `MLX_SERVE_DRAFTER_LAYERS_4BIT`
- `MLX_SERVE_DRAFTER_HEAD_4BIT`
- `MLX_SERVE_DRAFTER_NO_SNAPSHOT` (a round the rollback can serve takes no cache snapshot; `MLX_SERVE_DRAFTER_NO_SNAPSHOT=0` turns it off)
- `MLX_SERVE_VERIFY_ROW_QMM`, `MLX_SERVE_VERIFY_ROW_MOE`, `MLX_SERVE_VERIFY_ROW_ATTN` and `MLX_SERVE_VERIFY_ROW_HEAD`: the check computes each drafted row exactly as decoding one token at a time would, so a drafting request's reply is the one its own token-by-token decode gives, with no token flipped by rounding
- `MLX_SERVE_VERIFY_ATTN_ROWS`, `MLX_SERVE_VERIFY_ROUTER_ROWS`, `MLX_SERVE_GATEUP_ROWS_SWAP` and `MLX_SERVE_VERIFY_QMV_ROWS`: the same exact check with fewer dispatches where the shapes allow (all rows' attention together, all rows routed in one call, a faster expert grid, and the projections of 2 or 3 rows in one multi-row kernel; any other block keeps one call a row), each row still bit for bit its own one-token step
- `MLX_SERVE_VERIFY_ATTN_PASS1_PAIRED`, `MLX_SERVE_GATEUP_ROWS_UNION` and `MLX_SERVE_DOWNRED_ROWS_SPLIT`: faster kernels for the check's 2- and 3-row blocks (the attention's first pass computes both query heads of a pair from one read of the cache, an expert two rows picked is read once for both, and the expert down projection spreads a row's experts over more of the GPU); each gives the bits of the kernel it replaces, and any other block keeps that kernel
- `MLX_SERVE_DRAFTER_LOOP_GUARD_PER_TOKEN`: a drafting round stops a repetition loop at the token where token-by-token decode would stop it

With these defaults a drafting request decodes its single rows on MLX's own one-row kernel, as a request without the drafter does. `MLX_SERVE_DECODE_LANES` (a drafting request decodes its single rows on the check's split-K kernel) serves only with `MLX_SERVE_VERIFY_QMV_ROWS=0`; it rounds a drafting request's sums in a different order from a request without the drafter, so the two can word a reply differently (133 of 210 replies on general text), and blind readers comparing the two found no loss of meaning (read with `MLX_SERVE_HEAD_SHORTLIST=1`).

A request opts out with `"enable_drafter": false`. A request that asks for logprobs, a grammar or a penalty never drafts. Without a drafter, or on another model, every switch above stays off (except `MLX_SERVE_GATEUP_ROWS_SWAP`, `MLX_SERVE_VERIFY_ATTN_PASS1_PAIRED`, `MLX_SERVE_GATEUP_ROWS_UNION` and `MLX_SERVE_DOWNRED_ROWS_SPLIT`, which act only inside the check and give the same bits either way).

Prompt lookup decoding (PLD, drafting from n-gram matches in the prompt and the reply) is off by default from 0.30.0; `--pld` turns it on, and a request can ask with `"enable_pld": true`. With no drafter loaded, replies with PLD on were found not identical to plain decoding on general text (122 of 210 identical), and the cause is under investigation, so it stays opt-in until a fix makes them identical. A request the drafter serves never uses PLD, so drafting requests are unaffected.

If a drafting request's per-draft acceptance rate falls below 0.50, Lesto stops drafting for the rest of that request after a warm-up of 10 verify rounds at block size 2 and 5 at larger blocks (`SPEC_GATE_WARMUP` from 1 to 64 overrides it).

Three more switches are off by default and speed Lesto up further when you accept their cost:

- `MLX_SERVE_HEAD_SHORTLIST=1` changes some replies. Its 2-bit scan runs on MLX's `qmv_wide` kernel by default, with or without a drafter (`MLX_SERVE_HEAD_WIDE_ROWS=0` restores `qmv`).
- `MLX_SERVE_TOPK_SCHEDULE=<k1>:<n>:<k2>` (for example `8:16:6`) routes fewer experts per token after the first n reply tokens and changes some replies. With a drafter it changes more replies; use it only for measurements.
- `MLX_SERVE_DRAFTER_NO_GATE=1` drafts where drafting loses.

## The checkpoint

Engine and checkpoint are one experiment. [The checkpoint](https://huggingface.co/xpressionist/lesto-gemma-4-26b-a4b-text-4bit) is a 13 GB 4-bit quantization of Gemma 4 26B-A4B, in standard MLX format, with two changes:

- **Attention rounded with more care.** On one next-token test against the source model, lower is closer: the standard 4-bit scores 0.308, this one 0.171, the 8-bit 0.023. Reading replies blind against the 8-bit, which is twice the size, most pairs were ties. The [card](https://huggingface.co/xpressionist/lesto-gemma-4-26b-a4b-text-4bit) has the counts and their limits.
- **A Latin-script output head.** Lesto scores only the output tokens whose text is Latin script, which makes decoding about 5% faster. It is on by default with this checkpoint. **Replies in other scripts need it off:** set `MLX_SERVE_LATIN_HEAD_OFF=1` for Russian, Chinese, Arabic, Greek, Vietnamese or emoji, or those replies come out wrong. The card lists what I checked.

## Install

The binary runs on macOS 14 or later and leaves out MLX's kernels for M5 chips; on an M5, build from source to get them. It decodes about as fast as the source build on an M4 Pro, with the same replies on the 20 prompts I compared. It is not signed with an Apple Developer ID, so a copy downloaded with a browser needs the `xattr` line:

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

The binary is `zig-out/bin/lesto` and needs macOS 26.2. The commands it knows are `serve`, `tune`, `--help` and `--version`.

A build for macOS 14 is made on a macOS 26 Mac, in a separate copy of the tree where the first three commands above have run (the script needs `zig` on `PATH`): `scripts/build-macos14.sh <out-dir>` (Xcode 26.5 or later). It builds MLX itself and checks that the binary and its libraries target macOS 14.0.

## Run

Lesto loads MLX-format models. MLX conversions of Gemma 4 are published on [Hugging Face](https://huggingface.co/mlx-community); put each model's folder under one directory, for example `~/models`:

```bash
./zig-out/bin/lesto serve --model-dir ~/models --port 11234
```

`--model-dir <dir>` is that folder; the server discovers the models at start and loads one on the first request that names it. `--port` defaults to 11234. `lesto --help` lists every flag. `lesto --version` prints the Lesto version and the mlx-serve release it is based on.

**The server binds `0.0.0.0` by default**, so it is reachable from the local network. Use `--host 127.0.0.1` to keep it on the machine, and `--api-key <token>` to require a key; see [SECURITY.md](SECURITY.md).

Lesto keeps mlx-serve's paths: models are discovered under `~/.mlx-serve/models` when `--model-dir` is not given, logs go to `~/.mlx-serve/logs/`, and saved prefixes persist under `~/.mlx-serve/kv-cache`. The `MLX_SERVE_*` environment switches keep their names too.

## Tuning for your Mac (`lesto tune`)

For Gemma 4 26B-A4B, Lesto's multi-row MoE expert kernels (gate/up and down) can each be launched in several thread layouts. They serve several requests decoding at once, and a drafter's check only where its exact path is off (`MLX_SERVE_VERIFY_ROW_MOE=0`): with the defaults, a drafting request's check runs its experts on the exact kernels above, which these layouts and `lesto tune` do not change. Lesto ships built-in layouts for two GPU generations (not phones) and turns them on by default: a layout pair chosen on an M4 Pro for the M4 generation, and for the M3 generation a down-kernel layout with the array body chosen on an M3 Pro (its gate/up keeps the previous layout). Every other Mac keeps the previous layouts. `lesto tune` searches the layouts on your own Mac instead and, for the down kernel, which of its two bodies to run (the same arithmetic written two ways, one faster on some GPUs). It keeps a choice only if the kernel's outputs are identical, bit for bit, to the served kernel's, so replies do not change. It writes the result to `~/.mlx-serve/tune/kernel-plans.json`, and `lesto serve` reads that file at its next start. A table written by 0.26.0 is refused after the upgrade (the log says `unknown_schema`); run `lesto tune` again to write a new one.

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

- `MLX_SERVE_KERNEL_TABLE=off` makes `lesto serve` ignore the local table (a path in that variable names another table file to read);
- `MLX_SERVE_MOE_ROWS_LAYOUT=0` turns the MoE rows layouts off altogether, built-in ones included.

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

An unknown path answers 404. A request whose `model` is empty, `lesto` or `mlx-serve` reaches the default model. With `--api-key` set, requests from other machines need the key, and a login page asks for it.

## Acknowledgements

Lesto builds on mlx-serve by David Dalcu, and a small fix found here went back to it ([PR #1042](https://github.com/ddalcu/mlx-serve/pull/1042), in 26.11.2). It also builds on [MLX](https://github.com/ml-explore/mlx), [mlx-c](https://github.com/ml-explore/mlx-c), [mlx-lm](https://github.com/ml-explore/mlx-lm), [jinja.cpp](https://github.com/wangzhaode/jinja.cpp), [nlohmann/json](https://github.com/nlohmann/json), [Sushi](https://github.com/beamivalice/sushi), [oMLX](https://github.com/jundot/omlx), [MTPLX](https://github.com/youssofal/mtplx), [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) and [TensorFold](https://github.com/ashhart/TensorFold). [NOTICE](NOTICE) lists every third-party work with its license and what Lesto took from it.

## License

MIT, see [LICENSE](LICENSE). Bundled third-party code keeps its own license: [NOTICE](NOTICE) lists it with the required attributions, and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) has the Apache license text.

Lesto is an independent project and is not affiliated with, sponsored by, or endorsed by Google LLC or Apple Inc. Gemma is a trademark of Google LLC. Apple, Mac and Apple silicon are trademarks of Apple Inc., registered in the U.S. and other countries and regions. Lesto does not include Gemma model weights; Google releases Gemma 4 under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
