# Benchmark

`scripts/bench.py` runs the same tests the same way every time, so a result can be compared with an earlier one. The prompts, sizes, rounds and reply length are constants in the script, not options. Changing them means raising the method's version, and runs of different versions are not compared.

There are two methods. Method 2 (the Darwin reading task) tracks progress between builds. Method 3 (the general set, `--mode general-*`) is the public benchmark: it hashes every reply, labels what a speed gain costs in output, and measures other engines on the same conversations. `scripts/quality.py` is the quality suite behind the Same quality label. The sections are: [method 2](#method-2-the-darwin-reading-task), [method 3](#method-3-the-general-set), [the two labels](#the-two-labels), [the quality suite](#the-quality-suite), [running it](#running-method-3), [other engines](#other-engines) and [the limits](#stated-limits).

## Method 2: the Darwin reading task

### What it measures

One server runs at a time, and each one is stopped before the next starts.

**The prompt.** Every engine reads the same reading task over Chapter I of Charles Darwin's *On the Origin of Species* (public domain, `scripts/bench-text.txt`), about 1.2k and 8k prompt tokens: the leading paragraphs of the chapter, then a question that asks for a summary long enough to fill the 200 reply tokens. A first prompt outside its token range (1,000 to 1,500, or 7,000 to 9,000) or a shorter cold reply drops that engine and checkpoint, and the run exits 2. The script checks the text's hash and refuses to start without the exact file, which must sit beside it. A reading task over real text is the work a drafter is meant for.

**Cold requests.** Three rounds, with the engine order rotating each round, and five greedy requests at each prompt size. Each reply is 200 tokens. Each prompt's first line is unique to the run and the request, so no engine can reuse a prefix, even one saved to disk earlier.

- **Decode tok/s:** completion tokens minus one, over the time from the first streamed text to the last. This excludes reading the prompt.
- **First text:** from sending the request to the first streamed text.
- **200-token reply:** first text plus decode time. The length is fixed so engines compare fairly; it is not the length of a natural reply.

**Conversations.** Three conversations at each size: a document, then two follow-up questions that resend the history. Turn 0 is cold. The later turns show what the engine reuses, which is what an interactive agent feels.

An engine is dropped and listed with its error, and none of its measurements are scored, when it fails to start, fails a request, sends an error in the stream, ends a stream with no finish reason, reads a first prompt outside its token range, returns a cold reply of anything but 200 tokens, reports no token count, buffers tokens into too few stream events to time (under one event per 20 tokens, or more than 2% of the characters in the first event, which would inflate decode speed), or spends tokens on reasoning with thinking off. The run then exits 2. A run that did not finish makes no speed claim.

### Running it

```bash
scripts/bench.py run --mode release --lesto zig-out/bin/lesto --previous ../previous/zig-out/bin/lesto
scripts/bench.py run --mode field --lesto zig-out/bin/lesto
scripts/bench.py compare bench-results/<old> bench-results/<new>
```

Add `--smoke` first: one short pass that proves every engine answers. It is never a result.

- **`release`** compares a build with the previous one, for tracking progress.
- **`field`** compares a build with other Mac engines at whatever versions are installed.

`scripts/bench-config.json` names the engines and checkpoints. Edit its paths, or pass your own file with `--config`. Each command and version command is split into arguments once, and each placeholder is then filled inside its own argument, so a path with spaces or an apostrophe stays one argument (no shell reads it). The first argument of every cell's server command must be an executable file (a path, or a name found on `PATH`), or the job (and a quality run) is refused with exit 2 before any server starts. Each run writes a new folder, by default under `bench-results/`, and never overwrites one: `cold.jsonl`, `warm.jsonl`, `report.md`, the server logs, and `meta.json` with the machine, macOS version, load, engine versions and a hash of each checkpoint's files. An engine can name a drafter from the config's `drafters` map (`"drafter": "<name>"`, filled into the command as `{drafter}` and hashed in `meta.json`), and the plain Lesto rows run with `--no-drafter`, so a drafter loaded by default never changes them.

### Reading the results

The report says an engine is slower than Lesto only when all of these hold at the 1k prompt, on a checkpoint both ran: Lesto's median decode speed is at least 5% higher, the gap is larger than Lesto's gap against itself (`lesto` and `lesto-again` are the same binary under two names), and Lesto wins every round.

`compare` refuses runs from a different chip, GPU core count, memory size or method, and smoke or unfinished runs. It skips the cells of a checkpoint that changed, and notes a changed macOS version. Numbers from different machines say little about each other.

Method 2 measures speed only and says nothing about reply quality. Method 3 and the quality suite below do.

## Method 3: the general set

### The set: general-70

`scripts/bench-sets/general-70/conversations.jsonl` holds 70 three-turn conversations, 210 turns, in seven blocks of ten. Five blocks hold 3 English 1k, 3 Italian 1k, 2 English 8k and 2 Italian 8k conversations. Two blocks hold 5 English and 5 Italian conversations of about 15,000 prompt tokens (16k). Each conversation has a system prompt ("answer only from the text"), then a text (one to six article excerpts) with a task (summarize in three sentences), then two follow-up questions. The Italian conversations ask in Italian. The file stores the first turn and the two follow-up questions; the assistant replies between the turns are the engine's own, filled in when the benchmark runs.

The text is Wikipedia article text (Italian and English) under CC BY-SA 4.0, cut into excerpts with whitespace normalized. The set's folder carries its own licence file (`LICENSE`), and `SOURCES.md` lists every article with its page address and revision, the exact changes made to the text, and the limit below. ShareAlike applies to the set, an adapted work, and not to the MIT-licensed code beside it (`NOTICE`).

**Quotation limit.** Every text in the set is Wikipedia article text redistributed under CC BY-SA 4.0 with the attribution, the modification notice and the licence file. Quotations inside the articles are reproduced as Wikipedia publishes them. Wikimedia's Terms of Use exclude content contributed under "fair use", and this package makes no separate check of the quotations the articles contain. Any conversation is removed on request.

`--smoke` serves one conversation per cell (the first of block 1, or the one you name: `--smoke <conversation id>`), and is never a result.

### What a job serves

- **One engine at a time.** Each of the seven blocks is a round: every cell serves that block's ten conversations, in file order, from a fresh server. The cells' order rotates by one each round (the first round uses the order the mode lists them in `scripts/bench-config.json`). Every server first answers a short unmeasured warm-up ("Say OK.", 8 tokens), so every cell has the same history.
- **Requests.** The set's own messages with no run-unique line (so replies compare across runs), `temperature` 0, `max_tokens` 1024, streamed with usage, `chat_template_kwargs` `{"enable_thinking": false}`, no stop strings, no penalty, no logprobs. A request that asks for logprobs never drafts, so every hash comes from the streamed text. Turns 2 and 3 resend the cell's own earlier replies.
- **Prefix cache, pinned.** Every Lesto engine in `scripts/bench-config.json`, `lesto-ref` and a previous release included, ends its command with the same explicit `--prefix-cache-mem 2GB`: the release's default (`PREFIX_CACHE_MEM_DEFAULT` in `src/server.zig`) written out. Lesto may still clamp that ask against free GPU memory (a cell with a drafter loads more weights), so bench.py reads each Lesto server's budget from its `Hot prefix cache: ENABLED (capacity=<n>, mem-cap=<MB> MB)` line, whole and at column 0, and `meta.json` records it per cell and block under `prefix_cache`. A Lesto reply depends on its prefix cache's state (see [Exact](#exact)), so the budget and the request sequence (the warm-up, a fresh server per block, the conversations in file order) are both part of what a run served.
- **Per turn:** decode tok/s, first text seconds, reply seconds, prompt tokens, cached tokens, and the reply's sha256 (the UTF-8 bytes of the joined streamed text).
- **Decode speed.** A text event is one streamed chunk that carries non-empty `content`. A turn has a decode speed only when it has at least 20 completion tokens and at least 0.25 text events per token (a drafter sends a few tokens per event). The speed is the completion tokens minus the first text event's tokens, over the time from the first to the last text event, so a buffered start cannot inflate it. The first event's tokens are counted after the job, tokenized alone through the `/tokenize` endpoint of a Lesto server started once more with the job's first cell's command. Other turns keep their hash but are left out of the decode median. A cell is dropped when more than 10% of its turns of 20 or more tokens lack a decode speed, or when a block leaves it none.
- **Checks that drop a cell.** A turn-1 prompt whose token count differs from the first cell's for the same messages. A Lesto cell whose logged prefix cache budget for a block differs from the first cell's, or whose server logs no such line, more than one, or a cache that is off or SSD only. A stream delta that holds `reasoning`, `reasoning_content` or `thinking` text, or a reasoning token count above 0. A server that fails to start, fails a request or does not show the log line its cell requires (below). A cell whose engine version, read again after its rest and right before its first server, no longer passes its rule (for Lesto: names no commit) or differs from the job's reading at its start ([other engines](#other-engines)).
- **The Lesto commit is named, or the run is refused.** `lesto --version` prints its version line as `lesto <version> (base mlx-serve <base>)`, and can print log lines (a `[mem]` line) before it. An engine is a Lesto engine when it states the rule `"version_prefix": "lesto "` ([other engines](#other-engines)); an engine served from `{lesto}` (the build under test) or `{previous}` (a previous release) must state it, and any other rule is refused. A Lesto engine's version word must end with `-<sha>`, 7 to 40 lower-case hex characters, after the release number. Build Lesto with `-Dversion=<version>-<sha>` so the word ends with it, and build a previous release the same way, from its tag, with `-Dversion=<its version>-<its sha>`: a build made without it prints no sha and is refused, a published release binary included. A version command that exits non-zero, a missing version line, more than one, or a word with no sha refuses the run (exit 2) before any server starts. `meta.json` records every Lesto engine's line and sha under `lesto_versions`, and the first `{lesto}` engine's as `lesto_version` and `lesto_sha`; a quality run records its one Lesto engine's, a previous release's included, as `lesto_version` and `lesto_sha`.
- **Lesto servers (every Lesto engine, a previous release included) start with a closed environment:** `PATH`, `HOME`, `TMPDIR` and `USER` copied from the shell, `LC_ALL=C`, `MLX_SERVE_KERNEL_TABLE=off` (no machine-local kernel table), then only the switches the cell names. A switch left in your shell (`MLX_SERVE_*`, `SPEC_GATE_WARMUP`, a kernel switch) never reaches a cell. Other engines start with your shell's environment.
- **Where it is written.** A run folder (`bench-results/<run id>`; the id is the job kind, the checkpoint, engine or opt-in, and the UTC start) holds `meta.json` (machine, versions, flags, fingerprints of every checkpoint and drafter, each cell's clock, prefix cache budget and drops, the verdict lines), `report.txt`, `turns.jsonl` (one record per turn), `reply-hashes.json` (per cell, the 210 reply hashes in set order and one digest: the sha256 of the 210 hex digests joined by newlines; written only for a finished, complete cell of a non-smoke run), the server logs, and two `*.local.jsonl` files that hold reply text and stay on your machine. The script exits 2 when any cell was dropped or the determinism check failed, and the run's report says why.

### The machine

- **Published runs** use one M4 Pro, 20 GPU cores, 64 GB, on AC power, Low Power Mode off and no other heavy process. bench.py records the macOS version, and per cell and block (`cell_state` in `meta.json`) the one-minute load read right before the server starts and the swap in use before and after the serving. A cell during which the swap in use grew is flagged, and a job with a swap flag gives no headline and no noise gap: rerun it.
- **Cooldown.** The M4's GPU runs at about 1,578 MHz until it nears 96 C and then throttles to about 1,450 to 1,480 MHz, which moves decode speed by about 7%. With `macmon` installed (found on `PATH` or under `~/homebrew/bin`, or named with `--macmon`), bench.py waits before each server start until the GPU reads 65 C or lower, logs the temperature, and records each cell's median GPU clock per block over busy samples only. Without `macmon`, or when `macmon` gives no temperature, it waits `--rest` seconds before that start, the first start of a job included (60 by default in method 3; a `--rest` outside 0 to 3600 is refused before anything starts). The temperature polling stops 60 seconds after it began (no sleep runs past that point and no new reading starts after it); a reading already under way then finishes within its own 15-second limit, so the wait is at most 75 seconds, plus the `--rest` wait when a reading returns no temperature (then the wait ends in the rest instead of polling on). A run with no `macmon` records no clocks, and such a run is never published. In every job the report compares the cells it compares (the noise pair, a row and its reference, L1 and L0, an engine and Lesto S0) block by block, and prints a `CLOCK FLAG` line for a block where their median clocks differ by more than 1.0%. A headline or a noise gap comes only from a job with no flagged block.
- **Numbers from another machine** are that machine's numbers. Compare them with each other, not with the published ones.

### Speed and the noise gap

A cell's speed is its median decode tok/s over its turns that have one. The ratio of two cells is the ratio of those two medians (percent difference divided by the older one's), and the same within each block. The report prints `SPEED <cell> vs <reference> +x.x% gap y.y% FASTER` only when all of these hold: the cell's median is at least 5% higher, that percent difference exceeds the noise gap, and its block median is higher in every one of the seven blocks. Otherwise it prints `NOT FASTER` with the reasons.

The **noise gap** is the absolute percent difference between the medians of two cells that run the same binary and flags: S0 and S0-again, in the standard release job, which therefore carries its own noise pair. That job computes a gap only when its determinism check passed and it has no swap flag and no clock flag. A failed determinism check stops the run before any speed line is printed (it prints `DETERMINISM FAIL ...` and `HEADLINE NO (determinism)`). When the check could not run (`DETERMINISM NONE (S0 or S0-again dropped)`, or `DETERMINISM NONE (no turn was compared)`), or the job has a swap flag or a clock flag, the `SPEED` lines read `NONE (no noise gap: <reason>)` and no gap is stored; a speed line that names a dropped cell reads `NONE (<cell> dropped)` instead, so a dropped S0 gives `NONE (S0 dropped)`. Every other job reads a gap from a finished standard release job on the same machine with `--noise-from <that run's folder>`. The script refuses a source that is older than 24 hours (by its `finished_utc`), from a different chip, GPU core count or memory size, a smoke run, or not valid for a headline (a clock or swap flag, no `macmon`, a failed determinism check, a dropped S0 or S0-again).

### The determinism check

In the standard release job, S0-again must match S0 on all 210 hashes, compared at the end of each round once both have served it. At the first round with a differing hash the job prints `DETERMINISM FAIL`, stops, and exits 2: the reference itself is not reproducible, so nothing else in that job is a result, and neither is any job that would read its noise gap.

## The two labels

Every Lesto speed row carries one label. Other engines' rows carry no label (see [other engines](#other-engines)).

### Exact

The row's 210 general-70 replies are byte-identical (equal sha256) to the replies of the reference cell of the same run. The script prints `EXACT PASS <cell>` when every turn of the set (210 of 210 for general-70) matches, and otherwise `EXACT FAIL <cell> (<n> of <total> differ, first at <conversation> turn <t>; <m> of them with cached tokens unlike the reference's)`, where `<total>` is the number of turns of the set the run used (210 for general-70). A differing turn whose cached tokens differ from the reference cell's reused other prefix-cache rows (a cache-state difference), and `<m>` counts them; it still fails Exact. It prints `EXACT NONE <cell> (<reason>)` when nothing was compared: the set has no turns, the cell was dropped, its reference was dropped, or a cell did not serve every turn. There is no partial label.

The **reference cell** is the `lesto-ref` engine: the same Lesto binary and checkpoint with `--no-drafter --no-pld` and exactly one switch, `MLX_SERVE_LATIN_HEAD_OFF=1` (the full output head). That is plain one-token-at-a-time decoding of the checkpoint. On the standard checkpoint it is cell S0.

Both cells served the same request sequence (warm-up, server starts, conversation order, history) with the same prefix-cache budget ([what a job serves](#what-a-job-serves) pins both), and Exact holds for that sequence and budget only. A Lesto reply depends on its prefix cache's state: a cache hit restores KV rows exactly as an earlier request's prefill computed them, the prefill cuts its chunks from the first uncached token, and the prefill forward is not invariant to the chunk, so a different budget, eviction or order reuses other rows and can change greedy replies. A hit is not equal to a cold prefill either. Neither reply is wrong; each is the output of plain decoding under its own cache state.

The check compares two cells of the same run on the same machine. Published hash files are a record, never the proof: another Mac can round in another order and so show a different digest without any defect (see [comparing hashes](#comparing-reply-hashes)).

**Scope printed beside an Exact row:** a `SCOPE <cell> ...` line follows each `EXACT PASS` line and reads "byte-identical on general-70 (English and Italian, 1k to 16k) on this machine, for this request order and prefix-cache budget". The line claims general-70 only when the set the run served is the published file (same sha256); any other set is named by its recorded name, hash prefix and size, with "not the published general-70". A set with no turns gives `EXACT NONE`, never a pass. A row on the Lesto checkpoint whose environment does not set `MLX_SERVE_LATIN_HEAD_OFF` at all (the server turns the head off whenever the variable is present, whatever its value) has its Latin-script head on, and the line adds "; English and Italian; the Latin head changes other languages' output". The checkpoint's Latin-script head scores only output tokens whose text is Latin script, which changes replies in non-Latin scripts and in some Latin-script languages.

**A default row that fails Exact is not shipped as it is:** the feature blamed is read from the cells (a drafter row failing blames the drafter; a PLD-on copy failing blames prompt lookup decoding), and goes off by default or becomes an opt-in mode.

### Same quality

The row's replies may differ from the reference cell's, and on the quality suite below the row's paired accuracy difference against the same checkpoint's reference build stays within the margin. It appears only on an opt-in fast mode (a switch you set), never on a default, and a Same quality row never appears in the headline. A mode whose quality run fails ships with no label and no speed row.

The suite's stored per-item results of the reference build are what every opt-in mode is paired against. An Exact row needs no quality run: its label rests on byte identity on general-70.

**The checkpoint line is not a label.** The Lesto checkpoint changes the model's weights (attention rounded more carefully) and turns on the Latin-script head, so its speed gain over the standard 4-bit checkpoint is never labelled Exact. The quality suite is also run on the Lesto checkpoint as served and paired against the standard checkpoint's results. That result is published as a separate "Checkpoint quality" column on the Lesto checkpoint's rows, whatever it shows, with the measured pooled difference and its interval; it never replaces a row's label. A drafter row's column shows the same result marked "measured on L0": the drafter row's Exact check covers general-70, not the suite's items.

### The rows

All rows serve one Lesto build at its defaults with only the flags named, each in a server started with the closed environment above.

| Row | Checkpoint | Flags | Compared with |
|---|---|---|---|
| S0 | standard | `--no-drafter --no-pld`, `MLX_SERVE_LATIN_HEAD_OFF=1` (the `lesto-ref` engine) | itself, through S0-again |
| S1 | standard | `--drafter <assistant dir>` | S0 |
| L0 | Lesto | `--no-drafter --no-pld` | L0ref: the same flags plus `MLX_SERVE_LATIN_HEAD_OFF=1` |
| L1 | Lesto | `--drafter <assistant dir>` | L0ref |

- **No `--no-pld` on drafter rows.** Lesto turns prompt lookup decoding (PLD) off for every request the drafter serves, so those rows need no flag. Plain rows keep `--no-pld`. PLD is off by default from Lesto 0.30.0 (with no drafter, its replies were found not identical to plain decoding, cause under investigation), and whether it is byte-identical is measured by its own job, not assumed: mode `general-pld` runs a PLD-on copy of a plain row (`lesto-plain-pld`: `--no-drafter --pld`) beside the checkpoint's reference cell. A plain row drops `--no-pld` only when its copy passes Exact there.
- **The headline** is a drafter row against the plain row of the same checkpoint: S1 against S0 on the standard checkpoint (neither has a Latin head to switch, so `MLX_SERVE_LATIN_HEAD_OFF=1` changes nothing there), and L1 against L0 on the Lesto checkpoint. The report prints `HEADLINE OK` only when the drafter row passes the speed rule above and the cells of its ratio pass Exact, and the job has a valid noise gap, no clock flag, no swap flag and `macmon`; otherwise `HEADLINE NO (<reasons>)`. The headline is the claim "the drafter decodes X% faster than plain decoding of the same checkpoint, with byte-identical replies on general-70", and the number is the speed ratio with the noise gap beside it. The Lesto checkpoint's job prints `LIMIT L0ref determinism not checked`: see [the limits](#stated-limits).

### Opt-in fast modes

A mode serves the drafter configuration with the switches the mode needs, beside the checkpoint's reference cell (`--mode general-optin --optin <name>`). Each cell's server log must show the line its switch prints at startup (or at its first use), as a whole line at the start of the line (trailing whitespace is ignored, an indented copy such as a request preview does not count), or the cell is dropped ("mode did not run"). Config entries are `lesto-opt-<name>` in `scripts/bench-config.json`.

| `--optin` | Switches | Checkpoint | Log line required |
|---|---|---|---|
| `shortlist` | `MLX_SERVE_HEAD_SHORTLIST=1` | Lesto (it needs the Latin-script head) | the `[head-wide-rows]` line the 2-bit scan prints |
| `topk`, `topk-standard` | `MLX_SERVE_TOPK_SCHEDULE=8:16:6` | Lesto, standard | the `[topk-schedule]` line |
| `lanes`, `lanes-standard` | `MLX_SERVE_DECODE_LANES=1` and `MLX_SERVE_VERIFY_QMV_ROWS=0` (without the second, the first does not serve) | Lesto, standard | the `[decode-lanes] on` line the server prints at startup, only when the lanes serve |

The lanes line is printed once at server start, and only when a drafter is loaded and the lanes will serve (`MLX_SERVE_DECODE_LANES` on and `MLX_SERVE_VERIFY_QMV_ROWS=0`), so a server that ignores the switch lacks it and the cell is dropped. The reference cell (`lesto-ref`) likewise requires the `[latin-head] Latin-script head off` line, which Lesto prints at start when `MLX_SERVE_LATIN_HEAD_OFF` is set, besides `[args] drafter: <none>`. The cell's `meta.json` also records the exact command and switches.

## The quality suite

`scripts/quality.py` measures reply quality with three parts, chosen for permissive licences, automatic scoring by a fixed parser, English and Italian, and replies long enough to exercise decode past the first token (a one-letter answer would be decided on the first reply token, which a drafter or an expert schedule never touches). Each item asks for brief reasoning and then a final answer line.

| Part | Set and pinned revision | Items | Licence (as recorded by the dataset) |
|---|---|---|---|
| Math, English | `madrylab/gsm8k-platinum` at `e762492455a1cf7967de89f05b6bef72fc713b66` (GSM8K's test problems with ambiguous ones removed and labels fixed) | 500, a fixed seeded sample published as an id list | the dataset card says MIT; the Platinum repository is CC BY 4.0; upstream GSM8K is MIT |
| Knowledge, English | `li-lab/MMLU-ProX-Lite`, config `en`, at `e82aafb9460529687d3c7e51b401d8dd1dd309dd` | all 658 ten-option questions (the dataset's 588 test and 70 validation questions) | MIT (the dataset's own statement; the upstream MMLU-Pro and MMLU are MIT) |
| Knowledge, Italian | same dataset, config `it`: the same 658 questions, translated | all 658 | the same |

- **All 658 questions per language.** Each knowledge language uses every question of MMLU-ProX-Lite, the 588 test questions and the 70 validation questions together. That is accepted because the comparison is paired: both sides answer the same questions, so the validation questions are no easier for one side than for the other.
- **Not redistributed.** `scripts/quality.py fetch` downloads each file at its pinned revision, checks its sha256 against `scripts/quality-sets.json`, and converts it locally (`--converter` names a Python that has `pyarrow`). The package ships only the item id lists, the scorer and per-item results (item id, correct or not, reply sha256).
- **Requests.** Greedy, one user turn, thinking off, the closed environment for Lesto servers and each engine's thinking-off flag from the config. `max_tokens` is 512 for math and 256 for knowledge. A reply is scored by its last non-empty line, with trailing spaces, tabs and `\r` removed, which must match in full `Answer: <number>` for math (an optional minus sign, digits, an optional decimal part, commas only as thousands separators, compared as a number) or `Answer: <letter A to J>` for knowledge. Any other last line scores wrong.
- **Contamination.** GSM8K and MMLU-derived questions are widely seen in model training data. The suite compares a build with the same checkpoint's reference build, so memorization inflates both sides alike; it still lowers sensitivity, since a memorized answer can survive a change that would break a reasoned one. The printed discordant count (items one side got right and the other wrong) sits beside the interval for that reason.
- **Run time.** A full suite is sized to run in about an hour on the reference build. `quality.py run --smoke 20` serves the first 20 items of each part and measures their time; `quality.py project <smoke folder>` projects the full run and prints the item counts to use if it would exceed 60 minutes (`--n math=<a>,know=<b>`, each part keeping the first items of its seeded order, cut by the same fraction in every part). The counts are published with the id lists.
- **The margin.** The measure is pooled accuracy over the suite's items, each item weighted equally, candidate minus reference, in percentage points. The interval is a paired bootstrap, 10,000 resamples, seed 20261212, 95% percentile. The resampling unit is a math item or a knowledge question (a question's English and Italian items are drawn together, since they are translations of each other); math items and questions are resampled separately. **Same quality passes when the pooled interval's lower bound is above -2.0 points and each part's own lower bound is above -4.0 points** (a loss in one language cannot hide in the pool). Differences and bounds are printed to 4 decimals, and the rule is decided on the printed values, so a bound printed as -2.0000 fails. When the pooled interval's half-width is above 1.35 points, the method gives no label: the script prints `SAME QUALITY NONE (...)` naming the half-width and the limit, and exits 2, until the math part is raised toward all its items and the reference suite is rerun on the new list.
- **Printed:** each side's accuracy per part, each part's and the pooled difference with its interval, the discordant count, the number of replies identical by hash, and `SAME QUALITY PASS`, `SAME QUALITY FAIL` or `SAME QUALITY NONE`. `pair` also refuses (`SAME QUALITY NONE (<reason>)`, or `NOT PAIRED (<reason>)` with `--no-verdict`, exit 2) a run it cannot compare (a smoke run, an unreadable folder) a run folder path holding a control character or a line break (the path is never copied into the report), a reference run whose `meta.json` records an engine other than `lesto-ref` (or a side that records none), and two runs whose `meta.json` lacks `prompts_sha256`, `tool_sha256`, `sets_sha256`, `checkpoint` or `checkpoint_fingerprint`, or holds different values for the first three: both sides must have been made with the same prompts, the same script and the same pinned sets file. The two runs must also have served the same checkpoint (name and fingerprint); `--across-checkpoints` is the one way to pair runs on two different checkpoints, for the checkpoint line below, and it refuses two checkpoint names with the same fingerprint (one checkpoint under two names). Without `--no-verdict`, `pair` also refuses a candidate that is not the Lesto build under test with a named commit (its `meta.json` must record a server command starting with `{lesto}` and a `lesto_sha`); a previous release, which records its `lesto_sha` too, is paired with `--no-verdict`. A quality run whose server fails to start is dropped and exits 2, writing no `quality-items.json`. For another engine, `pair --no-verdict` prints each side's accuracy with its interval (4 decimals) and the paired difference, and no label.

```bash
scripts/quality.py fetch --dir <cache> --converter <python with pyarrow>
scripts/quality.py run --cell S0 --engine lesto-ref --checkpoint standard --lesto zig-out/bin/lesto --cache <cache> --out <new folder> --smoke 20
scripts/quality.py run --cell S0 --engine lesto-ref --checkpoint standard --lesto zig-out/bin/lesto --cache <cache> --out <new folder>
scripts/quality.py run --cell opt-topk --engine lesto-opt-topk --checkpoint lesto --lesto zig-out/bin/lesto --cache <cache> --out <new folder>
scripts/quality.py pair <candidate folder> <reference folder>
scripts/quality.py pair <lesto checkpoint's run> <standard checkpoint's run> --across-checkpoints
```

For a mode on the Lesto checkpoint, the reference is the suite run on the Lesto checkpoint's reference cell (`--engine lesto-ref --checkpoint lesto`). For a mode on the standard checkpoint, it is the suite run on S0. A quality run exits 2 when it could not measure (a hash differs, a server did not start, a cell was dropped), and never scores what it could not measure.

## Running method 3

The paths in `scripts/bench-config.json` are the defaults for a Mac with the checkpoints under `~/models`; edit them or pass `--config`. `--lesto` names the binary. Add `--smoke` first.

```bash
# the standard release job: S0, S1, S0-again (its own noise pair)
scripts/bench.py run --mode general-release --checkpoint standard --lesto zig-out/bin/lesto
# the Lesto checkpoint's release job: L0ref, L0, L1, with the standard job's noise gap
scripts/bench.py run --mode general-release --checkpoint lesto --lesto zig-out/bin/lesto --noise-from bench-results/<standard run id>
# a PLD-on copy of a plain row beside the checkpoint's reference cell
scripts/bench.py run --mode general-pld --checkpoint standard --lesto zig-out/bin/lesto --noise-from bench-results/<standard run id>
# an opt-in fast mode beside its checkpoint's reference cell
scripts/bench.py run --mode general-optin --checkpoint lesto --optin shortlist --lesto zig-out/bin/lesto --noise-from bench-results/<standard run id>
# another engine beside Lesto S0
scripts/bench.py run --mode general-field --checkpoint standard --engine mlx-lm --lesto zig-out/bin/lesto --noise-from bench-results/<standard run id>
scripts/bench.py report bench-results/<run id>
```

`general-field` takes `--checkpoint standard`, and `--noise-from` is required for every job except the standard release job. The script prints what is wrong with a command line before it starts anything, and a missing checkpoint folder stops it with exit 2 and a message that names the folder. Each job's cells are listed in `scripts/bench-config.json` under `modes`, where the first cell of a list is the job's reference cell.

### Comparing reply hashes

```bash
scripts/bench.py compare-hashes bench-results/<run id> bench-reference/<chip>-<cores>c-<memory>g/<lesto version>/<published run id>/reply-hashes.json
```

It prints, per cell of your run, `SAME DIGEST <cell>`, `DIFFER <cell> <n>` (the number of differing turns) or `NOT IN REFERENCE <cell>`, then `MISSING IN RUN <cell>` for each published cell your run lacks; it exits 1 when any cell is missing, so a partial rerun never reads as a match. Published runs live under `bench-reference/<chip>-<cores>c-<memory>g/<lesto version>/<run id>/`, each folder holding `reply-hashes.json` and `meta.json` (and `quality-items.json` for a quality run). A match is expected only on the same chip and core count, the same Lesto build and the same checkpoint fingerprint (`meta.json` records the fingerprint of every checkpoint and drafter, hashed over every file's name and bytes). On another Mac a different digest is not a defect.

## Other engines

The same set measures the other Mac engines (mlx-lm, mlx-vlm, mlx-serve, vllm-mlx and oMLX), each beside a Lesto S0 cell, block by block in alternating order, on the standard checkpoint. Each engine is the latest final release on the day of the run, unpatched and at its defaults, and its version is recorded in `meta.json`; a patched engine is a separate row named as patched. Each engine in `scripts/bench-config.json` states exactly one closed rule for reading its version, a Lesto engine included, and a method 3 job or a quality run refuses (exit 2, before any server starts) an engine with no rule, two rules, or a version that is empty or not a release number. A release number is three or four dot-separated digit runs (`26.12.2`, `1.2.3.4`), nothing before or after it; only a Lesto engine's word carries, and must carry, `-<sha>` after it. The two rules: `version_package` `{"python": <the absolute path of the engine's venv python>, "dist": <its distribution name>}` runs that python with `-I` and an empty environment to print the installed package's version, which must be one release number and a newline, recorded as `<dist> <version>` (mlx-lm, mlx-vlm, vllm-mlx and oMLX, each in its own venv under `~/engines-pub`); `version_prefix` reads the `version` command's stdout, split on newline characters only, takes the one line that starts with the prefix at column 0 and reads the word after it up to a space or the line's end, recorded as that line (mlx-serve by `mlx-serve `, whose `--version` prints `mlx-serve <version> (<variant>)` after a `[mem]` line on stderr; every Lesto engine by `lesto `). The command must exit 0. Each cell reads its engine's version again after its rest, right before its first server, and a quality run before each part's server, and is dropped when it no longer passes the rule or differs from the first reading. Method 2 records the same reading and never refuses on it.

- Every engine gets the same `/v1/chat/completions` request as above and applies the checkpoint's own chat template. Turn 1's prompt token count must equal Lesto S0's for the same messages (otherwise the cell is dropped with both counts), and the reasoning check drops a cell whose engine ignored `chat_template_kwargs`. Such an engine gets its own thinking-off flag in the config (`"thinking_off"`), never a changed prompt.
- Replies differ across engines, since each engine's kernels round in their own order, so byte identity is not expected and no engine other than Lesto gets a label. Each engine's 210 reply hashes are published beside its speed as a record, and each engine runs the quality suite: its accuracy per part with its interval, and the paired difference against Lesto S0.
- An engine that cannot load the checkpoint, crashes, refuses a 16k prompt or needs a patch is listed with its error and version, never left out.

## Stated limits

- **The Lesto checkpoint's reference cell (L0ref) is run once per job, so its own determinism is not checked.** S0's repeat shows that the same binary decodes deterministically on the standard checkpoint only. The Lesto checkpoint job prints this as its `LIMIT` line.
- **Quotations inside the set's articles** are reproduced as Wikipedia publishes them and are not separately checked (see the set above).
- **Byte identity is measured on general-70** (English and Italian, 1k to 16k, greedy, thinking off, one user at a time): another prompt, language, sampling setting or number of users is not covered. Several users at once are not measured.
- **Exact compares cells of one run.** A published hash file does not prove a label on your machine; run the job.
- **Quality is bounded, not equal.** Same quality means the paired loss is shown to be under the margin, with the interval printed. The suite covers English math and English and Italian knowledge questions, and does not cover other languages or tasks.
- **A row's flags and environment are part of the claim.** They are in `meta.json`; read them before drawing a conclusion from a row.
- **Machines other than the M4 Pro** give their own numbers and are not compared with the published ones.
