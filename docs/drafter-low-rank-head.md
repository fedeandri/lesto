# The Low-Rank Drafter Head and Its Built-In Matrix

By default the assistant drafter's greedy draft takes a cheaper way. The drafter's state is projected on 320 directions,
every head row is scored there, and only the 256 best rows are scored with the served 4-bit head (`src/drafter_low_rank_head.zig`).
The full model still checks every draft, so a missed row can cost an accepted draft and never puts a different token in the reply.
`LESTO_DRAFTER_LOW_RANK_HEAD` changes it:

| Value | Meaning |
|---|---|
| unset or `1` | on, with the matrix built into the binary |
| `0` or empty | off, the whole head serves |
| any other text | on, with the safetensors file at that path: one tensor, `projection`, bf16 [1024, 320] |

It needs the drafter's 4-bit head and a greedy request. When the file is missing, unreadable or of another shape, when the drafter's head has another
shape, or when the pick fails its test run at startup, Lesto logs one `[drafter-low-rank-head] off` line with the reason and the whole head
serves.

## The built-in matrix

`src/drafter_low_rank_projection.bin`: 655,360 bytes, bf16 little endian, 1,024 rows of 320 values, sha256
`3ba057c313e61e71af939a0dbfc633eaff750efadb7cad5948cb0d7382fdea48`. A test compares the embedded bytes with that value.

It was made for Google's Gemma 4 26B-A4B assistant drafter (`google/gemma-4-26B-A4B-it-assistant`). One matrix serves the whole vocabulary and
the Latin list: over 70 conversations with prompts of 1k to 16k tokens, the Lesto checkpoint gave the same replies with this matrix as with the whole head, at
0.07% fewer tokens a round, and a matrix made from that checkpoint lost the same 0.07%. **A different drafter of the same shape would use it too:** its replies stay right, but it may lose accepted drafts. Give it a file of its
own, or switch the head off.

### How it was made

1. **Texts.** 118 prompts: passages of Project Gutenberg books 1342, 1228, 2701, 1661, 45334, 52484, 13951, 17489, 22367 and 2000, questions in
   twelve languages from `CohereLabs/aya_dataset`, and coding tasks from `openai/openai_humaneval`. Their licences are in `NOTICE`.
2. **Vectors.** The standard checkpoint answered each prompt greedily with the drafter at block 3, in mlx-vlm 0.7.10, up to 160 tokens a reply. At every
   draft of a complete round, the input of the drafter's head was kept: the state of 1,024 values after its final norm. That gave 15,134 vectors.
3. **Directions.** From all kept vectors `h`, the 1,024 by 1,024 average of `h` times its own transpose, with no mean removed, in float64. Its 320
   eigenvectors with the largest eigenvalues, largest first, are the columns.
4. **Rounding.** Each value to the nearest bf16, ties to even.

The matrix holds averaged directions only: no text, and no vector of a single token.
