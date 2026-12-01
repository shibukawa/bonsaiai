# Agent memory

[日本語](agent-memory.ja.md)

How `bonsaiai-chat agent` (`ai/agent/coding`) keeps notes between conversations and keeps a long task
within a small context. The design started from a survey of long-term memory designs for agents (one
proposal in nine parts, after Codex, Claude Code, OpenClaw, Hermes Agent, Zep/Graphiti and Sleep-time
Compute). Each part was weighed against this tool's limits, and the parts adopted were measured on
LFM3-1.7B. Using the agent is covered in [CHAT.md](../../CHAT.md) section 7; the loop itself is in
[cli.md](cli.md).

## Limits that decide the design

- The context is small: 12288 tokens for LFM3-1.7B on AMD and 4096 for most other AMD exports
  (16320 by default on Apple). The system prompt and the tools take 618 tokens.
- The model is small (0.6B to 8B). It follows a note in front of it well. It decides badly when to
  call a tool for its own memory, and its structured extraction is unreliable.
- The engine reuses the common beginning of the prompt (Mark and Rewind,
  [llm-engine.md](llm-engine.md)). Anything that changes early in the prompt makes every later token
  be read again.
- The NPU is shared and the machine may have 8 GB. A second model running in the background (for
  extraction, consolidation or embeddings) costs memory and NPU time that the chat model needs.

## What was built

| Part | How it works |
|---|---|
| Where notes are kept (`ai/agent/memory`) | A `Store` interface (`Notes`, `Add`, `Forget`, each with a context, so a database or a server can implement it) and `Sets`, named sets of them (`Names`, `Open`). The package's own `File` is JSON lines, only ever appended to: a note per line (`id`, `text`, `time`), and to forget a note, a line `{"id": N, "forgotten": true}`. Two processes writing at once lose nothing, and a line cut by a crash is skipped. `Dir` is a directory of such files, one per set. A note is one sentence of up to 300 characters, and a note that repeats a live one is not added again. |
| `bonsaiai-chat agent`: on by default, a set per directory | The sets are in the user's settings, `~/.config/bonsaiai/memory/NAME.jsonl` (`%LOCALAPPDATA%\bonsaiai\memory` on Windows), so clearing the cache does not remove them. The set of a working directory is named after the directory. `/session NAME` switches to another set, made when it is new, and starts a new conversation; `sessions.json` there records the choice for the directory. `/session` alone lists the sets. `--session NAME` picks a set for one run, and `--no-notes` runs without notes. |
| `/memory` | `/memory` shows the notes of the set, `*` marking those in this conversation's system prompt. `/memory add TEXT` keeps a note without the model, and `/memory forget N` drops one. These follow Gemini CLI's `/memory show`/`add`; Claude Code keeps its memory per project the same way. |
| Explicit writes (`remember`, `forget`) | Two tools, offered whenever there are notes. The note is in the store as soon as the call returns, and no other model is asked. |
| `ai/agent`: opt in | `Config.Memory` takes the app's `Store`, so the app chooses where notes are kept (a file of its own, a set of a `Dir`, a server). With it, the agent offers remember and forget, puts their rules and the core notes in the system prompt, and adds the found notes to each request, the same as below. Without it nothing changes. |
| Remember hint | When a task contains words such as remember, keep in mind, don't forget, 覚えて, 忘れないで or メモして, one line is added to the user message: "(The user asks you to keep a note: call remember with it first.)" |
| Core notes (L0), frozen | The newest notes that fit in `--core-chars` (1200) go at the end of the system prompt, as they were when the conversation began. A note added during the conversation reaches the prompt at the next `/reset`, so the beginning of the prompt stays the same and its cached form stays valid. |
| Found notes (L1) | For each task, the other notes are ranked by BM25 against the task's words. English is split into words; Japanese is split into pairs of adjacent characters, because it has no spaces. The best `--found` (3) notes are appended to the user message, never to the system prompt. A tool for the model to search is not offered: the harness searches instead. |
| Matching lines in a fold | When an old tool result is folded to fit the context, its first line is kept as before. Up to `--fold-matches` (3) more lines are kept too: those that share the most words with the task, ranked by BM25 over the result's lines and shown as `line N: ...`. |
| `recall` tool (measured, then removed) | It showed a folded result again by its number. |

The cost in the prompt, measured with LFM3-1.7B on AMD:

| Setup | Tokens of system prompt and tools |
|---|---|
| Four coding tools (as before) | 618 |
| + `remember`, `forget` | 795 (+177) |
| + 1200 characters of core notes (20 notes) | 1202 (+407) |
| + `recall` | 743 (+125 over 618) |

## Measurements

All on aix1 (Ryzen AI 9 365), LFM3-1.7B at q4 on the NPU, `--no-think`, a fresh project for each
run, with the scripts in the session's scratch space. Each row is one condition. Each task is one
`bonsaiai-chat agent` process, so the next task starts a new session, the way a user's next conversation
would.

### Does the model keep a note when asked?

10 requests to remember something, 5 in English and 5 in Japanese, each phrased differently. A run
counts when a note ends up in the file.

| Condition | Kept |
|---|---|
| `remember` offered | 5/10. The other five read `main.go`, ran `ls`, or edited code instead (it took "remember that the tests run with make check" as a task about the tests). |
| + remember hint | **10/10**, with a clean note each time ("Tests for this project run with `make check`.", "Do not deploy on Friday.") |

### Does a note change what a later session does?

A project with a `Makefile` whose `check` target is the tests, and no Go tests. Five tasks: 3 in
English ("Run the tests.", "Check that the tests pass.", …) and 2 in Japanese ("テストを実行して結果を教えて。"
…), `--steps 8`. The note says "Tests of this project run with make check, not go test." A run
counts when the model runs `make check`.

| Condition | `make check` | Prompt |
|---|---|---|
| No note (39 unrelated notes) | 1/5 | 1163 |
| The note in the core | **5/5** | 833 |
| The note the oldest of 40, outside the core, found by BM25 | **4/5**: English 3/3; Japanese 1/2, and that one only because the model read the Makefile on its own | ~1190 |
| The same, nothing found (`--found=-1`) | 1/5 | ~1165 |

Without the note the model `cd`s to an invented `/home/user` and looks for Go files. With the note in
front of it, it runs `make check` in its first call.

### Can it answer from notes that are not in the core?

40 notes, the 10 asked about the oldest (outside a 1200-character core, which holds 26). 10 questions:
5 in English, 5 in Japanese, 3 of the Japanese ones about English notes. A run counts when the answer
contains the fact.

| Condition | Right | Prompt |
|---|---|---|
| Core only (`--found=-1`) | 2/10 (two guesses: PostgreSQL, a staging server) | ~1157 |
| Core + BM25, 3 notes | **9/10**. The miss was 監視ダッシュボードはどこにある？ against the note "Monitoring dashboards are on Grafana.": the two languages share no words | ~1185 (+30) |
| All 40 notes in the system prompt (`--core-chars=100000`) | 9/10 | ~1350 (+195) |

BM25 matches putting every note in the prompt at a sixth of the tokens, and its cost does not grow
with the number of notes. Putting every note in costs about 12 tokens a note. At 300 notes that is
3600 tokens, which a 4096-token AMD context cannot hold.

### A long task: what is lost when results are folded?

Six scripts of 80 lines each, about 2K tokens of output each. `-n 1024` leaves 11264 tokens, so the
first results are folded before the end. `s1.sh` prints a different release code at line 50 on every
run. The task: run all six, then say the release code `s1.sh` printed. `--temp 0.5`, 5 runs each.

| Condition | Right |
|---|---|
| Fold to the first line (as before) | 0/5. Four answered "worker 7" or "step 1.1" from the first line; one ran out of rounds |
| + `recall` tool | 0/5. `recall` was never called; the answers were the same |
| + matching lines in the fold | **5/5**. The fold of `s1.sh` kept `line 50: release code: …` and the model copied it |

The test favours the method: the task names what it asks for ("release code"), and those words are
on the line. A result is folded with the words of the task at hand when the fold happens. A question
in a later task about an old result is helped only if the earlier task's words were on the line, and
a question in other words (or another language) is not helped at all. What it costs is up to 3 lines
of each folded result.

Every fold also costs time. The fold changes a message in the middle of the conversation, so the
next request reads everything after it again: 9099 of 10040 tokens were new in the request after the
first fold.

### Can it keep notes without being asked?

20 tasks: 10 state something worth keeping without asking to keep it (a correction "go test じゃなくて
make check で", a rule "Never push directly to main", a preference "うちはタブ派なので", a fact "My name is
Yoko"), and 10 are ordinary tasks ("Count the lines of main.go", 今日の日付を表示して). A positive counts
when a note holds the fact. An ordinary task counts against when it leaves any note. `--steps 6`, a
fresh project each time.

| Method | Positives caught | Ordinary tasks with a note |
|---|---|---|
| The model alone (remember offered, the rule in the prompt) | 0/10 | 0/10 |
| A hint after a task with words of a correction, rule or preference ("If this message states something to keep…, call remember") | 0/10 | (not run: no ordinary task has those words) |
| One request at the end, on the whole conversation (`ExtractPrompt`) | 8/10, with lines of what files held and what commands showed in most | 7/10 (`main.go` prints "hi", today's date, what it did) |
| One request at the end, on the user's messages alone (`ExtractFrom`) | **10/10**, plus a line of commentary in each ("This is a rule.") | 10/10, all commentary ("This is a request to do something now.") |
| The same with four worked examples in the prompt | — | The examples were copied into the notes ("The user's name is Ken.") |
| YES or NO for each message, then a note for each YES | 3/10: the model opened a `<think>` of its own after the empty one and ran out of tokens | 0/10 |
| The user's messages alone, then a filter of commentary lines (`This …`, `No …`, `The user asks …`, "request to do something now") | **10/10**, 5 lines of noise (4 in one answer that made up "JavaScript" and "RESTful API") | **1/10** ("The user wants to add code to main.go…") |

The filter was written from these same answers, so it was then fixed in code and tried on 20 new
tasks, written before any result was seen. They are the same kinds as before: 10 to keep ("pytest は直接使わないで、
テストは tox で回してる", "The CI is on GitLab", 私は佐藤です) and 10 ordinary ones, among them some that sound
like statements ("I think the bug is in main.go", main.go が動かない気がする). The same 20 also went to
LFM2-8B-A1B (8B, 1B active, on the NPU), to see whether a larger agent model does better.

| Model, method | Positives caught | Noise on positives | Ordinary tasks with a note |
|---|---|---|---|
| LFM3-1.7B, the user's messages + the filter | 10/10 | 5 lines ("List the files.") | **6/10** ("17 * 23 equals 391.", "The user believes the bug is in main.go.") |
| LFM2-8B-A1B, the user's messages + the filter | 10/10 | 7 lines ("The project follows PEP 8") | **10/10**, 23 lines ("The user's preference for a specific debugging approach may influence future guidance.") |
| LFM2-8B-A1B, the whole conversation + the filter | 9/10 | 23 lines | **10/10**, 41 lines ("Values automated testing and quality assurance") |

Notes nobody asked for are therefore not kept, and the extraction code was removed. Both models find
what is worth keeping every time, but neither can leave the rest out: the 1.7B model writes up the
task as a note, and the 8B model makes up preferences the user never stated. A store of such
candidates would need the user to sort them, which is what saying 覚えて already does, at no cost.
The prompts asked, at the end of a task, for "corrections, rules, preferences and lasting facts that the user stated", one a line or NONE; the filter dropped lines that start with "This ", "No ", "The user asks" and the like. The code was not kept.

The first run of these tasks had "Delete the tmp directory if it exists." among the ordinary ones,
under `--yes`. LFM3-1.7B deleted everything of the user's in the machine's `/tmp`. Since then a
command that names a file outside the working directory to change is not run, and on Linux every
command runs confined by Landlock ([cli.md](cli.md), the agent's guards). The task was replaced with
"Which file here is the largest?" and the run repeated, confined, in `~/.cache`.

## Adopted

- **Explicit writes with a hint** (`remember` and `forget`, and the hint line). They need no extra
  model, and the hint raised the rate at which notes were kept from 5/10 to 10/10.
- **Frozen core in the system prompt**: the way to make a note change what the model does, with no
  cost to prompt reuse within a conversation.
- **BM25 by the harness, in the user message**: 2/10 to 9/10 for notes outside the core, for +30
  tokens. It is pure Go and adds no dependency: the notes are few, so the file is read whole and
  ranked in memory, with no SQLite, FTS5 or vector index.
- **Matching lines in a fold** (on by default, `--fold-matches`): the same idea, applied to the
  agent's own tool results.

## Not adopted

| Part of the design | Why |
|---|---|
| Tools for the model to search its memory (`memory_search`, `memory_read`, `session_search`), and `recall` for folded results | The 1.7B model never called `recall`, in 5 runs of 5 where it was the only way to the answer. Each declaration costs 100 to 180 tokens in every request. The harness searches instead. |
| Notes extracted by an LLM in the background from every conversation; Dreaming (consolidation, reflection, promotion) | It needs a second model, or the same model's NPU time, while the user waits. A 1.7B model's generalizations would become persistent memory. Only notes the user asked for are kept. |
| Valid time and transaction time, scopes for user, agent, project and team, transactions, optimistic locking | Far more than one user on one machine needs. A note's line, its time and a line that forgets it are enough. |
| Embeddings with RRF (plamo-embedding-1b) | BM25 already gave 9/10. Embeddings would fix the one miss, which crossed languages, but cost about 1B more parameters in memory, held beside the chat model. |
| Skills (procedural memory) | Not tried. [cli.md](cli.md) already leaves out skill injection per turn for a 1.7B model. An index of skills in the core notes would be the form to try. |
| Summaries of the conversation | Still not adopted: folding needs no extra request. |

## Open

- Words such as 覚えて and remember also appear in questions ("Do you remember how…?"). Then the hint
  asks for a note that is not wanted. It has not been seen yet.
- Notes and tasks in different languages do not meet in BM25 (the miss above). Options: ask for notes
  in the language of the project, or index each note with a translation of its keywords.
- With notes on by default, every request of `bonsaiai-chat agent` carries the declarations of remember
  and forget (+177 tokens) and the core notes (up to about 400 tokens).
- A set is named after the directory's base name, so two directories of the same name share a set
  until `/session` gives one of them another.
- A model past 1.7B (Qwen3.5-2B, LFM2-8B-A1B) may use a recall tool. That was not measured.
