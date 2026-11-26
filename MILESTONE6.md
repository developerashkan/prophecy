# Milestone 6 (weeks 8–9), 26 Nov 2026: English-tutoring mode

**Status: met on the on-device stack.** The exit criterion is that the policy persists and adds no
latency.

- **The policy persists.** It is re-injected before every reply. A 30-turn test checks that each
  inference carries exactly one fresh policy note while the stored history stays untouched.
  Durable settings survive the session (saved on the device). Session settings ("just chat
  today") expire with it.
- **It adds no latency.** Goal detection is compiled patterns and injection is a list copy: at
  most **103 µs per turn** in the live replay. Grammar analysis runs after the session, so the
  conversation pays nothing for it. Pronunciation scoring would run on a separate service
  (Azure) and is not wired here.

## What it does

Say **"Can you help me improve my English?"** (or «می‌خوام انگلیسی‌ام رو تقویت کنم») and the agent
switches to practice mode:

- **Short, warm replies** with sentences of at most 15 words, ending with a question that
  invites you to speak.
- **In-flow recasts.** When you make a mistake, the agent repeats the corrected phrase naturally,
  with no grammar lecture. From the replay:

  | You said | The agent replied |
  |---|---|
  | "Yesterday I go to the market and buyed some apples." | "Great! You went to the market yesterday and bought some apples. How about you?" |
  | "My friend don't like cooking…" | "That's interesting! Your friend enjoys eating outdoors. How about you?" |

  The second reply rephrases rather than recasting "doesn't like". The 1.5B local model is
  uneven at this.
- **A longer end-of-turn window** (1.6 s instead of 1.2 s): learners pause longer while
  formulating, and cutting them off costs more than a slower reply.
- **Deterministic controls**, not requests to the LLM. "Speak slower" («آروم‌تر حرف بزن») sets
  Piper's speech rate to 1.25× slower. "Explain in Farsi" allows a short Persian hint.
- **A practice report after the session** (`data/tutor/report-*.md` for live calls,
  `tutor_report.md` with `--tutor-report` in replay). It covers:
  - mistakes, each confirmed by a majority vote
  - errors that keep coming back across sessions
  - whether the reply style held over the session
  - sounds Persian speakers often find hard

Other requests it understands, each with a scope:

| Request | Field | Default scope |
|---|---|---|
| "help me improve my English", "be my English teacher" | goal → tutoring (+ recasts) | durable |
| "just chat", "stop the lesson" | goal → chat | session |
| "don't correct me" / «تصحیح نکن» | correction → off | session |
| "correct my mistakes" | correction → recast (+ tutoring) | durable |
| "speak slower" / «آروم‌تر» | speech rate → slow | session |
| "explain in Farsi" | scaffold language → Persian | session |
| "I'm a beginner / intermediate / advanced" | CEFR level → A2 / B1 / C1 | durable |

"today" or "for now" makes any request session-only; "always" or "from now on" makes it durable.

## How it is built (`sva/tutor/`)

- **`profile.py`** is a closed schema: goal, correction policy, speech rate, scaffold language,
  CEFR, first language, and recurring errors. It uses CarMem's append / pass / update
  operations, so a change of mind replaces a value instead of contradicting it. Durable values
  are saved to `data/tutor_profile.json` (gitignored, on the device).
- **`detect.py`** holds the English and Persian request patterns, plus the scope markers.
- **`lane.py`** has two processors around the user aggregator.
  - **`TutorTap`** sits after the turn service:
    - It detects requests on the committed transcript and stores them.
    - A speculative reply is drafted under the *pending* change, and a withdrawn speculation
      never changes the profile.
    - It keeps the verbatim transcript.
    - **Commit gate:** if the reply in flight was drafted under a different policy than the
      committed text needs, it is withdrawn and relaunched before the transcript passes on. So
      "…and please correct my mistakes" at the end of a turn never gets an answer written in
      plain-chat mode.
  - **`PolicyInjector`**, before the LLM, puts the compact policy note right before your last
    message, on a copy of the context.
- **`report.py`** checks grammar by **majority vote over 3 samples**. Votes are grouped by the
  flagged span, so "don't" and "don't like" count as one error. A span that is not in your words
  never counts, so a sample that "corrects" a right word cannot win.

  On the 1.5B local model, exact-match voting found nothing: the samples were inconsistent, and
  one flipped "went" to "go". With a worked example in the prompt and span grouping, it found
  both errors in "Yesterday I go … buyed" (3 of 3 votes each) and "don't" (2 of 3), and made no
  correction to a correct sentence.
- **68 unit tests**, all passing (14 new). They cover:
  - the detector (English, Persian, ordinary sentences that must not trigger)
  - profile operations and scope, and persistence across sessions
  - 30-turn re-injection without touching history
  - the commit gate, and that a withdrawn guess changes nothing
  - the TTS rate and the wider endpointing window
  - vote majority, span grouping and the flip filter
  - drift and recurring errors

## Replay, `runs/…_m6_tutor` (4 spoken turns)

The changes worked end to end: goal → tutoring (durable), correction → recast (durable), speech
rate → slow (session). The policy was injected on all 4 replies (max 103 µs), and all 4 replies
kept sentences to 15 words or fewer.

Latency in this run means nothing. Another session's Java build used a median 52% of the CPU,
and free memory fell to 49 MB.

## Gaps found

- **The recogniser is not verbatim.** Moonshine heard "so **we eats** outside" as "so **he
  eats** outside", which fixes the learner's grammar before anyone sees it. This is exactly the
  risk the report raises (Whisper rewrote "there is the uh stars" as "there are stars"). The
  report wants a filler-preserving STT for the verbatim transcript, and Moonshine has no
  disfluency flag. The candidates are a cloud STT with verbatim mode (Deepgram has filler
  words), or a second on-device pass kept only for analysis.
- **No word confidences**, so corrections on low-confidence words cannot be suppressed yet.
- **Pronunciation** needs Azure Pronunciation Assessment (`AZURE_SPEECH_KEY`). The chat LLM must
  not judge it; GPT-4o scored well below specialised assessors. The report lists the Persian-L1
  watch list (/w/→[v], /θ/→[t], /ð/→[d], an inserted vowel before s-clusters) so a scorer can
  focus on it.
- **The small model rephrases instead of recasting** in some replies. A larger cloud LLM should
  follow the recast instruction more closely. The drift check measures sentence length, not
  recast quality.
- **Struggle detection** is not built. Implicit struggle (long pauses, frustration) should lead
  to a spoken offer of practice, never a silent switch; that needs the tone lane (milestone 7).
