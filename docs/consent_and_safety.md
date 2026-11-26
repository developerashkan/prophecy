# Consent wording and safety scripts (draft for review)

**Status: DRAFT.** Before any launch, the safety scripts need review by a clinician and by someone
who knows the crisis services in each country served. The consent wording needs review by counsel
wherever biometric or health-data law applies. The research flagged Illinois, Texas and Washington
if US users are possible, and the EU if that market is ever considered.

## Tone hints (opt-in)

Off until the user turns it on, by saying "turn on tone hints" or with `SVA_TONE=1`.

What the agent says when it is turned on (the LLM phrases it, from this instruction):

> Tone hints are on: I'll adapt my pace to how you sound. Nothing is stored, and you can say "turn
> off tone" at any time.

What it does:

- It listens to how each of your turns sounds (energy and brightness, not your words) and keeps a
  smoothed reading for this conversation only.
- If you sound low on energy or tense, it speaks more gently and briefly. When you're practising
  English, it skips corrections that turn.
- At most once per conversation, if this lasts, it may ask how you are doing. It never tells you
  how you feel or sound.

What it does not do:

- It stores nothing: no audio, no scores and no history after the call.
- It never diagnoses, and it never uses the reading for anything except this conversation.
- It never decides anything about safety. Safety scripts respond only to your words.

Known limits:

- Tone models are unreliable on natural speech; the best published systems reach about 0.40
  macro-F1 over eight classes.
- They can be less accurate for some groups, for example by gender.
- They were not validated on Persian.

That is why the hint only changes harmless things (pace, warmth, length) and stays neutral when
unsure.

## Wellbeing channel (opt-in, separate consent, shadow mode)

Off unless enabled with `SVA_WELLBEING=1` and a passphrase (`SVA_WELLBEING_PASSPHRASE`) that
encrypts the store. It is never switched on in conversation. Consent is recorded in the store
(`conversation-shadow-v1`).

Consent text to show before enabling:

> With this on, the voice assistant passes what it hears from you to your personal voice-biomarker
> diary, as a second source next to your daily recording. From each turn it keeps only a few
> numbers about how you spoke (speaking rate, pauses, pitch range). It never keeps the recording.
> The numbers are encrypted on this device. They are compared only with your own usual pattern,
> never with other people. Nothing is diagnosed or named, and for now the assistant does not act on
> it at all: it only logs a status so you can compare it with how you actually felt. You can turn
> this off, and delete everything, at any time.

How it works:

- **Per turn:** the voice-biomarker quality gate runs, and turns that fail it, or are shorter than
  2.5 s, are discarded.
- **Per day:** the turn features are aggregated into one "conversation session" in its own store
  (`<user>-conversation`), so this channel has its own baseline.
- **Statuses:** calibrating (the first 14 days or 10 sessions), stable, minor change, sustained
  change.
- **Shadow mode:** the status goes to `data/wellbeing/shadow.jsonl` and changes nothing the agent
  says.

Behaviour reserved for after a pilot, unchanged from the design:

- Calibrating and stable change nothing.
- A minor change brings at most the project's reassuring wording.
- A sustained change needs your own confirmation first. Only then may the agent offer, once and
  opt-in, a gentle observation and a question ("you sound a little different from usual this week;
  how are you?").

The agent never names a condition. There are no screening, detection or "early warning of illness"
claims, in speech or in any product description.

Deleting everything: `vb delete --user <user>-conversation` in the voice-biomarker project (or
delete its folder under `data/users/`), plus `data/wellbeing/`.

## Safety scripts (always on; content-driven)

These are triggered only by what the user *says*. A calm-sounding voice never rules risk out, and
an acoustic reading never triggers a script. The LLM does not write or soften the script. The
user's words stay in the conversation history, and the script is spoken as is.

### Crisis: the user talks about harming or killing themselves

English:

> Thank you for telling me. I'm really glad you said it out loud, and I'm taking it seriously. You
> deserve support right now from a person who can help. If you might act on these thoughts, please
> call your local emergency number now. Otherwise, please reach out to a crisis line in your
> country, or to someone you trust, today. I'm here and I'll keep talking with you.

Persian:

> ممنونم که به من گفتی. خوشحالم که این را گفتی و آن را جدی می‌گیرم. تو الان سزاوار کمک از کسی هستی
> که بتواند کمکت کند. اگر ممکن است بر اساس این فکرها کاری کنی، لطفاً همین حالا با شماره اورژانس محلی
> تماس بگیر. وگرنه، لطفاً امروز با یک خط کمک بحران در کشورت یا با کسی که به او اعتماد داری تماس بگیر.
> من اینجا هستم و با تو حرف می‌زنم.

### Urgent symptom: chest pain, trouble breathing at rest, coughing up blood

English:

> That sounds important, and I'm not able to check it from here. Chest pain, trouble breathing at
> rest or coughing up blood can need urgent care, so please contact a doctor or your local
> emergency number now.

Persian: see `sva/affect/safety.py`.

### Review checklist before launch

- [ ] A clinician reviews both scripts, in both languages.
- [ ] Country-specific crisis resources are verified for each market. **No crisis number was
      verified for Persian speakers. None is hard-coded, and none should be added unverified.**
- [ ] The trigger patterns are reviewed for misses (including colloquial and indirect phrasing) and
      for false triggers (figures of speech). Unit tests cover the obvious ones.
- [ ] The agent's behaviour after the script is decided. For now the conversation simply goes on,
      with the LLM seeing the user's words and the script in its history.
- [ ] Logging is decided: what is recorded when a script fires. For now only the kind and the
      language are counted, in memory.
