"""End-of-session tutoring report: corrections by vote, drift, recurring errors.

Runs after the conversation, never during it, so it cannot add latency (the
local llama.cpp server serves one request at a time; a grammar pass during
the call would queue the next reply behind it).

* Grammar: each verbatim user turn is checked ``votes`` times at a non-zero
  temperature, and only corrections proposed by a majority are kept. LLMs
  over-correct, and voting across samples raises precision
  (arXiv 2605.13624). A correction whose "wrong" text is not in the verbatim
  transcript is dropped: the agent never corrects words the learner did not
  say. (Moonshine reports no word confidences, so low-confidence words cannot
  be excluded yet.)
* Drift: sentence length of each reply in tutoring mode, by turn index, to
  show whether the policy held over the session.
* Recurring errors: corrections that repeat across sessions are kept in the
  durable profile; the Persian-L1 watch list from the report is listed so a
  pronunciation scorer can be pointed at it.
* Pronunciation: needs a dedicated scorer (Azure Pronunciation Assessment;
  the chat LLM must not judge it). Reported as not run without AZURE_SPEECH_KEY.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter

from sva.tutor.profile import TutorProfile

# Persian-L1 English pronunciation watch list (report, from small Iranian studies).
PERSIAN_L1_WATCH = ["/w/ said as [v]", "/θ/ said as [t]", "/ð/ said as [d]", "a vowel inserted before s-clusters (\"estop\")"]

GRAMMAR_PROMPT = (
    "You check English spoken by a language learner. Find only clear grammar or word-choice "
    "errors. Answer with JSON only: a list of {\"wrong\": exact words copied from the text, "
    "\"right\": the corrected words}. Do not rewrite the whole sentence, and do not change "
    "style, punctuation or capital letters. If there are no errors, answer [].\n\n"
    "Example text: She go to school and have two brother.\n"
    "Example answer: [{\"wrong\": \"She go\", \"right\": \"She goes\"}, "
    "{\"wrong\": \"have two brother\", \"right\": \"has two brothers\"}]"
)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _parse(raw: str) -> list[tuple[str, str]]:
    m = re.search(r"\[.*\]", raw or "", re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and isinstance(it.get("wrong"), str) and isinstance(it.get("right"), str):
            w, r = it["wrong"].strip(), it["right"].strip()
            if w and r and w.lower() != r.lower():
                out.append((w, r))
    return out


def vote_corrections(text: str, ask, votes: int = 3) -> list[dict]:
    """Keep the error spans a majority of ``votes`` samples flag.

    ``ask(prompt, text) -> str`` is one sampled model answer. Samples phrase the
    same error differently ("don't like" / "don't"), so votes are grouped by
    the flagged span: spans that overlap count as one, and the fix proposed
    most often is kept. A span that is not in the learner's words never
    counts, so a sample that "corrects" a right word into a wrong one (a
    small model flipping "went" to "go") cannot win.
    """
    low = text.lower()
    groups: list[dict] = []  # {"span": lower wrong, "votes": n, "fixes": Counter, "wrong": original}
    for _ in range(votes):
        hit = set()
        for w, r in _parse(ask(GRAMMAR_PROMPT, text)):
            wl = w.lower()
            if wl not in low or len(wl) > 0.8 * len(low):  # not the learner's words, or the whole sentence
                continue
            g = next((g for g in groups if wl in g["span"] or g["span"] in wl), None)
            if g is None:
                g = {"span": wl, "votes": 0, "fixes": Counter(), "wrong": w}
                groups.append(g)
            elif len(wl) < len(g["span"]):
                g["span"], g["wrong"] = wl, w  # keep the tightest span
            g["fixes"][r] += 1
            if id(g) not in hit:  # one vote per sample per error
                hit.add(id(g))
                g["votes"] += 1
    need = votes // 2 + 1
    return [{"wrong": g["wrong"], "right": g["fixes"].most_common(1)[0][0], "votes": g["votes"]}
            for g in groups if g["votes"] >= need]


def openai_asker(base_url: str, model: str = "local", temperature: float = 0.5, api_key: str = "local"):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    def ask(prompt: str, text: str) -> str:
        r = client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=160,
            messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}],
        )
        return r.choices[0].message.content or ""

    return ask


def build_report(profile: TutorProfile, verbatim: list[dict], replies: list[str], ask=None, votes: int = 3) -> dict:
    tutoring_turns = [v for v in verbatim if v.get("goal") == "tutoring"]
    corrections = []
    if ask is not None:
        for v in tutoring_turns:
            for c in vote_corrections(v["text"], ask, votes):
                corrections.append({**c, "said": v["text"]})
    # Recurring: the same correction seen before (durable) or twice this session.
    seen = Counter((c["wrong"].lower(), c["right"].lower()) for c in corrections)
    known = {(e["wrong"].lower(), e["right"].lower()): e for e in profile.recurring_errors}
    for key, n in seen.items():
        if key in known:
            known[key]["count"] += n
        else:
            profile.recurring_errors.append({"wrong": key[0], "right": key[1], "count": n})
    recurring = [e for e in profile.recurring_errors if e["count"] >= 2]

    drift = []
    for i, text in enumerate(replies):
        lens = [len(s.split()) for s in _sentences(text)] or [0]
        drift.append({"turn": i + 1, "max_words": max(lens), "mean_words": round(sum(lens) / len(lens), 1),
                      "within_15": max(lens) <= 15})
    held = sum(d["within_15"] for d in drift)
    return {
        "profile": profile.effective(),
        "changes": profile.log,
        "turns": len(verbatim),
        "tutoring_turns": len(tutoring_turns),
        "corrections": corrections,
        "recurring_errors": recurring,
        "policy_held": f"{held} of {len(drift)} replies kept sentences to 15 words or fewer" if drift else None,
        "drift": drift,
        "pronunciation": ("Azure Pronunciation Assessment configured" if os.environ.get("AZURE_SPEECH_KEY")
                          else "not run: needs a pronunciation scorer (AZURE_SPEECH_KEY); the chat LLM does not judge it"),
        "watch_list": PERSIAN_L1_WATCH if profile.get("first_language") == "fa" else [],
    }


def render_md(r: dict) -> str:
    lines = ["# Practice session report", ""]
    if not r["tutoring_turns"]:
        lines += ["This session was plain conversation, so there is nothing to review.", ""]
    else:
        lines += [f"{r['tutoring_turns']} of your {r['turns']} turns were English practice.", ""]
        if r["corrections"]:
            lines += ["## Things to fix", "", "| You said | Better | Agreed by |", "|---|---|---|"]
            for c in r["corrections"]:
                lines.append(f"| {c['wrong']} | **{c['right']}** | {c['votes']} of 3 checks |")
            lines.append("")
        else:
            lines += ["No clear mistakes this time. Nice work.", ""]
        if r["recurring_errors"]:
            lines += ["## Keeps coming back", ""] + [f"- \"{e['wrong']}\" → \"{e['right']}\" ({e['count']} times)"
                                                      for e in r["recurring_errors"]] + [""]
    if r["policy_held"]:
        lines += [f"Tutor check: {r['policy_held']}.", ""]
    lines += [f"Pronunciation: {r['pronunciation']}.", ""]
    if r["watch_list"]:
        lines += ["Sounds to listen for (common for Persian speakers): " + "; ".join(r["watch_list"]) + ".", ""]
    if r["changes"]:
        lines += ["Settings changed this session: " + "; ".join(f"{c['field']} → {c['value']} ({c['scope']})"
                                                             for c in r["changes"] if c["op"] != "pass") + "."]
    return "\n".join(lines) + "\n"
