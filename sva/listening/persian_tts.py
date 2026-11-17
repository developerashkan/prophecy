"""Blind listening test for free Persian voices (milestone 1, weeks 1–2).

    uv run python -m sva.listening.persian_tts build     # synthesize + write the test page
    uv run python -m sva.listening.persian_tts score listening/persian/results-*.json

What it does
------------
1. Synthesizes the same Persian sentences with every free voice that runs
   on-device here (all Piper/VITS, permissive licences):
       fa_IR-mana-medium     ManaTTS fine-tune (MIT model, CC0 data): the report's pick
       fa_IR-amir-medium, fa_IR-gyro-medium, fa_IR-ganji-medium, fa_IR-reza_ibrahim-medium
   and times each one on this CPU (time to first audio chunk, real-time factor).
2. Writes listening/persian/index.html: for each sentence the clips play in a
   random order under neutral letters, the listener rates naturalness 1–5
   (MOS-style) and picks the most natural, then downloads a results file.
   The voice behind each letter is only in key.json, which the page never loads.
3. ``score`` joins results with the key and ranks voices by mean opinion score.

Not included, and why (see the report's Persian voice table): the Tacotron2
ManaTTS voice (no published checkpoint confirmed), ParsVoice-XTTS (gated,
non-commercial licence), and any paid voice. The HomoFast eSpeak front end
for homographs is not wired in yet, so these clips use plain eSpeak Persian
phonemes: the homograph and ezafe sentences are expected to expose that.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import sva  # noqa: F401  (DLL fix)
from sva.config import MODELS, ROOT

OUT = ROOT / "listening" / "persian"

VOICES = {
    "mana": MODELS / "piper" / "mana" / "fa_IR-mana-medium.onnx",
    "amir": MODELS / "piper" / "fa_IR-amir-medium.onnx",
    "gyro": MODELS / "piper" / "fa_IR-gyro-medium.onnx",
    "ganji": MODELS / "piper" / "fa_IR-ganji-medium.onnx",
    "reza_ibrahim": MODELS / "piper" / "fa_IR-reza_ibrahim-medium.onnx",
}

# (id, register, what it probes, text). Numbers are written as words, as the
# report tells the LLM to do for TTS.
SENTENCES = [
    ("greet", "colloquial", "greeting, rising intonation", "سلام! امروز حالت چطوره؟"),
    ("weather", "formal", "numbers as words", "هوای تهران امروز آفتابی است و دما به بیست و پنج درجه می‌رسد."),
    ("slower", "colloquial", "spoken verb forms", "ببخشید، می‌تونی یه کم آروم‌تر صحبت کنی؟"),
    ("homograph", "formal", "homograph کرم (kerem/kerm)", "این کرم برای پوست خشک خیلی مناسب است."),
    ("ezafe", "formal", "unwritten ezafe chain", "کتاب جدید دوست قدیمی من روی میز است."),
    ("halfspace", "formal", "half-space (ZWNJ) words", "آن‌ها دیروز با بچه‌ها به کتاب‌خانه رفتند."),
    ("surprise", "colloquial", "emotion, exclamation", "واقعاً؟ فکر نمی‌کردم این‌قدر زود برسی!"),
    ("tutor", "colloquial", "the tutoring use case", "اگه بخوای، می‌تونیم همین الان تمرین زبان انگلیسی رو شروع کنیم."),
    ("backchannel", "colloquial", "short backchannel tokens", "آها، فهمیدم. خب، بعدش چی شد؟"),
    ("comfort", "colloquial", "gentle check-in tone", "به نظر می‌رسه امروز یه کم خسته‌ای. می‌خوای آروم‌تر پیش بریم؟"),
]


def _synthesize(voice, text: str) -> tuple[np.ndarray, int, float, float]:
    """Return audio, sample rate, time to first chunk (s), wall time (s)."""
    t0 = time.perf_counter()
    first = None
    chunks = []
    for chunk in voice.synthesize(text):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(chunk.audio_int16_array)
    wall = time.perf_counter() - t0
    audio = np.concatenate(chunks) if chunks else np.zeros(1, np.int16)
    return audio, voice.config.sample_rate, first or wall, wall


def build(seed: int = 11) -> Path:
    from piper import PiperVoice

    rng = random.Random(seed)
    clips_dir = OUT / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    loaded = {}
    for name, path in VOICES.items():
        if not path.exists():
            print(f"skip {name}: {path} missing (run scripts/prefetch_models.py)")
            continue
        loaded[name] = PiperVoice.load(str(path))

    timing: dict[str, list[dict]] = {n: [] for n in loaded}
    key: dict[str, dict] = {}
    items = []
    for sid, register, probe, text in SENTENCES:
        names = list(loaded)
        rng.shuffle(names)
        clips = []
        for i, name in enumerate(names):
            # warm-up once per voice so the first sentence is not penalised
            if not timing[name]:
                _synthesize(loaded[name], "سلام")
            audio, sr, ttfa, wall = _synthesize(loaded[name], text)
            dur = len(audio) / sr
            timing[name].append({"sentence": sid, "ttfa_s": round(ttfa, 3), "rtf": round(wall / dur, 3)})
            letter = "ABCDEFGH"[i]
            token = f"{sid}-{rng.getrandbits(32):08x}"
            sf.write(clips_dir / f"{token}.wav", audio, sr, subtype="PCM_16")
            key[token] = {"voice": name, "sentence": sid}
            clips.append({"letter": letter, "file": f"clips/{token}.wav", "token": token})
        items.append({"id": sid, "register": register, "probe": probe, "text": text, "clips": clips})
        print(f"{sid}: {len(clips)} clips")

    (OUT / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    speed = {
        n: {
            "ttfa_p50_s": float(np.median([t["ttfa_s"] for t in ts])),
            "rtf_p50": float(np.median([t["rtf"] for t in ts])),
            "per_sentence": ts,
        }
        for n, ts in timing.items()
    }
    (OUT / "speed.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    (OUT / "index.html").write_text(_page(items), encoding="utf-8")
    print("\nCPU speed (median over sentences):")
    for n, s in speed.items():
        print(f"  {n:13s} first audio {s['ttfa_p50_s'] * 1000:6.0f} ms   real-time factor {s['rtf_p50']:.3f}")
    print(f"\nopen {OUT / 'index.html'}")
    return OUT


def _page(items: list[dict]) -> str:
    data = json.dumps(items, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Persian voice listening test</title>
<style>
:root {{ --bg:#fafaf8; --fg:#1d1d1b; --muted:#6b6b66; --line:#deded8; --card:#fff; --accent:#2f6f5e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#171716; --fg:#ececea; --muted:#a3a39e; --line:#34342f; --card:#21211f; --accent:#7cc3ad; }} }}
* {{ box-sizing:border-box }} body {{ margin:0; background:var(--bg); color:var(--fg); font:16px/1.5 system-ui,sans-serif }}
main {{ max-width:760px; margin:0 auto; padding:24px 16px 80px }}
h1 {{ font-size:1.5rem; margin:0 0 4px }} .muted {{ color:var(--muted) }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin:16px 0 }}
.fa {{ direction:rtl; font-size:1.25rem; margin:6px 0 12px }}
.clip {{ display:grid; grid-template-columns:2rem 1fr auto; gap:10px; align-items:center; padding:8px 0; border-top:1px solid var(--line) }}
.clip b {{ font-size:1.1rem }} audio {{ width:100% }}
.rate label {{ margin-left:6px; white-space:nowrap }} .best {{ margin-top:10px }}
button {{ background:var(--accent); color:var(--bg); border:0; border-radius:8px; padding:10px 16px; font-size:1rem; cursor:pointer }}
@media (max-width:560px) {{ .clip {{ grid-template-columns:2rem 1fr }} .rate {{ grid-column:1 / -1 }} }}
</style></head><body><main>
<h1>Persian voice listening test</h1>
<p class="muted">For each sentence, listen to every clip, then rate how <em>natural</em> it sounds (1 = robotic, 5 = like a person) and pick the most natural one.
Use headphones. Clip letters are shuffled per sentence. Your answers stay in this browser until you download them.</p>
<div class="card"><label>Your name or initials <input id="who" autocomplete="off"></label>
<label style="margin-left:12px">Native Persian speaker? <select id="native"><option value="">–</option><option>yes</option><option>no</option></select></label></div>
<div id="items"></div>
<button id="dl">Download my results</button> <span id="status" class="muted"></span>
<script>
const ITEMS = {data};
const KEY = "persian-listening-v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ state = {{}}; }}
const save = () => {{ try {{ localStorage.setItem(KEY, JSON.stringify(state)); }} catch (e) {{}} }};
const root = document.getElementById("items");
for (const it of ITEMS) {{
  const card = document.createElement("div"); card.className = "card";
  card.innerHTML = `<div class="muted">${{it.register}} · ${{it.probe}}</div><div class="fa" lang="fa">${{it.text}}</div>`;
  for (const c of it.clips) {{
    const row = document.createElement("div"); row.className = "clip";
    const radios = [1,2,3,4,5].map(v => `<label><input type="radio" name="r-${{c.token}}" value="${{v}}" ${{state[c.token]==v?"checked":""}}> ${{v}}</label>`).join("");
    row.innerHTML = `<b>${{c.letter}}</b><audio controls preload="none" src="${{c.file}}"></audio><span class="rate">${{radios}}</span>`;
    row.querySelectorAll("input").forEach(i => i.addEventListener("change", () => {{ state[c.token] = Number(i.value); save(); }}));
    card.appendChild(row);
  }}
  const best = document.createElement("div"); best.className = "best";
  best.innerHTML = "Most natural: " + it.clips.map(c => `<label><input type="radio" name="best-${{it.id}}" value="${{c.token}}" ${{state["best-"+it.id]===c.token?"checked":""}}> ${{c.letter}}</label>`).join(" ");
  best.querySelectorAll("input").forEach(i => i.addEventListener("change", () => {{ state["best-"+it.id] = i.value; save(); }}));
  card.appendChild(best); root.appendChild(card);
}}
document.getElementById("dl").addEventListener("click", () => {{
  const ratings = {{}}, best = {{}};
  for (const [k, v] of Object.entries(state)) (k.startsWith("best-") ? best[k.slice(5)] = v : ratings[k] = v);
  const total = ITEMS.reduce((n, it) => n + it.clips.length, 0);
  const out = {{ who: document.getElementById("who").value, native: document.getElementById("native").value,
    ratings, best, rated: Object.keys(ratings).length, total, at: new Date().toISOString() }};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], {{type: "application/json"}}));
  a.download = `results-${{(out.who || "anon").replace(/[^a-z0-9]+/gi, "_")}}.json`; a.click();
  document.getElementById("status").textContent = `${{out.rated}} of ${{total}} clips rated`;
}});
</script></main></body></html>
"""


def score(result_files: list[str]) -> dict:
    key = json.loads((OUT / "key.json").read_text(encoding="utf-8"))
    per_voice: dict[str, list[int]] = {}
    wins: dict[str, int] = {}
    per_sentence: dict[str, dict[str, list[int]]] = {}
    listeners = []
    for f in result_files:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        listeners.append({"who": r.get("who"), "native": r.get("native"), "rated": r.get("rated")})
        for token, v in r["ratings"].items():
            if token not in key:
                continue
            voice, sid = key[token]["voice"], key[token]["sentence"]
            per_voice.setdefault(voice, []).append(int(v))
            per_sentence.setdefault(sid, {}).setdefault(voice, []).append(int(v))
        for token in r.get("best", {}).values():
            if token in key:
                wins[key[token]["voice"]] = wins.get(key[token]["voice"], 0) + 1

    def ci95(xs):
        if len(xs) < 2:
            return None
        return round(1.96 * float(np.std(xs, ddof=1)) / np.sqrt(len(xs)), 2)

    ranking = sorted(
        ({"voice": v, "mos": round(float(np.mean(xs)), 2), "ci95": ci95(xs), "n": len(xs), "best_picks": wins.get(v, 0)}
         for v, xs in per_voice.items()),
        key=lambda d: -d["mos"],
    )
    speed = json.loads((OUT / "speed.json").read_text(encoding="utf-8")) if (OUT / "speed.json").exists() else {}
    for row in ranking:
        s = speed.get(row["voice"], {})
        row["ttfa_ms"] = round(s.get("ttfa_p50_s", 0) * 1000) if s else None
        row["rtf"] = s.get("rtf_p50")
    report = {"listeners": listeners, "ranking": ranking,
              "per_sentence": {s: {v: round(float(np.mean(x)), 2) for v, x in d.items()} for s, d in per_sentence.items()}}
    (OUT / "scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(listeners)} listener(s)")
    print(f"{'voice':14s} {'MOS':>5s} {'±95%':>6s} {'n':>4s} {'best':>5s} {'TTFA ms':>8s} {'RTF':>6s}")
    for r in ranking:
        print(f"{r['voice']:14s} {r['mos']:5.2f} {str(r['ci95'] or '–'):>6s} {r['n']:4d} {r['best_picks']:5d} "
              f"{str(r['ttfa_ms']):>8s} {str(r['rtf']):>6s}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sc = sub.add_parser("score")
    sc.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build()
    else:
        score(a.files)


if __name__ == "__main__":
    sys.exit(main())
