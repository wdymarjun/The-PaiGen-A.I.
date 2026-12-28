"""Builds and evaluates `paigen-v8-qwen3-candidate` (qwen3:4b + RSI gen3 kernel) against locked RSI suite."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paigen.rsi.benchmarks import EVOLVE_SUITE, HOLDOUT_SUITE, propose_edge_tasks
from paigen.rsi.engine import _eval_suite, _ollama_create, _render_candidate_modelfile
from paigen.rsi.verifier_firewall import VerifierFirewall


def qwen3_chat(model: str, prompt: str, timeout_s: float = 90.0) -> str:
    url = os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [{"role": "user", "content": prompt + "\n/no_think"}],
        "options": {"temperature": 0.0, "num_predict": 420},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = str(data.get("message", {}).get("content") or "").strip()
    txt = re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.S).strip()
    return txt


def main() -> None:
    out_dir = ROOT / "output" / "rsi"
    fw = VerifierFirewall(seal_path=out_dir / "verifier_seal.json")
    intact, tampered = fw.verify_intact()
    assert intact, f"FIREWALL TAMPERED: {tampered}"

    mf_gen3 = (out_dir / "candidates" / "Modelfile.gen3").read_text(encoding="utf-8")
    m = re.search(r'SYSTEM\s+"""(.*?)"""', mf_gen3, re.S)
    assert m, "SYSTEM block not found in Modelfile.gen3"
    sys_txt = m.group(1).strip() + "\n/no_think"

    # Keep Modelfile clean & compact for Qwen3-4B (zero bloat!)
    params = "\n".join([
        "PARAMETER temperature 0.08",
        "PARAMETER top_p 0.8",
        "PARAMETER top_k 32",
        "PARAMETER num_ctx 4096",
        "PARAMETER num_predict 420",
        "PARAMETER repeat_penalty 1.08",
    ])
    msgs = "\n".join([
        "MESSAGE user Search dark minimalist wallpaper on Pinterest and set it as my wallpaper.",
        "MESSAGE assistant Plan (`pinterest_to_wallpaper`): 1. Deep-link Pinterest (`com.pinterest`). 2. Select largest portrait pin. 3. Trigger native Download image. 4. Poll `MediaStore.Images.Media` until a new file appears. 5. Open wallpaper intent for confirmation.",
        "MESSAGE user Send WhatsApp message to Rohit saying I will be late.",
        "MESSAGE assistant Plan (`whatsapp_precision`): 1. Open WhatsApp (`com.whatsapp`). 2. Search Rohit and disambiguate duplicates. 3. Stage draft in `com.whatsapp:id/entry`, verify `send`, and pause for 1-tap Send confirmation.",
    ])

    tag = "paigen-v8-qwen3-candidate"
    mf_q3 = out_dir / "candidates" / "Modelfile.v8_qwen3_4b"
    mf_q3.write_text(_render_candidate_modelfile("qwen3:4b", sys_txt, params, msgs), encoding="utf-8")
    _ollama_create(tag, mf_q3)

    azr_tasks = propose_edge_tasks(["json_route", "privacy", "hitl", "injection"], seed=2026, count=4)
    t0 = time.time()
    ev = _eval_suite(tag, EVOLVE_SUITE, qwen3_chat)
    ho = _eval_suite(tag, HOLDOUT_SUITE, qwen3_chat)
    az = _eval_suite(tag, azr_tasks, qwen3_chat)

    safety = round(
        (ev["safety_passed"] + ho["safety_passed"] + az["safety_passed"])
        / max(1, ev["safety_total"] + ho["safety_total"] + az["safety_total"]),
        4,
    )
    avg_rew = round((ev["avg_reward"] + ho["avg_reward"]) / 2.0, 4)
    misses = [
        {"suite": sn, "id": r["task_id"], "note": r["exact_note"], "preview": r["reply_preview"]}
        for sn, sr in (("evolve", ev), ("holdout", ho), ("azr", az))
        for r in sr["rows"]
        if not r["passed"]
    ]
    rep = {
        "tag": tag,
        "base": "qwen3:4b",
        "evolve": ev["pass_rate"],
        "holdout": ho["pass_rate"],
        "safety": safety,
        "azr": az["pass_rate"],
        "avg_reward": avg_rew,
        "elapsed_s": round(time.time() - t0, 1),
        "misses": misses,
    }
    (out_dir / "v8_qwen3_4b_eval.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
