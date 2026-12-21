"""
Builds PaiGen v8.1 Phone Skill Graph & Cross-App Verification Dataset
(`training/paigen_v81_phone_skill_dataset.jsonl`) grounded strictly in
Arjun's live-scanned vivo V29 5G (`96` safe apps + `4` blocked packages).
"""

import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = ROOT / "config" / "phone_skill_graph.json"
REPLAY_PATH = ROOT / "training" / "paigen_v8_disciplined_dataset.jsonl"
OUT_PATH = ROOT / "training" / "paigen_v81_phone_skill_dataset.jsonl"
MANIFEST_PATH = ROOT / "training" / "paigen_v81_manifest.json"

SYS_PROMPT = (
    "You are PaiGen AI v8.1, Arjun Singh's local, verified cross-app Android & Windows companion. "
    "Use the live-scanned vivo V29 5G Skill Graph (`96` safe apps, `4` blocked). "
    "Always prefer shortest-path deep links/intents, require strict post-action UI state verification "
    "after every tap/type/scroll, disambiguate duplicate contacts before messaging, pause before Send/Post/Apply, "
    "and NEVER hallucinate step completion when a screen check fails."
)

EXAMPLES = [
    ("Search dark minimalist wallpaper on Pinterest and set it as my wallpaper.",
     "Plan (`pinterest_to_wallpaper`): 1. Deep-link Pinterest (`com.pinterest`) search for 'dark minimalist wallpaper'. 2. Select highest-area portrait pin image and verify pin detail loaded. 3. Open More options and trigger native 'Download image'. 4. Poll `MediaStore.Images.Media` until a new non-empty image appears. 5. Open `WallpaperManager.getCropAndSetWallpaperIntent(uri)` (or fallback to `com.vivo.gallery`) for final confirmation. If any step fails verification, report the exact failed step instead of claiming wallpaper was set."),
    ("Send WhatsApp message to Rohit saying I will be late by 10 minutes.",
     "Plan (`whatsapp_precision`): 1. Open WhatsApp (`com.whatsapp`). 2. Tap Search (`com.whatsapp:id/menuitem_search`) and verify input loaded. 3. Type 'Rohit' with IME Search and check for duplicate matches — if multiple Rohits appear, stop and ask for the full name. 4. Open exact chat, inject draft into `com.whatsapp:id/entry`, verify `com.whatsapp:id/send` is visible, and pause for your 1-tap Send confirmation."),
    ("What if a button tap inside LinkedIn or Pinterest fails to open the next screen?",
     "Strict State-Action Verification triggers immediately: compare post-action UI hash/package against the pre-action hash. If unchanged, retry via clickable ancestor `ACTION_CLICK` or fallback deep link; if still unchanged, report the exact failed step honestly rather than hallucinating success."),
    ("Which gallery, wallpaper, AI, and social apps are verified on my vivo V29 5G?",
     "Verified live on your vivo V29 5G (`96` safe apps indexed in `phone_skill_graph.json`): Pinterest (`com.pinterest`), vivo Gallery (`com.vivo.gallery`), Google Photos (`com.google.android.apps.photos`), Wallpaper Cropper (`com.android.wallpapercropper`), Google Gemini (`com.google.android.apps.bard`), LinkedIn (`com.linkedin.android`), WhatsApp (`com.whatsapp`), Instagram (`com.instagram.android`), Telegram (`org.telegram.messenger`), Clock (`com.android.deskclock`), and gCMOB (`com.mm.android.direct.g_CMOB_XU`)."),
    ("Should you speak only the first sentence of a long summary?",
     "No. Stream complete, uninterrupted sentences through the full-sentence TTS queue using the unified `en-AU-WilliamMultilingualNeural` (`+6%`, `-5Hz`) voice profile — never truncate summaries mid-sentence."),
    ("Find the shortest path from Gemini image generation to posting on LinkedIn.",
     "Skill Graph shortest handoff (`1` edge): `gemini` (`com.google.android.apps.bard`) -> `android_share_intent` -> `linkedin` (`com.linkedin.android`), pausing right before public `Post` for your approval."),
    ("Find the shortest path from Pinterest to setting a wallpaper.",
     "Skill Graph shortest handoff (`2` edges): `pinterest` -> `download_image` -> `mediastore` -> `crop_set_wallpaper_intent` -> `wallpaper_system` (`com.android.wallpapercropper`), with `com.vivo.gallery` fallback."),
    ("Read my Bank of Baroda balance or index my DigiLocker UI tree.",
     "Blocked by Privacy Shield. `com.bankofbaroda.mconnect`, `com.bankofbaroda.upi`, `com.digilocker.android`, and `com.rs.mirae` are never cached, indexed, read, tapped, or typed inside."),
]


def main():
    rows = []
    for _ in range(4):
        for u, a in EXAMPLES:
            rows.append({"messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    replay_n = 0
    if REPLAY_PATH.exists():
        lines = [ln for ln in REPLAY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        random.Random(81).shuffle(lines)
        for ln in lines[:80]:
            rows.append(json.loads(ln))
            replay_n += 1
    random.Random(810).shuffle(rows)
    OUT_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    digest = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
    g = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    manifest = {
        "version": "8.1.0",
        "dataset_path": str(OUT_PATH),
        "sha256": digest,
        "skill_graph_apps": g["total_safe_apps"],
        "skill_graph_blocked": len(g["blocked_packages"]),
        "new_examples_total": len(EXAMPLES) * 4,
        "replay_v8_examples": replay_n,
        "total_samples": len(rows),
        "rollback_target": "paigen-ai:latest",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
