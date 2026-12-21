"""
PaiGen AI Tool: Skill & Google APM Coach (`skill_coach.py`)
Tailored strictly to Arjun Singh's profile:
- RTU Semester 1 exams (Python, C, Calculus/Matrices, Physics)
- Python internals + DSA for a ₹40k-₹50k/month internship in 4-6 months
- Long-term Google APM / Product Manager readiness
"""

from __future__ import annotations

from datetime import date
from typing import Dict, List

_DSA_DRILLS: List[Dict[str, str]] = [
    {
        "topic": "Arrays & Sliding Window",
        "problem": "Longest Substring Without Repeating Characters (O(n) time, O(min(m,n)) space)",
        "python_focus": "Dict last-seen index map vs set shrinking window — explain cache locality & constant factors.",
        "exam_tie_in": "Strings & index invariants in C char arrays (null terminator handling).",
    },
    {
        "topic": "Hash Maps & Frequency Counting",
        "problem": "Top K Frequent Elements without sorting the full array (Bucket Sort or Min-Heap)",
        "python_focus": "CPython dict open addressing & load factor resizing (2/3 threshold) + `heapq` tuple ordering.",
        "exam_tie_in": "Space-time trade-off analysis for RTU programming viva.",
    },
    {
        "topic": "Binary Search on Answer",
        "problem": "Koko Eating Bananas / Minimum Rate to Complete Work in H Hours",
        "python_focus": "Strict monotonic predicate check + overflow-safe `lo + (hi - lo) // 2` habit for C/C++.",
        "exam_tie_in": "Discrete monotonicity & loop termination proofs.",
    },
    {
        "topic": "Two Pointers & Linked Lists",
        "problem": "Detect Cycle Start in Singly Linked List (Floyd's Tortoise & Hare)",
        "python_focus": "Pointer aliasing & reference counting vs cyclic GC in CPython.",
        "exam_tie_in": "Dynamic `struct Node*` memory management & dangling pointers in C.",
    },
    {
        "topic": "Stacks & Monotonic Stack",
        "problem": "Daily Temperatures / Next Greater Element in O(n) amortized time",
        "python_focus": "List amortized append/pop cost & why each index pushes/pops at most once.",
        "exam_tie_in": "Array-backed stack implementation in C with bounds checks.",
    },
]

_APM_CASES: List[Dict[str, str]] = [
    {
        "title": "Design a Local-First AI Study Companion for Tier-2 Indian Engineering Students",
        "prompt": "Define the core user segment, north-star metric, 3 MVP features that work on 8GB laptops, and one major risk + mitigation.",
        "lens": "Google Staff PM lens: quantify retention driver (exam-week daily active study loops), not vanity installs.",
    },
    {
        "title": "Improve Voice-to-Action Trust in Personal AI Agents",
        "prompt": "Users hesitate to let AI post on LinkedIn or send WhatsApp messages. Design the approval UX maximizing speed AND safety.",
        "lens": "Measure false-action rate (target 0%), approval latency, and draft edit ratio before auto-trust tiers.",
    },
    {
        "title": "Diagnose a 15% Drop in Mobile Companion DAU After an APK Update",
        "prompt": "Walk through a structured root-cause tree: segmentation (Android version/OEM like vivo/Xiaomi), latency, crash logs, OTA mismatch.",
        "lens": "Separate instrumentation bugs from real user churn before shipping a rollback.",
    },
    {
        "title": "Prioritize Roadmap: Hackathon-Ready Features vs Reliability Hardening",
        "prompt": "You have 1 week before a 40k/mo internship portfolio review. Rank: live demo polish, unit tests, architecture README, new feature.",
        "lens": "Apply RICE/impact-vs-effort with hiring-manager signal as your evaluation bar.",
    },
]


def get_daily_drill(day_index: int | None = None) -> Dict[str, str]:
    """Returns a deterministic daily DSA + Python internals + C/RTU exam drill."""
    idx = (day_index if day_index is not None else date.today().toordinal()) % len(_DSA_DRILLS)
    return dict(_DSA_DRILLS[idx])


def get_apm_case(day_index: int | None = None) -> Dict[str, str]:
    """Returns a deterministic Google APM-style product case study."""
    idx = (day_index if day_index is not None else date.today().toordinal()) % len(_APM_CASES)
    return dict(_APM_CASES[idx])


def format_daily_coaching_plan() -> str:
    """Produces a concise engineering + product coaching brief for Arjun."""
    dsa = get_daily_drill()
    apm = get_apm_case()
    return (
        "**Daily Engineering & Google APM Drill (Arjun Singh)**\n\n"
        f"**1. DSA & Python Internals ({dsa['topic']}):**\n"
        f"- Problem: {dsa['problem']}\n"
        f"- Python Internals: {dsa['python_focus']}\n"
        f"- RTU Sem 1 Tie-In: {dsa['exam_tie_in']}\n\n"
        f"**2. Google APM Product Case ({apm['title']}):**\n"
        f"- Prompt: {apm['prompt']}\n"
        f"- Staff PM Lens: {apm['lens']}\n\n"
        "**Strict Bar:** Solve the DSA problem dry-run first (time/space + 2 edge cases), then write a 4-bullet APM answer with one North-Star metric."
    )
