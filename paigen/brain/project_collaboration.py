"""
Local multi-agent project analysis runner.

Selected API agents receive only the user's project idea and non-sensitive
repository metadata. Repository contents are never uploaded, and this runner
does not modify files, run generated code, or apply model updates.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request
import webbrowser
from typing import Any, Callable, Dict, List, Optional

from paigen.brain.gemini_provider import generate_text


logger = logging.getLogger("PaiGen.Brain.ProjectCollaboration")
CheckpointCallback = Callable[[Dict[str, Any]], None]
AGENT_ROLES = {
    "ollama": "Local PaiGen implementation architect: propose a concrete, testable plan.",
    "gemini": "Research architect: identify requirements, dependencies, and a staged plan.",
    "openai": "Implementation planner: break the goal into small code changes and tests.",
    "anthropic": "Independent reviewer: identify edge cases, risks, and acceptance criteria.",
    "antigravity": "Local IDE lane: open the selected workspace for interactive human-guided work.",
}
EXTERNAL_AGENTS = {"gemini", "openai", "anthropic"}
AGENT_ALIASES = {"gpt": "openai", "chatgpt": "openai", "claude": "anthropic"}


def _normalize_agent(agent: Any) -> str:
    name = str(agent).strip().lower()
    return AGENT_ALIASES.get(name, name)


def _checkpoint(
    callback: CheckpointCallback,
    goal_id: int,
    phase: str,
    status: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    event = {
        "goal_id": goal_id,
        "phase": phase,
        "status": status,
        "message": message,
        "details": details or {},
        "timestamp": time.time(),
    }
    try:
        callback(event)
    except Exception:
        logger.exception("Could not publish project checkpoint")


def _repository_context(repo_path: str) -> Dict[str, Any]:
    path = Path(repo_path).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Project folder does not exist on the connected PC: {path}")

    def run_git(*args: str) -> str:
        result = subprocess.run(
            ["git", "--no-pager", *args],
            cwd=str(path),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode:
            return ""
        return result.stdout.strip()

    root = run_git("rev-parse", "--show-toplevel")
    if not root:
        raise ValueError("Selected project folder is not inside a Git repository.")

    repo_root = Path(root).resolve()
    branch = run_git("branch", "--show-current")
    status = run_git("status", "--short")
    return {
        "repo_root": str(repo_root),
        "repo_name": repo_root.name,
        "branch": branch,
        "working_tree_dirty": bool(status),
        "changed_file_count": len([line for line in status.splitlines() if line.strip()]),
    }


def _open_antigravity(repo_path: str) -> Dict[str, Any]:
    configured = os.getenv("PAIGEN_ANTIGRAVITY_EXECUTABLE", "").strip()
    executable = configured if configured and Path(configured).is_file() else shutil.which("antigravity")
    if not executable:
        return {
            "status": "unavailable",
            "message": "Antigravity CLI was not detected. Install/configure it to enable this lane.",
        }
    try:
        subprocess.Popen([executable, str(Path(repo_path).resolve())], close_fds=True)
        return {"status": "opened", "message": "Antigravity opened on the selected project workspace."}
    except OSError as exc:
        return {"status": "error", "message": str(exc)}


def _open_agent_portal(agent: str) -> bool:
    portals = {
        "gemini": "https://gemini.google.com/app",
        "openai": "https://chatgpt.com/",
        "anthropic": "https://claude.ai/new",
    }
    return webbrowser.open(portals[agent], new=2)


def _query_agent(agent: str, idea: str, context: Dict[str, Any]) -> str:
    role = AGENT_ROLES[agent]
    prompt = (
        f"Project idea from its owner:\n{idea}\n\n"
        f"Repository metadata (not source contents):\n{json.dumps(context, ensure_ascii=False)}\n\n"
        f"Your role: {role}\n"
        "Return a concise analysis with: understood goal, assumptions, milestones, "
        "files/modules likely involved if inferable, acceptance tests, risks, and next checkpoint. "
        "Do not claim to have edited files or run tests."
    )

    if agent == "ollama":
        url = os.getenv("PAIGEN_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        payload = {
            "model": os.getenv("PAIGEN_CHAT_MODEL", "paigen-ai"),
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0.25, "num_predict": 650},
        }
        request = urllib.request.Request(
            f"{url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
        message = result.get("message", {})
        return str(message.get("content") or "").strip()

    if agent == "gemini":
        answer = generate_text(
            prompt,
            system_instruction="You are an independent project-analysis agent. Do not execute code.",
            temperature=0.25,
            max_output_tokens=900,
            timeout=45,
        )
        if not answer:
            raise RuntimeError("Gemini is not configured or returned no analysis.")
        return answer

    if agent == "openai":
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not configured on the connected PC.")
        payload = {
            "model": os.getenv("PAIGEN_OPENAI_MODEL", "gpt-4o-mini"),
            "messages": [
                {"role": "system", "content": "You are an independent project-analysis agent. Do not execute code."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.25,
        }
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=45) as response:
            result = json.loads(response.read().decode("utf-8"))
        return str(result["choices"][0]["message"]["content"]).strip()

    if agent == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured on the connected PC.")
        payload = {
            "model": os.getenv("PAIGEN_ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
            "max_tokens": 900,
            "messages": [{"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=45) as response:
            result = json.loads(response.read().decode("utf-8"))
        return "\n".join(
            str(part.get("text", "")) for part in result.get("content", [])
            if part.get("type") == "text"
        ).strip()

    raise ValueError(f"Unsupported agent: {agent}")


def run_project_collaboration(
    payload: Dict[str, Any],
    checkpoint: CheckpointCallback,
) -> None:
    """Runs selected project analysis lanes concurrently and reports each checkpoint."""
    goal_id = int(payload["goal_id"])
    idea = str(payload.get("description") or payload.get("title") or "").strip()
    repo_path = str(payload.get("repo_path") or "").strip()
    requested = payload.get("agents") or ["ollama"]
    agents = list(dict.fromkeys(_normalize_agent(name) for name in requested))
    invalid = [name for name in agents if name not in AGENT_ROLES]

    if not idea:
        _checkpoint(checkpoint, goal_id, "intake", "failed", "Project idea is empty.")
        return
    if invalid:
        _checkpoint(checkpoint, goal_id, "intake", "failed", "Unsupported agent selection.", {"agents": invalid})
        return
    if any(agent in EXTERNAL_AGENTS for agent in agents) and not bool(payload.get("allow_external", False)):
        _checkpoint(
            checkpoint, goal_id, "consent", "blocked",
            "External AI providers were selected without external-processing consent.",
        )
        return

    _checkpoint(checkpoint, goal_id, "intake", "running", "Understanding the requested project.")
    try:
        context = _repository_context(repo_path)
    except Exception as exc:
        _checkpoint(checkpoint, goal_id, "repository", "failed", str(exc))
        return
    provider_context = {key: value for key, value in context.items() if key != "repo_root"}
    _checkpoint(
        checkpoint,
        goal_id,
        "repository",
        "complete",
        "Read repository metadata without uploading source files.",
        provider_context,
    )

    for agent in agents:
        if agent in EXTERNAL_AGENTS:
            try:
                opened = _open_agent_portal(agent)
                portal_status = "opened" if opened else "unavailable"
                portal_message = f"{agent.title()} browser workspace {'opened' if opened else 'could not be opened'}."
            except Exception as exc:
                portal_status = "error"
                portal_message = f"Could not open {agent.title()} browser workspace: {exc}"
            _checkpoint(checkpoint, goal_id, f"{agent}_portal", portal_status, portal_message)

    if "antigravity" in agents:
        opened = _open_antigravity(context["repo_root"])
        _checkpoint(checkpoint, goal_id, "antigravity", opened["status"], opened["message"])

    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(agents))), thread_name_prefix="paigen-agent") as pool:
        futures = {}
        for agent in agents:
            if agent == "antigravity":
                continue
            _checkpoint(checkpoint, goal_id, agent, "running", f"{agent.title()} analysis started.")
            futures[pool.submit(_query_agent, agent, idea, provider_context)] = agent

        for future in as_completed(futures):
            agent = futures[future]
            try:
                answer = future.result()
                results[agent] = {"status": "complete", "analysis": answer[:12000]}
                _checkpoint(
                    checkpoint,
                    goal_id,
                    agent,
                    "complete",
                    f"{agent.title()} analysis complete.",
                    {"analysis": answer[:12000]},
                )
            except Exception as exc:
                results[agent] = {"status": "unavailable", "message": str(exc)}
                _checkpoint(checkpoint, goal_id, agent, "unavailable", str(exc))

    successful = [name for name, result in results.items() if result["status"] == "complete"]
    if not successful:
        _checkpoint(
            checkpoint, goal_id, "synthesis", "failed",
            "No analysis agents returned results. Configure a selected provider and retry.",
            {"agents": results},
        )
        return

    synthesis = {
        "understood_goal": idea,
        "repository": provider_context,
        "agent_results": results,
        "next_step": "Review the independent analyses, then approve a scoped implementation task.",
        "execution_note": "No files were changed and no generated code was executed.",
    }
    _checkpoint(
        checkpoint,
        goal_id,
        "synthesis",
        "complete",
        f"Collaboration complete. {len(successful)} agent(s) returned results.",
        synthesis,
    )
