"""Showing what Kiwibro made: workspace files served to sandboxed previews, and the folder badge.

Every file goes through Workspace.resolve (nothing outside the chat's folder, no symlink out of
it), a type allow-list and a size cap. An HTML page is served with a Content-Security-Policy that
sandboxes it (scripts only, an opaque origin, so it cannot reach this app's cookies or API) and
lets it load files from its own folder tree, plus scripts and styles from four public libraries
(SCRIPT_HOSTS: a three.js page names one in a script tag). Nothing else reaches the network.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config, safety
from .sandbox import SandboxError, Workspace

# suffix -> (content type, kind). Kinds shown in a chat: html, svg, image, video, audio.
# "asset" files (styles, scripts, data, fonts, models) are only served to a page that loads them.
TYPES: dict[str, tuple[str, str]] = {
    ".html": ("text/html; charset=utf-8", "html"),
    ".htm": ("text/html; charset=utf-8", "html"),
    ".svg": ("image/svg+xml", "svg"),
    ".png": ("image/png", "image"),
    ".jpg": ("image/jpeg", "image"),
    ".jpeg": ("image/jpeg", "image"),
    ".gif": ("image/gif", "image"),
    ".webp": ("image/webp", "image"),
    ".mp4": ("video/mp4", "video"),
    ".webm": ("video/webm", "video"),
    ".mp3": ("audio/mpeg", "audio"),
    ".wav": ("audio/wav", "audio"),
    ".ogg": ("audio/ogg", "audio"),
    ".css": ("text/css; charset=utf-8", "asset"),
    ".js": ("text/javascript; charset=utf-8", "asset"),
    ".mjs": ("text/javascript; charset=utf-8", "asset"),
    ".json": ("application/json", "asset"),
    ".woff2": ("font/woff2", "asset"),
    ".woff": ("font/woff", "asset"),
    ".ttf": ("font/ttf", "asset"),
    ".glb": ("model/gltf-binary", "asset"),
    ".ico": ("image/x-icon", "asset"),
}
SERVE_MAX_BYTES = 64 * 1024 * 1024
INLINE_MAX_BYTES = 5 * 1024 * 1024  # larger files are listed, not shown in the chat
PAGE_MAX_BYTES = 2 * 1024 * 1024  # a page is read to add the load monitor
MAX_FILES = 40
CHAT_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_REFRESH = re.compile(r"<meta\b[^>]*http-equiv\s*=\s*[\"']?refresh[^>]*>", re.IGNORECASE)
_HEAD = re.compile(r"<head(?:\s[^>]*)?>", re.IGNORECASE)
_PREVIEW_KINDS = ("html", "svg", "image", "video", "audio")
_SHOW = re.compile(r"(?:(?:can|could|would) you )?(?:please )?sh+ow (?:me )?(.+)", re.I)
_SHOW_TRAIL = re.compile(r"(?:,? (?:to me|again|please|in (?:the|this) chat))+$", re.I)
_SHOW_PRIOR = frozenset((
    "it", "that", "this", "the preview", "the page", "the html", "the file",
    "the animation", "the image", "the picture", "the video", "the result",
))
_GENERIC_REFERENCE = frozenset(("it", "that", "this", "the result"))
_ARTIFACT_WRITERS = frozenset(("write_file", "replace_in_file", "apply_patch"))
_KIT_OUTPUT = re.compile(r"^(.+) \(\d+ lines?\)$")
_LEGACY_WRITE = re.compile(r"^Wrote \d+ bytes to (.+)\.$")
_REQUEST_PATH_LIMIT = 500  # /api/workspace/files accepts only short paths

# Runs first in a page: tells the chat when a script or file was blocked or the page failed,
# so the preview can say so instead of staying blank.
MONITOR = (
    "<script>(function(){var p=function(k,d){try{parent.postMessage({kiwibroPreview:k,detail:String(d||'')},'*')}catch(e){}};"
    "addEventListener('securitypolicyviolation',function(e){p('blocked',(e.blockedURI||'inline')+' '+e.effectiveDirective)});"
    "addEventListener('error',function(e){var t=e.target;"
    "if(t&&t!==window&&(t.src||t.href)){p('failed',t.src||t.href)}else{p('error',e.message)}},true);"
    "addEventListener('unhandledrejection',function(e){p('error',e.reason&&e.reason.message||e.reason)})})();</script>"
)


def entry(workspace: Workspace, raw: str, *, kinds: tuple[str, ...] | None = None) -> dict[str, Any] | None:
    """What a workspace file is, or None when it may not be shown (outside, missing, wrong type)."""
    try:
        resolved = workspace.resolve(raw, must_exist=True)
    except SandboxError:
        return None
    if not resolved.is_file():
        return None
    rel = workspace.public(resolved)
    kind = TYPES.get(resolved.suffix.lower(), ("", ""))[1]
    hidden = any(part.startswith(".") for part in Path(rel).parts)
    if not kind or hidden or safety._SECRET_NAME.match(resolved.name) or (kinds and kind not in kinds):
        return None
    size = resolved.stat().st_size
    if size > SERVE_MAX_BYTES:
        return None
    return {
        "path": rel,
        "abs": str(resolved),
        "name": resolved.name,
        "kind": kind,
        "size": size,
        "inline": size <= INLINE_MAX_BYTES,
        "mtime": resolved.stat().st_mtime,
    }


def present(workspace: Workspace, raw: str) -> str | None:
    """The workspace path of an existing ordinary file of any type, or None (outside, missing, hidden, secret)."""
    try:
        resolved = workspace.resolve(raw, must_exist=True)
    except SandboxError:
        return None
    rel = workspace.public(resolved)
    hidden = any(part.startswith(".") for part in Path(rel).parts)
    if not resolved.is_file() or hidden or safety._SECRET_NAME.match(resolved.name):
        return None
    return rel


def shown_files(workspace: Workspace, written: list[str], named: list[str], since: float) -> list[dict[str, Any]]:
    """The visual files of a turn. `written` come from file tools; `named` appear in command
    output and count only when changed since the turn began."""
    found: dict[str, dict[str, Any]] = {}
    for raw, needs_new in [(item, False) for item in written] + [(item, True) for item in named]:
        info = entry(workspace, raw, kinds=_PREVIEW_KINDS)
        if info is None or info["path"] in found or (needs_new and info["mtime"] < since - 2):
            continue
        found[info["path"]] = info
        if len(found) >= MAX_FILES:
            break
    return list(found.values())


@dataclass(frozen=True)
class ArtifactReply:
    text: str
    files: list[str]


def _show_subject(message: str) -> str:
    text = message.strip().rstrip(" .!?")
    if len(text) > _REQUEST_PATH_LIMIT or "\n" in text:
        return ""
    match = _SHOW.fullmatch(text)
    return _SHOW_TRAIL.sub("", match[1]).strip() if match else ""


def show_request(message: str) -> str | None:
    """An explicit request to display a file. An empty path refers to the preceding artifact."""
    subject = _show_subject(message)
    if not subject:
        return None
    if subject.lower() in _SHOW_PRIOR:
        return ""
    if len(subject) >= 2 and subject[0] in "`'\"" and subject[0] == subject[-1]:
        subject = subject[1:-1]
    elif any(char.isspace() for char in subject):
        return None
    return subject if TYPES.get(Path(subject).suffix.lower(), ("", ""))[1] in _PREVIEW_KINDS else None


def _artifact(workspace: Workspace, path: Any) -> dict[str, Any] | None:
    if not isinstance(path, str) or not path or len(path) > _REQUEST_PATH_LIMIT or "\0" in path:
        return None
    try:
        found = entry(workspace, path, kinds=_PREVIEW_KINDS)
    except OSError:  # the file may have been removed while checking it
        return None
    return found if found and len(found["abs"]) <= _REQUEST_PATH_LIMIT else None


def _output_paths(name: str, args: dict[str, Any], content: str) -> list[str]:
    if name in _ARTIFACT_WRITERS:
        path = args.get("path")
        return [path] if isinstance(path, str) else []
    if name == "component" and args.get("action") == "use" and content.startswith("Used "):
        return [match[1] for line in content.splitlines() if (match := _KIT_OUTPUT.fullmatch(line))][:MAX_FILES]
    return []


def written_artifacts(workspace: Workspace, name: str, args: dict[str, Any], content: str) -> dict[str, Any]:
    """Save successful writes with their resolved filenames so later previews keep their provenance."""
    paths = [info["abs"] for path in _output_paths(name, args, content) if (info := _artifact(workspace, path))]
    return {"artifacts": paths} if paths else {}


def _tool_arguments(message: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_id = {}
    for call in message.get("tool_calls") or []:
        try:
            args = call["function"]["arguments"]
            args = json.loads(args) if isinstance(args, str) else args
            if isinstance(args, dict):
                by_id[call["id"]] = args
        except (KeyError, TypeError, ValueError):
            continue
    return by_id


def _legacy_matches(workspace: Workspace, name: str, args: dict[str, Any], content: str) -> list[str]:
    """Older chats lack absolute receipts. Trust matching write bytes or existing plan receipts."""
    paths = _output_paths(name, args, content)
    if not paths and name == "write_file" and (match := _LEGACY_WRITE.fullmatch(content.split("\n", 1)[0])):
        paths = [match[1]]
    matched = []
    for path in paths:
        file = _artifact(workspace, path)
        if file is None:
            continue
        location = file["abs"]
        checked = any(
            line.startswith("[Kiwibro plan:") and f"{config.display_path(location)} exists (" in line
            for line in content.splitlines()
        )
        if checked or (Path(path).is_absolute() and path == location):
            matched.append(location)
            continue
        body = args.get("content")
        if name == "write_file" and isinstance(body, str) and file["size"] <= PAGE_MAX_BYTES:
            try:
                if Path(location).read_bytes() == body.encode("utf-8"):
                    matched.append(location)
            except (OSError, UnicodeError):
                pass
    return matched


def previous_artifact(
    workspace: Workspace, previous_messages: list[dict[str, Any]], *, suffixes: tuple[str, ...] = ()
) -> str | None:
    """Find a previewable deliverable from the last turn in this chat's current workspace."""
    start = max((index for index, message in enumerate(previous_messages) if message.get("role") == "user"), default=-1)
    arguments: dict[str, dict[str, Any]] = {}
    candidates: dict[str, str] = {}
    for message in previous_messages[start + 1:]:
        role, meta = message.get("role"), message.get("meta") or {}
        if role == "assistant":
            arguments.update(_tool_arguments(message))
            paths = meta.get("shown_files") or []
        elif role == "tool" and meta.get("ok") is True:
            paths = meta.get("artifacts")
            if paths is None:
                paths = _legacy_matches(workspace, message.get("tool_name") or "",
                                        arguments.get(message.get("tool_call_id"), {}), message.get("content") or "")
        else:
            continue
        if not isinstance(paths, list):
            continue
        for path in paths[:MAX_FILES]:
            found = _artifact(workspace, path)
            if found is None or path != found["abs"]:
                continue
            relative = found["path"]
            if Path(relative).parts[0] == "screenshots" or (suffixes and Path(relative).suffix.lower() not in suffixes):
                continue
            candidates[relative] = found["kind"]
    if len(candidates) == 1:
        return next(iter(candidates))
    pages = [path for path, kind in candidates.items() if kind == "html"]
    if len(pages) == 1:
        return pages[0]
    indexes = [path for path in pages if Path(path).name.lower() in ("index.html", "index.htm")]
    return indexes[0] if len(indexes) == 1 else None


def requested_reply(
    message: str, workspace: Workspace, previous_messages: list[dict[str, Any]]
) -> ArtifactReply | None:
    """Answer a request to show a workspace artifact using the chat's existing preview."""
    reference = show_request(message)
    if reference is None:
        return None
    path = reference or previous_artifact(workspace, previous_messages)
    file = _artifact(workspace, path)
    if file is None:
        if reference:
            return ArtifactReply("I couldn't find that file in this chat's folder.", [])
        # A generic follow-up can refer to an explanation, calculation, or note.
        if _show_subject(message).lower() in _GENERIC_REFERENCE:
            return None
        return ArtifactReply("Tell me which file to show.", [])
    text = "Here’s the preview." if file["inline"] else "Here’s the file. Use Open in new tab to view it."
    return ArtifactReply(text, [file["abs"]])


def page_bytes(path: Path) -> bytes:
    """An HTML page with the load monitor first in <head> and meta refresh removed."""
    text = _REFRESH.sub("", path.read_text(encoding="utf-8", errors="replace"))
    head = _HEAD.search(text)
    if head:
        text = text[: head.end()] + MONITOR + text[head.end():]
    else:
        text = f"<head>{MONITOR}</head>" + text
    return text.encode("utf-8")


# Public libraries a page may load scripts and styles from. Nothing else (requests, images, media,
# fonts, forms) goes to these or to any other host.
SCRIPT_HOSTS = ("https://cdn.jsdelivr.net", "https://unpkg.com", "https://cdnjs.cloudflare.com", "https://esm.sh")


def policy(base_url: str, kind: str) -> str:
    """The Content-Security-Policy of one served file. `base_url` is the folder tree of the chat:
    a page may load files from there, and scripts and styles from SCRIPT_HOSTS."""
    parts = ["sandbox allow-scripts", "default-src 'none'", "style-src 'unsafe-inline'"]
    if kind == "html":
        parts = [
            "sandbox allow-scripts",
            "default-src 'none'",
            f"script-src 'unsafe-inline' {base_url} {' '.join(SCRIPT_HOSTS)}",
            f"style-src 'unsafe-inline' {base_url} {' '.join(SCRIPT_HOSTS)}",
            f"img-src data: blob: {base_url}",
            f"media-src data: blob: {base_url}",
            f"font-src data: {base_url}",
            f"connect-src {base_url}",
            "form-action 'none'",
            "base-uri 'none'",
        ]
    return "; ".join(parts)


def _git(root: Path, *argv: str) -> str:
    try:
        done = subprocess.run(
            ["git", *argv], cwd=str(root), capture_output=True, text=True, timeout=2, stdin=subprocess.DEVNULL,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def folder_badge(root: Path) -> dict[str, Any]:
    """The folder a chat works in, the way people read it (`~/Desktop/app`), and its git branch."""
    branch = _git(root, "symbolic-ref", "--short", "-q", "HEAD")
    if not branch:  # detached HEAD names a commit; a plain folder has no branch at all
        commit = _git(root, "rev-parse", "--short", "HEAD")
        branch = f"detached at {commit}" if commit else ""
    return {"path": config.display_path(str(root)), "abs": str(root), "name": root.name, "branch": branch}


__all__ = ["TYPES", "entry", "present", "shown_files", "page_bytes", "policy", "folder_badge", "CHAT_ID"]
