"""Store scheduled prompts and run one due prompt at a time."""

from __future__ import annotations

import json
import logging
import math
import re
import secrets
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from .extensions import ExtensionTool, data_dir_for, schema, tool_result

log = logging.getLogger(__name__)
MAX_ENTRIES = 50
MAX_PROMPT = 2000
CHECK_EVERY_S = 30
MISSED_S = 24 * 60 * 60
WHEN_HELP = (
    "Use 'in N minutes|hours' (in 20 minutes), 'at HH:MM' (at 09:00), "
    "'YYYY-MM-DD HH:MM' (2027-01-15 09:00), 'every N minutes|hours' (every 2 hours; at least 5 minutes), "
    "'every day at HH:MM' (every day at 09:00), 'daily at HH:MM' (daily at 09:00), "
    "or 'every WEEKDAY at HH:MM' (every Monday at 09:00)."
)
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_HHMM = r"[0-9]{2}:[0-9]{2}"
_LOCK = threading.Lock()


class ScheduleStorageError(RuntimeError):
    """Schedules could not be read or written."""


def local_now() -> datetime:
    # Keep native local-time rules (including future DST), not today's fixed UTC offset.
    return datetime.now().astimezone().replace(tzinfo=None)


def _at_time(now: datetime, clock: str) -> datetime:
    hour, minute = map(int, clock.split(":"))
    return now.replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0)


def next_after(spec: dict[str, Any], now: datetime) -> float | None:
    """Return the next future epoch time; naive datetimes use system local rules."""
    kind = spec["kind"]
    stamp = now.timestamp()
    if kind == "once":
        at = datetime.fromisoformat(spec["run_at"]).timestamp()
        return at if at > stamp else None
    if kind == "interval":
        return stamp + spec["every_minutes"] * 60
    if kind not in ("daily", "weekly"):
        raise ValueError("Unknown schedule kind.")
    days = (spec["weekday"] - now.weekday()) % 7 if kind == "weekly" else 0
    candidate = _at_time(now, spec["time"]) + timedelta(days=days)
    if candidate.timestamp() <= stamp:
        candidate += timedelta(days=7 if kind == "weekly" else 1)
    return candidate.timestamp()


def parse_when(text: str, now: datetime) -> dict[str, Any]:
    """Parse the supported schedule expressions relative to the supplied local clock."""
    if not isinstance(text, str):
        raise ValueError(WHEN_HELP)
    text = " ".join(text.lower().split())
    try:
        if match := re.fullmatch(r"(in|every) ([0-9]+) (minutes|hours)", text):
            mode, count, unit = match.groups()
            minutes = int(count) * (60 if unit == "hours" else 1)
            if minutes < (5 if mode == "every" else 1):
                raise ValueError
            # Verify that the next occurrence can be represented as a local datetime.
            at = datetime.fromtimestamp(now.timestamp() + minutes * 60, now.tzinfo)
            if mode == "every":
                return {"kind": "interval", "every_minutes": minutes}
        elif match := re.fullmatch(rf"at ({_HHMM})", text):
            at = _at_time(now, match[1])
            if at.timestamp() <= now.timestamp():
                at += timedelta(days=1)
        elif re.fullmatch(rf"[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}} {_HHMM}", text):
            at = datetime.fromisoformat(text).replace(tzinfo=now.tzinfo)
            if at.timestamp() <= now.timestamp():
                raise ValueError
        else:
            match = re.fullmatch(rf"(?:daily|every day|every ({'|'.join(_WEEKDAYS)})) at ({_HHMM})", text)
            if not match:
                raise ValueError
            weekday, clock = match.groups()
            _at_time(now, clock)  # validate the clock even if its day is not today
            if weekday:
                return {"kind": "weekly", "weekday": _WEEKDAYS.index(weekday), "time": clock}
            return {"kind": "daily", "time": clock}
        # Freeze the resolved instant, including its offset during the repeated DST hour.
        at = datetime.fromtimestamp(at.timestamp(), now.tzinfo)
        return {"kind": "once", "run_at": (at if at.tzinfo else at.astimezone()).isoformat()}
    except (ValueError, OverflowError, OSError):
        raise ValueError(WHEN_HELP) from None


def _prompt(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_PROMPT:
        raise ValueError(f"prompt must contain 1 to {MAX_PROMPT:,} characters.")
    return value.strip()


def _timestamp(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _valid_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    _prompt(entry["prompt"])
    if not (re.fullmatch(r"[0-9a-f]{8}", entry["id"]) and type(entry["enabled"]) is bool
            and _timestamp(entry["created_at"]) and (entry["last_run"] is None or _timestamp(entry["last_run"]))
            and (entry["last_status"] is None or entry["last_status"] == "ok"
                 or entry["last_status"].startswith(("failed: " , "skipped: ")))
            and (entry["conversation_id"] is None or isinstance(entry["conversation_id"], str))
            and type(entry.get("private", False)) is bool
            and (_timestamp(entry["next_run"]) or (entry["next_run"] is None and not entry["enabled"]))):
        return False
    kind = entry["kind"]
    if kind == "once":
        datetime.fromisoformat(entry["run_at"]).timestamp()
        return True
    if kind == "interval":
        return type(entry["every_minutes"]) is int and entry["every_minutes"] >= 5
    return (kind in ("daily", "weekly") and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", entry["time"])
            and (kind != "weekly" or type(entry["weekday"]) is int and 0 <= entry["weekday"] <= 6))


class ScheduleStore:
    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / "schedules.json"

    def _load(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, list) or len(raw) > MAX_ENTRIES or not all(map(_valid_entry, raw)):
                raise ValueError
            if len({entry["id"] for entry in raw}) != len(raw):
                raise ValueError
            return raw
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise ScheduleStorageError("Could not read schedules.json.") from exc
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ScheduleStorageError("schedules.json is corrupt. Repair it before changing schedules.") from exc

    def _save(self, entries: list[dict[str, Any]]) -> None:
        temp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as out:
                temp = Path(out.name)
                json.dump(entries, out, indent=2, ensure_ascii=False)
            temp.replace(self.path)
        except (OSError, UnicodeError) as exc:
            raise ScheduleStorageError("Could not write schedules.json.") from exc
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def list(self) -> list[dict[str, Any]]:
        with _LOCK:
            return self._load()

    def add(self, prompt: str, when: str, now: datetime, *, conversation_id: str | None = None,
            private: bool = False) -> dict[str, Any]:
        """Keep a prompt for the chat it was asked in; ``private`` is that chat's, for a chat that replaces it."""
        prompt = _prompt(prompt)
        spec = parse_when(when, now)
        next_run = next_after(spec, now)
        with _LOCK:
            entries = self._load()
            if len(entries) >= MAX_ENTRIES:
                raise ValueError(f"There can be at most {MAX_ENTRIES} scheduled prompts. Remove one first.")
            ids = {entry["id"] for entry in entries}
            schedule_id = secrets.token_hex(4)
            while schedule_id in ids:
                schedule_id = secrets.token_hex(4)
            entry = dict(id=schedule_id, prompt=prompt, **spec, next_run=next_run,
                         last_run=None, last_status=None, enabled=True, created_at=now.timestamp(),
                         conversation_id=conversation_id or None, private=bool(private))
            self._save([*entries, entry])
            return entry

    def remove(self, schedule_id: str) -> bool:
        with _LOCK:
            entries = self._load()
            remaining = [entry for entry in entries if entry["id"] != schedule_id]
            if len(remaining) == len(entries):
                return False
            self._save(remaining)
            return True

    def set_enabled(self, schedule_id: str, enabled: bool, now: datetime) -> dict[str, Any] | None:
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean.")
        with _LOCK:
            entries = self._load()
            for entry in entries:
                if entry["id"] != schedule_id:
                    continue
                if entry["enabled"] != enabled:
                    if enabled:
                        if entry["next_run"] is None:
                            raise ValueError("This one-time schedule has finished. Add a new schedule to run it again.")
                        if entry["kind"] != "once" and entry["next_run"] <= now.timestamp():
                            entry["next_run"] = next_after(entry, now)
                    entry["enabled"] = enabled
                    self._save(entries)
                return entry
        return None

    def skip_missed(self, now: datetime) -> None:
        cutoff = now.timestamp() - MISSED_S
        with _LOCK:
            entries = self._load()
            changed = False
            for entry in entries:
                if entry["enabled"] and entry["next_run"] <= cutoff:
                    entry["next_run"] = next_after(entry, now)
                    entry["enabled"] = entry["next_run"] is not None
                    entry["last_status"] = "skipped: Kiwibro was closed"
                    changed = True
            if changed:
                self._save(entries)

    def finish(self, schedule_id: str, started: datetime, now: datetime, status: str, conversation_id: str | None) -> None:
        with _LOCK:
            entries = self._load()
            for entry in entries:
                if entry["id"] == schedule_id:
                    entry.update(last_run=started.timestamp(), last_status=status,
                                 next_run=next_after(entry, now), conversation_id=conversation_id)
                    if entry["kind"] == "once":
                        entry["enabled"] = False
                    self._save(entries)
                    break


class ScheduleRunner:
    def __init__(self, store: ScheduleStore, *, busy: Callable[[], bool],
                 run_turn: Callable[[dict[str, Any]], tuple[str | None, str, str] | None],
                 notify: Callable[[str, str], Any], clock: Callable[[], datetime] = local_now) -> None:
        self.store = store
        self.busy = busy
        self.run_turn = run_turn
        self.notify = notify
        self.clock = clock
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._startup = True

    def start(self) -> None:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="kiwibro-schedules", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                self.tick()
            except ScheduleStorageError as exc:
                log.warning("Scheduled prompts: %s", exc)
            except Exception:
                log.exception("Could not check scheduled prompts")
            threading.Event().wait(CHECK_EVERY_S)

    def tick(self) -> bool:
        """Run the oldest due entry, returning whether a turn was attempted."""
        with self._lock:
            now = self.clock()
            if self._startup:
                self.store.skip_missed(now)
                self._startup = False
            if self.busy():
                return False
            due = (entry for entry in self.store.list() if entry["enabled"] and entry["next_run"] <= now.timestamp())
            entry = min(due, key=lambda entry: entry["next_run"], default=None)
            if entry is None:
                return False
            try:
                outcome = self.run_turn(entry)
            except Exception:
                log.exception("Scheduled turn %s failed", entry["id"])
                outcome = entry["conversation_id"], "", "failed: Could not run the scheduled turn"
            if outcome is None:  # a chat became busy after the check
                return False
            conversation_id, reply, status = outcome
            self.store.finish(entry["id"], now, self.clock(), status, conversation_id)
            if reply.strip():
                try:
                    self.notify("Kiwibro", reply.lstrip().splitlines()[0][:120])
                except Exception:
                    log.warning("Could not show notification for scheduled turn %s", entry["id"], exc_info=True)
            return True


def describe(entry: dict[str, Any]) -> str:
    """One entry as a line a person or a small model reads: id, rhythm, next run in local time, prompt."""
    kind = entry["kind"]
    rhythm = (f"once at {entry['run_at'][:16].replace('T', ' ')}" if kind == "once"
              else f"every {entry['every_minutes']} minutes" if kind == "interval"
              else f"every day at {entry['time']}" if kind == "daily"
              else f"every {_WEEKDAYS[entry['weekday']].capitalize()} at {entry['time']}")
    if not entry["enabled"]:
        state = "finished" if entry["next_run"] is None else "paused"
    else:
        state = "next run " + datetime.fromtimestamp(entry["next_run"]).strftime("%Y-%m-%d %H:%M")
    return f"{entry['id']}: {rhythm}, {state}: {entry['prompt']}"


def _validate(args: dict[str, Any]) -> dict[str, Any]:
    action = args.get("action")
    if action == "add":
        return {"action": action, "prompt": _prompt(args.get("prompt")), "when": args.get("when")}
    if action == "list":
        return {"action": action}
    if action in ("remove", "pause", "resume"):
        value = args.get("id")
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{8}", value):
            raise ValueError("id must be the schedule ID from list.")
        return {"action": action, "id": value}
    raise ValueError("action must be add, list, remove, pause, or resume.")


def _origin(ctx: Any) -> tuple[str | None, bool]:
    """The chat a schedule is made in, and whether that chat is private."""
    conversation_id = getattr(ctx, "conversation_id", None) or None
    conversation = ctx.memory.db.get_conversation(conversation_id) if conversation_id else None
    return (conversation_id, bool(conversation.get("private"))) if conversation else (None, False)


def _execute(args: dict[str, Any], ctx: Any) -> Any:
    store = ScheduleStore(data_dir_for(ctx))
    action = args["action"]
    now = local_now()
    try:
        if action == "add":
            conversation_id, private = _origin(ctx)
            entry = store.add(args["prompt"], args["when"], now, conversation_id=conversation_id, private=private)
            at = datetime.fromtimestamp(entry["next_run"]).astimezone().strftime("%Y-%m-%d %H:%M %Z")
            return tool_result(True, f"Scheduled {entry['id']} for {at}.\nNothing more to do: tell the user when it will run.",
                               meta={"schedule": entry})
        if action == "list":
            entries = store.list()
            return tool_result(True, "\n".join(map(describe, entries)) if entries else "No scheduled prompts.",
                               meta={"schedules": entries})
        schedule_id = args["id"]
        changed = store.remove(schedule_id) if action == "remove" else store.set_enabled(schedule_id, action == "resume", now)
        if not changed:
            return tool_result(False, "Schedule not found.")
        verb = {"remove": "Removed", "pause": "Paused", "resume": "Resumed"}[action]
        return tool_result(True, f"{verb} schedule {schedule_id}.")
    except (ScheduleStorageError, ValueError) as exc:
        return tool_result(False, str(exc))


TOOLS = (ExtensionTool(
    name="schedule",
    description=(
        "Run a prompt later or on a rhythm, and manage those: add, list, remove, pause, resume. "
        "Example: action='add', prompt='What is the weather in Izmir today?', when='every day at 09:00'. "
        "Scheduled prompts run only while Kiwibro is open, and a scheduled run cannot ask for approval."
    ),
    parameters=schema({
        "action": {"type": "string", "enum": ["add", "list", "remove", "pause", "resume"]},
        "prompt": {"type": "string", "description": "The prompt to run (add only)."},
        "when": {"type": "string", "description": WHEN_HELP},
        "id": {"type": "string", "description": "Schedule ID for remove, pause, or resume."},
    }, required=["action"]),
    permission="ask", risk="write", category="core", phase="writing", label="Scheduled prompts",
    summary=lambda a: f"Schedule: {a.get('action', '')} {a.get('when') or a.get('id') or ''}".strip(),
    validate=_validate, execute=_execute,
),)
