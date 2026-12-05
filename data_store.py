"""Validated JSONL storage for the local AgentOverflow case collection."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
import re
import tempfile
import threading
from urllib.parse import urlsplit
from uuid import uuid4

SEED_PATH = Path(__file__).resolve().parent / "data" / "cases.jsonl"
LOCAL_PATH = Path(__file__).resolve().parent / "data" / "local_cases.jsonl"
_WRITE_LOCK = threading.RLock()


class CaseValidationError(ValueError):
    """A case record is malformed or unsafe to save."""


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    error_message: str
    problem_description: str
    solution: str
    language: str
    framework: str
    error_type: str
    source_url: str
    source_attribution: str
    source_license: str
    version: str = ""


_LIMITS = {
    "id": 128, "title": 200, "error_message": 2000,
    "problem_description": 4000, "solution": 8000,
    "language": 120, "framework": 120, "error_type": 120,
    "source_url": 2048, "source_attribution": 300,
    "source_license": 400, "version": 120,
}


_SECRET_PATTERN = re.compile(
    r"-----BEGIN (?:[A-Z ]*PRIVATE KEY)-----"
    r"|\b(?:sk-(?:proj-)?|gh[pousr]_|AKIA)[A-Za-z0-9_-]{16,}"
    r"|\bAuthorization\s*:\s*Bearer\s+\S{12,}"
    r"|\b(?:password|api[_-]?key|secret[_-]?key|AWS_ACCESS_KEY_ID)\s*[:=]\s*['\"]?\S{12,}",
    re.I,
)


def _validated(record, *, local: bool) -> Case:
    if not isinstance(record, dict):
        raise CaseValidationError("record must be an object")
    names = set(_LIMITS)
    unexpected = record.keys() - names
    if unexpected:
        raise CaseValidationError("record has unknown fields")
    values = {}
    for name, maximum in _LIMITS.items():
        value = record.get(name, "" if name == "version" else None)
        if not isinstance(value, str):
            raise CaseValidationError(f"{name} must be text")
        value = value.strip()
        if not value and name not in {"version", "source_url"}:
            raise CaseValidationError(f"{name} is required")
        if len(value) > maximum:
            raise CaseValidationError(f"{name} exceeds {maximum} characters")
        if _SECRET_PATTERN.search(value):
            raise CaseValidationError(f"{name} contains possible sensitive content")
        values[name] = value
    url = values["source_url"]
    if url:
        try:
            parsed = urlsplit(url)
            valid = (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                     and not parsed.username and not parsed.password
                     and not re.search(r"[\s\\\x00-\x1f\x7f]", url)
                     and not re.search(r"[\s\\]", parsed.netloc))
            if not valid:
                raise ValueError
            _ = parsed.port
        except ValueError:
            raise CaseValidationError("source_url must be a safe HTTP(S) URL") from None
    elif not local or not re.search(r"\b(original|local)\b", values["source_attribution"], re.I):
        raise CaseValidationError("source_url is required unless attribution identifies an original local case")
    return Case(**values)


_SEMANTIC_FIELDS = ("title", "error_message", "problem_description", "solution",
                    "language", "framework", "error_type")


def _semantic_key(case: Case) -> tuple[str, ...]:
    return tuple(" ".join(getattr(case, name).split()).casefold() for name in _SEMANTIC_FIELDS)


def _check_duplicate(case: Case, existing: list[Case]) -> None:
    if any(previous.id == case.id for previous in existing):
        raise CaseValidationError("duplicate id")
    key = _semantic_key(case)
    if any(_semantic_key(previous) == key for previous in existing):
        raise CaseValidationError("duplicate case")


def load_cases(seed_path: Path | str = SEED_PATH,
               local_path: Path | str | None = LOCAL_PATH) -> list[Case]:
    """Load the immutable seed collection and optional local additions."""
    seed_path = Path(seed_path)
    if not seed_path.exists():
        raise FileNotFoundError(f"Seed cases file not found: {seed_path}")
    paths = [(seed_path, False)]
    if local_path is not None and Path(local_path).exists():
        paths.append((Path(local_path), True))
    cases = []
    for path, is_local in paths:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        record = json.loads(line)
                        case = _validated(record, local=is_local)
                        _check_duplicate(case, cases)
                        cases.append(case)
                    except (CaseValidationError, ValueError, TypeError) as exc:
                        reason = str(exc) if isinstance(exc, CaseValidationError) else "invalid JSON"
                        raise CaseValidationError(f"Malformed record at {path.name}:{line_number}: {reason}") from None
    return cases


def add_case(fields: dict, seed_path: Path | str = SEED_PATH,
             local_path: Path | str | None = LOCAL_PATH) -> Case:
    if local_path is None:
        raise ValueError("A local path is required to save a case")
    local_path = Path(local_path)
    with _WRITE_LOCK:
        existing_cases = load_cases(seed_path=seed_path, local_path=local_path)
        if not isinstance(fields, dict):
            raise CaseValidationError("record must be an object")
        values = {key: value for key, value in fields.items() if key != "id"}
        case = _validated({"id": f"local-{uuid4().hex}", **values}, local=True)
        _check_duplicate(case, existing_cases)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        existing = local_path.read_bytes() if local_path.exists() else b""
        line = (json.dumps(asdict(case), ensure_ascii=False) + "\n").encode("utf-8")
        fd, temporary = tempfile.mkstemp(dir=local_path.parent, prefix=".cases-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(existing)
                if existing and not existing.endswith(b"\n"):
                    stream.write(b"\n")
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, local_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return case
