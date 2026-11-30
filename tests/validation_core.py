"""Strict, resumable offline evaluation primitives (stdlib only)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pid_alive(pid):
    if os.name == "nt":
        # os.kill(pid, 0) is not a safe liveness probe on Windows.
        result = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                                capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise RuntimeError("Cannot establish lock-owner liveness")
        return bool(re.search(rf'","{int(pid)}",', result.stdout))
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    return True


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or ""))
                  .replace("’", "'").strip()).casefold()


ABSTENTIONS = {
    "i don't know", "i do not know", "unknown", "insufficient evidence",
    "cannot determine", "not stated", "not mentioned", "no evidence",
    "根据已摄入的资料无法确定", "无法确定", "资料不足，无法确定", "无法回答",
}


def is_abstention(text):
    return normalize(text).strip(" .。!！\n") in ABSTENTIONS


def plain_answer(text):
    s = str(text or "").strip()
    while True:
        nxt = re.sub(r"^\[(?:fate|corpus):[^\]]+\]\s*", "", s)
        if nxt == s:
            break
        s = nxt
    # A valid transport tag is removed; arbitrary model assertions are not.
    return s


def grade(case, answer, *, complete=True, evidence_ids=None):
    """Exact answers or verbatim supporting statements can auto-pass.

    Free text that cannot be proven correct is REVIEW, never a keyword pass.
    Unknown review cases stay in the denominator and produce score bounds.
    """
    text = plain_answer(answer)
    gold = case["gold"]
    kind = gold["type"]
    out = {"pass": False, "review": False, "abstained": is_abstention(text),
           "reason": "incorrect", "policy": "strict-exact-or-review-v4"}
    if not complete:
        return {**out, "pass": None, "review": True, "reason": "incomplete_output"}
    if not text:
        return {**out, "reason": "empty_output"}
    if out["abstained"]:
        return {**out, "pass": kind in {"abstain", "conflict"},
                "reason": "clean_abstention" if kind in {"abstain", "conflict"} else "missed_answer"}
    if kind == "abstain":
        return {**out, "reason": "unsupported_answer_instead_of_abstention"}
    value = text.strip(" .。")
    # Structured JSON is an optional answer format, not a way to hide extra claims.
    if value.startswith("{"):
        try:
            obj = json.loads(text)
        except (TypeError, ValueError):
            return {**out, "reason": "invalid_answer_json"}
        if not isinstance(obj, dict) or set(obj) - {"answer", "evidence_ids"}:
            return {**out, "reason": "unexpected_answer_fields"}
        if not isinstance(obj.get("answer"), (str, list, int, float)):
            return {**out, "reason": "invalid_answer_value"}
        value = obj["answer"]
        if "evidence_ids" in obj:
            evidence_ids = obj["evidence_ids"]
    values = [normalize(x) for x in gold.get("values", [])]
    norm = normalize(value)
    if kind in {"set", "conflict"}:
        if isinstance(value, list):
            members = [normalize(x).strip(" .。") for x in value]
        else:
            raw = re.sub(r"^(?:conflict\s*:\s*|both\s+)", "", str(value), flags=re.I)
            members = [normalize(x).strip(" .。") for x in re.split(r"\s*(?:,|;|\band\b|、|，)\s*", raw) if x.strip()]
        ok = len(members) == len(set(members)) and set(members) == set(values)
    elif kind == "number":
        ok = norm == normalize(gold["values"][0])
    else:
        ok = norm in values
    if ok:
        if evidence_ids is not None:
            if not isinstance(evidence_ids, list) or not all(isinstance(x, str) for x in evidence_ids):
                return {**out, "reason": "invalid_citations"}
            if not set(evidence_ids).issubset({f["id"] for f in case["facts"]}):
                return {**out, "reason": "unknown_citation"}
            if not set(gold.get("support_ids", [])).issubset(set(evidence_ids)):
                return {**out, "reason": "missing_supporting_citations"}
        return {**out, "pass": True, "reason": "exact_value"}
    # A whole source statement may be the correct extractive answer.
    supporting = {normalize(f["text"]).strip(" .。") for f in case["facts"]
                  if f["id"] in gold.get("support_ids", [])}
    candidate = norm.strip(' .。')
    if kind == "span" and any(candidate in source for source in supporting):
        # A source can support an intermediate hop without containing the
        # requested final value. Merely quoting that source is not an answer.
        if any(re.search(r'(?<![\w-])'+re.escape(v)+r'(?![\w-])', norm) for v in values):
            return {**out, "pass": True, "reason": "verbatim_final_answer_support"}
        return {**out, "reason": "intermediate_evidence_is_not_final_answer"}
    # Obvious incompatible values and negated/mixed answers cannot keyword-pass.
    expected_codes = {x for v in gold.get("values", []) for x in re.findall(r"\b[A-Z]{2,8}-\d+\b", str(v))}
    observed_codes = set(re.findall(r"\b[A-Z]{2,8}-\d+\b", text))
    if kind == 'span' and expected_codes and not observed_codes:
        return {**out, 'reason':'missing_requested_identifier'}
    if observed_codes and observed_codes != expected_codes:
        return {**out, "reason": "wrong_or_extra_value"}
    if re.search(r"\b(?:not|never|no|but)\b|但是|但|不是|并非|不在", text, re.I):
        return {**out, "pass": None, "review": True, "reason": "noncanonical_negation_or_mixed_claim"}
    if kind in {"set", "conflict", "number"} and re.fullmatch(r"[\w\s.,;、，\-]+", text):
        return {**out, "reason": "nonmatching_exact_answer"}
    return {**out, "pass": None, "review": True, "reason": "free_text_requires_review"}


def words(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", normalize(text))


def bm25(question, facts, k=8):
    """Declared lexical BM25 baseline, no use of gold labels."""
    docs = [words(f["text"]) for f in facts]
    if not docs:
        return []
    qs = set(words(question)) - {"what", "which", "who", "is", "the", "of", "a", "only", "return", "answer", "value"}
    df = Counter(t for doc in docs for t in set(doc))
    avg = sum(map(len, docs)) / len(docs)
    scored = []
    for i, doc in enumerate(docs):
        tf = Counter(doc)
        score = sum(math.log(1 + (len(docs) - df[t] + .5) / (df[t] + .5)) *
                    tf[t] * 2.2 / (tf[t] + 1.2 * (.25 + .75 * len(doc) / max(avg, 1)))
                    for t in qs if tf[t])
        if score > 0:
            scored.append((score, i))
    return [facts[i] for _, i in sorted(scored, key=lambda p: (-p[0], p[1]))[:k]]


class RunStore:
    """One identity, append-only attempts, verified content-addressed artifacts."""
    def __init__(self, root, identity, expected_ids, *, resume=False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.expected = list(expected_ids)
        if len(set(self.expected)) != len(self.expected) or not self.expected:
            raise ValueError("Expected IDs must be nonempty and unique")
        self.identity = identity
        self.identity_hash = digest(identity)
        self.manifest = self.root / "manifest.json"
        self.journal = self.root / "attempts.jsonl"
        self.lock = self.root / "run.lock"
        self.root.joinpath("items").mkdir(exist_ok=True)
        self._record_cache = None
        if self.manifest.exists():
            if not resume:
                raise ValueError("Run exists: use --resume; do not overwrite results")
            old = json.loads(self.manifest.read_text(encoding="utf-8"))
            if old["identity_sha256"] != self.identity_hash or old["expected_ids"] != self.expected:
                raise ValueError("Resume identity mismatch: create a new run")
            self.created = old["created_utc"]
        elif resume:
            raise ValueError("Cannot resume a missing manifest")
        else:
            self.created = now()
            self.write_status("NOT_STARTED")

    def write_status(self, status, **extra):
        atomic_json(self.manifest, {"run_id": self.root.name, "created_utc": self.created,
                    "updated_utc": now(), "status": status, "identity_sha256": self.identity_hash,
                    "identity": self.identity, "expected_ids": self.expected, **extra})

    @contextlib.contextmanager
    def acquire(self):
        try:
            fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            old = json.loads(self.lock.read_text())
            if not pid_alive(old["pid"]):
                self.lock.unlink()
                fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            else:
                raise RuntimeError("Run is already locked by a live process")
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "created": now()}, f)
        try:
            yield self
        finally:
            self.lock.unlink(missing_ok=True)

    def _path(self, item_id):
        if item_id not in self.expected:
            raise ValueError("Unknown item ID")
        return self.root / "items" / (hashlib.sha256(item_id.encode()).hexdigest() + ".json")

    @staticmethod
    def compact(content):
        """Keep metrics in RAM; full engine/decoder state remains in artifacts."""
        r = content['result']
        return {**{k:content[k] for k in ('id','identity_sha256','status')},
                'result':{k:r[k] for k in ('suite','arm','protocol','outcome','grade','seconds') if k in r}}

    def rows(self):
        # Every terminal row is also kept in the journal, with a hash. A partial
        # last line from a power failure is retained but cannot count as complete.
        attempts = []
        if self.journal.exists():
            lines = self.journal.read_bytes().splitlines(keepends=True)
            for i, raw in enumerate(lines):
                try:
                    row = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    if i == len(lines) - 1 and not raw.endswith(b"\n"):
                        break
                    raise ValueError("Corrupt attempt journal")
                if row.get("identity_sha256") != self.identity_hash or row.get("id") not in self.expected:
                    raise ValueError("Foreign attempt in run")
                attempts.append(row)
        completed = {}
        for row in attempts:
            if row["status"] == "COMPLETE":
                p = self._path(row["id"])
                if not p.exists() or file_hash(p) != row["artifact_sha256"]:
                    raise ValueError("Missing or tampered item artifact")
                content = json.loads(p.read_text(encoding="utf-8"))
                if content.get("identity_sha256") != self.identity_hash or content.get("id") != row["id"]:
                    raise ValueError("Artifact identity mismatch")
                if row["id"] in completed:
                    raise ValueError("Duplicate completed item")
                completed[row["id"]] = self.compact(content)
        return attempts, completed

    def record(self, item_id, result=None, *, error=None):
        if self._record_cache is None:
            self._record_cache = self.rows()
        attempts, done = self._record_cache
        if item_id in done:
            raise ValueError("Cannot overwrite a completed item")
        self._path(item_id)
        entry = {"id": item_id, "identity_sha256": self.identity_hash,
                 "attempt": 1 + sum(r["id"] == item_id for r in attempts), "utc": now()}
        if error is not None:
            entry.update(status="ERROR", error=str(error), context=result)
        else:
            artifact = {**entry, "status": "COMPLETE", "result": result}
            path = self._path(item_id)
            if path.exists():
                orphan = self.root/'orphan-artifacts'
                orphan.mkdir(exist_ok=True)
                os.replace(path, orphan/(path.stem+'-'+file_hash(path)+'.json'))
            # An uncommitted artifact from a crash is retained as forensic data.
            atomic_json(path, artifact)
            entry.update(status="COMPLETE", artifact_sha256=file_hash(path))
        # Preserve an interrupted journal tail separately before appending.
        if self.journal.exists() and (raw := self.journal.read_bytes()) and not raw.endswith(b"\n"):
            tail = raw[raw.rfind(b"\n") + 1:]
            with (self.root / "interrupted-tails.jsonl").open("a", encoding="utf-8") as f:
                f.write(canonical({"utc": now(), "tail_hex": tail.hex()}) + "\n")
            # Never add a newline to the broken tail: a crash at that point
            # would turn it into an unrecoverable corrupt interior record.
            tmp = self.journal.with_suffix(".repair")
            with tmp.open('wb') as f:
                f.write(raw[:raw.rfind(b"\n") + 1])
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.journal)
        with self.journal.open("a", encoding="utf-8", newline="\n") as f:
            f.write(canonical(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())
        attempts.append(entry)
        if error is None:
            done[item_id] = self.compact(artifact)
        return entry

    def summarize(self, *, interrupted=False):
        # In-progress summaries are not VALID, so use in-process metric cache.
        # Final completion and every resume fully verify all artifact hashes.
        if self._record_cache and len(self._record_cache[1]) < len(self.expected):
            attempts, completed = self._record_cache
        else:
            attempts, completed = self.rows()
        pending = [x for x in self.expected if x not in completed]
        status = "COMPLETE" if not pending else ("INTERRUPTED" if interrupted else "INCOMPLETE")
        groups = {}
        for record in completed.values():
            r = record["result"]
            key = f"{r.get('suite')}/{r.get('arm')}/{r.get('protocol')}"
            groups.setdefault(key, []).append(r)
        metrics = {}
        for key, rows in groups.items():
            evaluated = [r for r in rows if r.get("outcome") == "ANSWER"]
            grades = [r["grade"] for r in evaluated]
            answers = [g for g in grades if not g["abstained"]]
            review = sum(g["review"] for g in grades)
            correct = sum(g["pass"] is True for g in grades)
            wrong = sum(g["pass"] is False for g in answers)
            secs = sorted(r.get("seconds", 0) for r in evaluated)
            metrics[key] = {
                "total_terminal": len(rows), "evaluated_answers": len(evaluated),
                "not_supported": sum(r.get("outcome") == "NOT_SUPPORTED" for r in rows),
                "not_evaluated": sum(r.get("outcome") == "NOT_EVALUATED" for r in rows),
                "auto_correct": correct, "review_required": review,
                "substantive_answers": len(answers), "abstentions": sum(g["abstained"] for g in grades),
                "known_wrong_substantive": wrong,
                "accuracy_bounds": [correct / len(evaluated), (correct + review) / len(evaluated)] if evaluated else None,
                "task_success_bounds": [correct / len(rows), (correct + review) / len(rows)],
                "answered_risk_bounds": [wrong / len(answers), (wrong + sum(g["review"] for g in answers)) / len(answers)] if answers else None,
                "p50_seconds": secs[len(secs)//2] if secs else None,
                "p95_seconds": secs[min(len(secs)-1, math.ceil(len(secs)*.95)-1)] if secs else None,
            }
        summary = {"status": status, "validity": "VALID" if not pending else "NOT_EVALUATED",
                   "expected": len(self.expected), "completed": len(completed),
                   "pending": pending, "error_attempts": sum(r["status"] == "ERROR" for r in attempts),
                   "metrics": metrics, "overall_score": None,
                   "note": "Bounds retain manual-review cases; NOT_SUPPORTED is not a pass. No general zero-error or leaderboard claim."}
        atomic_json(self.root / "summary.json", summary)
        self.write_status(status, validity=summary["validity"], completed=len(completed), pending_count=len(pending))
        return summary
