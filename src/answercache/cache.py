"""The cache: who may reuse an answer, for how long, and which check has to say yes first."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .checks import differences
from .text import plain

# Questions about oneself have a different answer for each person, even word for word: they are never shared.
OWN = re.compile(r"\b(mi|mis|mio|mia|mios|mias|me|conmigo|yo|nuestr[oa]s?|tengo|soy|estoy|my|mine|i|i'm|i've|our|we)\b")
PERSONAL = re.compile(r"[\w.+-]+@[\w-]+\.\w+|\b[a-z]{2}\d{2}(?:[ ]?\w{4}){3,7}\b|\b\d{8}[ -]?[a-z]\b|\b[xyz]\d{7}[a-z]\b|(?:\+?\d[ -]?){9,}", re.IGNORECASE)


def personal(question: str) -> bool:
    return bool(OWN.search(plain(question).replace("’", "'")) or PERSONAL.search(question))


@dataclass(frozen=True)
class Scope:
    """Two requests share answers only if all of this is the same. It has to come from the application, never from the customer."""

    tenant: str
    audience: str = "public"  # the permissions of whoever asks: an answer made with internal documents stays with those who can read them
    documents: str = ""  # version of the documents: with a new one the old answers are never found again
    assistant: str = ""  # model and instructions
    user: str = ""  # set only for questions about oneself

    def key(self) -> str:
        return hashlib.sha256(json.dumps([self.tenant, self.audience, self.documents, self.assistant, self.user]).encode()).hexdigest()


@dataclass
class Result:
    """What the cache did and why. `answer` is None when the model has to be asked."""

    answer: str | None = None
    id: int | None = None
    stored: str = ""
    similarity: float = 0.0
    score: float | None = None
    why: list[str] = field(default_factory=list)


class CodeCheck:
    """The check that needs no model: a similarity and no visible difference between the two questions."""

    name = "similarity + code"

    def __init__(self, threshold: float = 0.93):
        self.threshold = threshold

    def __call__(self, asked: str, stored: str, similarity: float) -> tuple[bool, float, list[str]]:
        found = differences(asked, stored)
        if similarity < self.threshold:
            found = [*found, "similarity"]
        return not found, similarity, found


class AnswerCache:
    def __init__(self, encode, check=None, path: str | Path = ":memory:", ttl: float = 86_400, floor: float = 0.85,
                 personal=personal, clock=time.time):
        """`encode`: text -> unit vector. `check`: (asked, stored, similarity) -> (yes or no, score, reasons). `personal`: is this
        question about whoever asks? The default is strict: it also holds back "how do I activate my card", which has one answer for all."""
        self.personal = personal
        self.encode, self.check, self.ttl, self.floor, self.clock = encode, check or CodeCheck(), ttl, floor, clock
        self.db, self.lock = sqlite3.connect(str(path), check_same_thread=False), threading.RLock()
        self.db.execute("CREATE TABLE IF NOT EXISTS answers "
                        "(id INTEGER PRIMARY KEY, scope TEXT, question TEXT, exact TEXT, answer TEXT, vector BLOB, expires REAL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS by_scope ON answers (scope, exact)")
        self.vectors: dict[str, tuple[list[int], np.ndarray]] = {}

    @staticmethod
    def _exact(question: str) -> str:
        return " ".join(re.findall(r"\w+", plain(question)))

    def _scope(self, question: str, scope: Scope, user: str) -> Scope | None:
        """Where this question may look and be kept. None: nowhere."""
        if not scope.tenant:
            return None
        if self.personal(question):
            return Scope(scope.tenant, scope.audience, scope.documents, scope.assistant, user) if user else None
        return Scope(scope.tenant, scope.audience, scope.documents, scope.assistant)

    def _rows(self, key: str) -> tuple[list[int], np.ndarray]:
        if key not in self.vectors:
            rows = self.db.execute("SELECT id, vector FROM answers WHERE scope = ? ORDER BY id", (key,)).fetchall()
            vectors = [np.frombuffer(r[1], dtype=np.float32) for r in rows]
            self.vectors[key] = ([r[0] for r in rows], np.stack(vectors) if rows else np.empty((0, 0), np.float32))
        return self.vectors[key]

    def find(self, question: str, scope: Scope, user: str = "") -> Result:
        where = self._scope(question, scope, user)
        if where is None:
            return Result(why=["personal" if scope.tenant else "no tenant"])
        with self.lock:
            now, key = self.clock(), where.key()
            row = self.db.execute("SELECT id, question, answer FROM answers WHERE scope = ? AND exact = ? AND expires > ? ORDER BY id DESC",
                                  (key, self._exact(question), now)).fetchone()
            if row:
                return Result(row[2], row[0], row[1], 1.0, 1.0, ["same words"])
            ids, vectors = self._rows(key)
            if not ids:
                return Result(why=["nothing stored"])
            near = vectors @ self.encode(question)
            for i in np.argsort(-near)[:5]:  # the closest one that has not expired
                row = self.db.execute("SELECT id, question, answer FROM answers WHERE id = ? AND expires > ?", (ids[i], now)).fetchone()
                if row:
                    break
            else:
                return Result(why=["expired"])
        similarity = float(near[i])
        if similarity < self.floor:
            return Result(similarity=similarity, stored=row[1], why=["similarity"])
        yes, score, why = self.check(question, row[1], similarity)
        return Result(row[2] if yes else None, row[0], row[1], similarity, score, list(why))

    def store(self, question: str, answer: str, scope: Scope, user: str = "") -> int | None:
        where = self._scope(question, scope, user)
        if where is None or not answer.strip():
            return None
        key, vector = where.key(), np.asarray(self.encode(question), dtype=np.float32)
        with self.lock, self.db:
            ids, vectors = self._rows(key)
            done = self.db.execute("INSERT INTO answers (scope, question, exact, answer, vector, expires) VALUES (?, ?, ?, ?, ?, ?)",
                                   (key, question, self._exact(question), answer, vector.tobytes(), self.clock() + self.ttl))
            self.vectors[key] = ([*ids, done.lastrowid], np.vstack([vectors, vector]) if len(ids) else vector[None])
            return done.lastrowid

    def forget(self, id: int) -> bool:
        """An answer reported as wrong stops being served at once."""
        with self.lock, self.db:
            found = self.db.execute("SELECT scope FROM answers WHERE id = ?", (id,)).fetchone()
            if found:
                self.db.execute("DELETE FROM answers WHERE id = ?", (id,))
                self.vectors.pop(found[0], None)
            return bool(found)

    def purge(self) -> int:
        with self.lock, self.db:
            n = self.db.execute("DELETE FROM answers WHERE expires <= ?", (self.clock(),)).rowcount
            self.vectors.clear()
            return n
