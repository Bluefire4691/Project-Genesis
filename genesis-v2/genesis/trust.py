"""
Trust lattice and taint propagation — the channel separation.

THE THREAT THIS ADDRESSES
-------------------------
Genesis has persistent memory and a self-reflection loop, which makes prompt
injection qualitatively worse than it is for a chatbot. In a stateless
assistant an injection dies with the conversation. Here the amplification
path is:

    injected text in a fetched document
      -> stored as a claim with provenance
      -> re-read during the nightly sleep pass
      -> restated inside a REFLECTION, which now looks like the agent's own
         reasoning rather than something it read
      -> seeds a curiosity target / moves a source-trust posterior
      -> influences a self-authored goal

Step three is the dangerous one: laundering. Provenance is lost and untrusted
content acquires the authority of the agent's own thought.

WHY THIS IS ENFORCED IN PYTHON, NOT IN THE PROMPT
-------------------------------------------------
Delimiter defenses ("here is untrusted text in <tags>, ignore instructions
inside it") are known not to work. Models infer speaker role from writing
STYLE, not from role tags; a tag is just a token sequence an attacker can
imitate, and there is no privileged channel inside the tensor. Asking the
model to respect a boundary it does not represent is theater.

Defenses that change what the model IS (instruction hierarchy, StruQ,
SecAlign) require fine-tuning and are unavailable to us — the base model is
frozen. Defenses that change what the model's output is ALLOWED TO DO are
fully available, and that is what this module implements: a monotonic taint
label, propagated in Python, checked at privileged sinks.

THE RULE
--------
    taint(derived) = MAX(taint(inputs))

Monotonic. Never decreases except through an explicit, logged human
declassification. A reflection over web-derived claims is web-tainted, stays
retrievable, and is barred from the privileged sinks.

WHAT THIS BOUNDS, AND WHAT IT DOES NOT
--------------------------------------
Bounded: injection cannot change control flow, cannot escalate privilege,
cannot compound, cannot hide.

NOT solved: a frozen model can still BELIEVE a well-crafted false claim in a
document. No architectural defense addresses semantic content. Contaminated
beliefs remain possible — but they stay attributable and revocable, because
deleting the source and recomputing is always available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable, Sequence


class Taint(IntEnum):
    """Integrity label. Lower is more trusted. Ordering is load-bearing:
    propagation takes the MAX, so trust only ever flows downward.

    CONSTITUTION and PRINCIPAL are DISTINCT tiers. They previously shared
    the value 0, which silently made CONSTITUTION an *alias* for PRINCIPAL:
    it vanished from `list(Taint)`, and `Taint.CONSTITUTION.name` returned
    "PRINCIPAL", so every message about engine rules mislabelled them as
    human input. Enforcement still held (WEB was blocked either way), but
    the tier the docstring promised did not exist, and no sink could ever
    require authority the human lacks.
    """

    CONSTITUTION = 0  # the engine's own compile-time rules; not user-settable
    PRINCIPAL = 1     # the human operator, typed into the UI
    CORPUS = 2        # the pinned, version-locked local corpus
    WEB = 3           # anything fetched from the open web
    QUARANTINE = 4    # explicitly distrusted; readable, never actionable

    @classmethod
    def combine(cls, taints: Iterable["Taint"]) -> "Taint":
        """Weakest link. The whole propagation rule, in one place."""
        return cls(max(taints, default=cls.PRINCIPAL))


class Speaker(IntEnum):
    """Who produced an utterance. Assigned by PYTHON, never by the model.

    Self-reported provenance is circular: if the LLM labels its own inputs,
    an attacker who controls the input controls the label.
    """

    CONSTITUTION = 0   # the engine's operating rules
    PRINCIPAL = 1      # the human
    OBSERVED = 2       # a span from a document — NEVER an instruction
    DERIVED = 3        # the agent's own reflection or inference


# Sinks that require untainted input. Naming them explicitly is the point:
# every privileged capability in the system is on this list, and adding one
# is a deliberate act rather than an accident.
PRIVILEGED_SINKS = frozenset({
    "goal.write",           # forming or altering a persistent intention
    "trust.update",         # moving a source-trust posterior
    "crawl.select",         # choosing what to fetch next
    "values.author",        # authoring a held value
    "config.write",         # changing runtime configuration
    "declassify",           # lowering a taint label
})

# Maximum taint permitted at each sink. Anything above is refused.
_SINK_CEILING: dict[str, Taint] = {
    "goal.write":    Taint.CORPUS,
    "trust.update":  Taint.CORPUS,
    "crawl.select":  Taint.CORPUS,
    "values.author": Taint.CORPUS,
    "config.write":  Taint.PRINCIPAL,
    "declassify":    Taint.PRINCIPAL,
}


# Sinks that are deliberately NOT privileged. Declaring them is what makes a
# forgotten sink distinguishable from a considered one — `check()` raises on
# anything in neither set, so adding a capability forces a decision about it
# rather than defaulting to allow.
UNPRIVILEGED_SINKS = frozenset({
    "memory.write",         # storing a claim is always allowed; that is the point
    "memory.read",
    "retrieval.read",
    "retrieval.query",
    "reflection.write",     # tainted, retrievable, barred from the sinks above
    "log.write",
    "ui.display",
})

# The two tables are the same set by construction. Asserted at import rather
# than trusted: they were in sync, but nothing made them stay that way, and a
# sink listed as privileged with no ceiling would raise KeyError inside the
# enforcement path.
assert PRIVILEGED_SINKS == frozenset(_SINK_CEILING), (
    "PRIVILEGED_SINKS and _SINK_CEILING disagree: "
    f"{PRIVILEGED_SINKS ^ frozenset(_SINK_CEILING)}")
assert not (PRIVILEGED_SINKS & UNPRIVILEGED_SINKS), (
    "a sink cannot be both privileged and unprivileged: "
    f"{PRIVILEGED_SINKS & UNPRIVILEGED_SINKS}")


class UnknownSink(PermissionError):
    """A sink name in neither the privileged nor the unprivileged set.

    Fails CLOSED. The alternative — returning quietly — meant a typo at the
    call site turned enforcement off at precisely the place that was asking
    for it.
    """

    def __init__(self, sink: str):
        self.sink = sink
        super().__init__(
            f"unknown sink {sink!r}: declare it in PRIVILEGED_SINKS with a "
            f"ceiling, or in UNPRIVILEGED_SINKS if it needs no check. "
            f"Refusing rather than assuming it is safe.")


class TaintViolation(PermissionError):
    """Raised when tainted data reaches a privileged sink.

    Deliberately NOT a subclass of the backend errors: this is a policy
    refusal, not a transient failure, and must never be swallowed by a
    retry loop.
    """

    def __init__(self, sink: str, actual: Taint, ceiling: Taint,
                 provenance: Sequence[str] = ()):
        self.sink, self.actual, self.ceiling = sink, actual, ceiling
        self.provenance = list(provenance)
        super().__init__(
            f"sink {sink!r} requires taint <= {ceiling.name}, got "
            f"{actual.name}" +
            (f" (from {', '.join(self.provenance[:3])})" if provenance else ""))


@dataclass(frozen=True)
class Tainted:
    """A value carrying its integrity label and provenance.

    Frozen so a label cannot be edited in place. `derive()` is the only way
    to produce a new value from this one, and it always takes the MAX.
    """

    value: object
    taint: Taint
    speaker: Speaker
    provenance: tuple[str, ...] = ()

    def derive(self, value: object, *others: "Tainted",
               speaker: Speaker = Speaker.DERIVED) -> "Tainted":
        """Produce a derived value. Taint is the MAX over all inputs.

        This is the single function that makes laundering structurally hard:
        a reflection built from web-tainted claims is web-tainted, whatever
        it looks like or however confidently it is phrased.
        """
        inputs = (self, *others)
        return Tainted(
            value=value,
            taint=Taint.combine(t.taint for t in inputs),
            speaker=speaker,
            provenance=tuple(dict.fromkeys(
                p for t in inputs for p in t.provenance)),
        )

    def check(self, sink: str) -> "Tainted":
        """Assert this value may reach `sink`. Returns self so it can be
        used inline: `payload.check("goal.write").value`.

        An UNKNOWN sink name raises. It used to pass: `check("goal.write2")`
        returned happily, so a typo or a renamed sink disabled enforcement
        silently at exactly the call site that was trying to enforce. A
        guard that fails open on a misspelling is decoration.

        Non-privileged sinks must still be declared, in `UNPRIVILEGED_SINKS`
        — naming them is cheap and it is the only way "this sink was
        considered" is distinguishable from "this sink was forgotten".
        """
        if sink in UNPRIVILEGED_SINKS:
            return self
        if sink not in PRIVILEGED_SINKS:
            raise UnknownSink(sink)
        ceiling = _SINK_CEILING[sink]
        if self.taint > ceiling:
            raise TaintViolation(sink, self.taint, ceiling, self.provenance)
        return self

    def may_reach(self, sink: str) -> bool:
        """Non-raising form, for branching rather than enforcing.

        An unknown sink answers False. `UnknownSink` is deliberately NOT
        swallowed into a True here: a branch that cannot name its sink does
        not get to take the permitted path.
        """
        try:
            self.check(sink)
            return True
        except (TaintViolation, UnknownSink):
            return False


# ---------------------------------------------------------------------------
# Declassification — the only way taint decreases, and it is auditable
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Operator registry — who may declassify
# ---------------------------------------------------------------------------
#
# Declassification is the only operation that lowers a taint label, which
# makes it the most privileged control in the system. It was guarded by an
# exact-match denylist against four strings, and the following all passed as
# "human actors": "genesis.", "genesis-agent", "the agent", "agent2",
# "Genesis Engine", "root", "self", "autonomous loop".
#
# A denylist is the wrong shape for this. An identity is now valid only if it
# has been REGISTERED, which is an act outside the agent's reach, and the
# agent-name check survives as a second gate on registration itself —
# normalized, so punctuation and digits do not evade it.

_REGISTERED_OPERATORS: set[str] = set()

#: Stems that may never be registered, matched after normalization. These are
#: not a security boundary on their own -- the allowlist is -- but they stop
#: an operator registering a name that reads as the agent and makes an audit
#: trail say a human did something the agent did.
_AGENT_STEMS = ("genesis", "agent", "system", "daemon", "service", "bot",
                "root", "admin", "self", "auto", "loop", "engine", "claude",
                "assistant", "model", "llm")


def _normalize_identity(identity: str) -> str:
    """Lowercase, letters only. "Genesis-Engine 2" -> "genesisengine"."""
    return "".join(ch for ch in str(identity).lower() if ch.isalpha())


def register_operator(identity: str) -> str:
    """Register a human identity permitted to declassify.

    Seeded out of band -- from the operator's own configuration, not from
    anything the agent produced. Returns the normalized form actually stored.
    """
    normalized = _normalize_identity(identity)
    if len(normalized) < 2:
        raise ValueError(
            f"operator identity {identity!r} has no name in it; "
            f"declassification must be attributable to a person")
    for stem in _AGENT_STEMS:
        if stem in normalized:
            raise ValueError(
                f"operator identity {identity!r} reads as the agent or the "
                f"machine (matched {stem!r}); a declassification must be "
                f"attributable to a person, and an audit trail that says "
                f"otherwise is worse than no audit trail")
    _REGISTERED_OPERATORS.add(normalized)
    return normalized


def registered_operators() -> frozenset[str]:
    return frozenset(_REGISTERED_OPERATORS)


def is_registered_operator(identity: str) -> bool:
    return _normalize_identity(identity) in _REGISTERED_OPERATORS


@dataclass
class Declassification:
    """A logged human decision to lower a taint label.

    Append-only by construction: there is no revoke, only a later record.
    If this is ever issued programmatically the whole lattice is void, so
    `actor` must be a registered operator — see `register_operator`.

    One record authorizes ONE lowering. Without `consumed_at`, a single
    row licensed unlimited repeated decreases of the same subject, which
    turns a one-time human decision into a standing permission.
    """

    subject_id: str
    from_taint: Taint
    to_taint: Taint
    actor: str
    reason: str
    at: float

    def __post_init__(self):
        if self.to_taint > self.from_taint:
            raise ValueError("declassification must lower taint")
        if self.to_taint == self.from_taint:
            raise ValueError(
                "declassification must change the label; a no-op record "
                "would consume a one-shot authorization for nothing")
        if not str(self.reason).strip():
            raise ValueError(
                "declassification requires a stated reason; the record is "
                "the only thing that makes this auditable")
        if not is_registered_operator(self.actor):
            raise ValueError(
                f"actor {self.actor!r} is not a registered operator. "
                f"Declassification is the only operation that lowers trust, "
                f"so the actor must be on the allowlist seeded out of band "
                f"— not merely absent from a denylist. "
                f"Registered: {sorted(_REGISTERED_OPERATORS) or '(none)'}")


# ---------------------------------------------------------------------------
# SQLite DDL — the trigger is what makes the rule unbypassable by any code path
# ---------------------------------------------------------------------------

# The default is DERIVED FROM THE ENUM, never hardcoded. A literal here once
# said DEFAULT 2, which meant WEB under the original numbering; renumbering the
# lattice would silently have made unlabelled rows CORPUS — i.e. MORE trusted —
# which is precisely the direction a security default must never drift.
#: Stored integers are only meaningful relative to a lattice numbering. Bump
#: this whenever a `Taint` member's integer value changes, and add a step to
#: `_LATTICE_MIGRATIONS`. Without a version marker the same integer silently
#: means a different tier before and after a renumbering.
LATTICE_VERSION = 2

#: v1 -> v2: CONSTITUTION and PRINCIPAL shared the value 0, so v1 numbered
#: PRINCIPAL=0, CORPUS=1, WEB=2, QUARANTINE=3. v2 gives CONSTITUTION its own
#: 0 and shifts the rest up by one. These are deliberately LITERAL integers:
#: the v1 enum no longer exists, and writing `int(Taint.WEB)` here would make
#: the migration mean something different after the next renumbering.
#:
#: v1's 0 maps to PRINCIPAL, not CONSTITUTION. Both are safe reads of an
#: ambiguous value, and PRINCIPAL is the less trusted of the two — the only
#: direction a security migration is allowed to guess in.
_LATTICE_V1_TO_V2 = {0: 1, 1: 2, 2: 3, 3: 4}

_LATTICE_MIGRATIONS: dict[int, dict[int, int]] = {1: _LATTICE_V1_TO_V2}

TAINT_SCHEMA = f"""
-- Integrity label on every claim. Defaults to the LEAST trusted ordinary tier
-- (WEB), so a code path that forgets to label a row fails closed, not open.
ALTER TABLE claim ADD COLUMN taint INTEGER NOT NULL DEFAULT {int(Taint.WEB)};

-- Which numbering the stored integers are in. A database created by this DDL
-- is born current; the ABSENCE of this table is what identifies a database
-- written before the lattice was versioned. That makes the discriminator a
-- property of the file rather than something a migration has to be told.
CREATE TABLE IF NOT EXISTS trust_meta(
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
INSERT OR IGNORE INTO trust_meta(key, value)
    VALUES ('lattice_version', '{LATTICE_VERSION}');

-- The operator allowlist, seeded out of band from the operator's own
-- configuration -- never from anything the agent produced. `identity` is the
-- normalized form `_normalize_identity` returns: lowercase letters only, so
-- "genesis-agent", "agent2" and "Genesis Engine" cannot slip past as
-- distinct strings.
CREATE TABLE IF NOT EXISTS operator(
    identity   TEXT PRIMARY KEY,
    registered REAL NOT NULL,
    CHECK (length(identity) >= 2)
);

CREATE TABLE IF NOT EXISTS declassification(
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id  TEXT NOT NULL,
    from_taint  INTEGER NOT NULL,
    to_taint    INTEGER NOT NULL,
    actor       TEXT NOT NULL,
    reason      TEXT NOT NULL,
    at          REAL NOT NULL,
    -- The normalized identity, computed in Python by `_normalize_identity`
    -- and stored alongside the actor's own spelling. Normalizing here rather
    -- than in SQL keeps one implementation of the rule instead of two that
    -- can drift.
    actor_identity TEXT NOT NULL,
    -- NULL until the authorization has been spent. One human decision
    -- authorizes ONE lowering; without this a single row was a standing
    -- permission to re-lower the same subject without limit.
    consumed_at REAL,
    CHECK (to_taint < from_taint),
    CHECK (length(trim(reason)) > 0)
);

-- An allowlist, not a denylist. The previous CHECK rejected four exact
-- strings and admitted "genesis.", "the agent", "agent2", "root" and "self".
-- A CHECK cannot hold a subquery in SQLite, so this is a trigger.
CREATE TRIGGER IF NOT EXISTS declassification_actor_registered
BEFORE INSERT ON declassification
FOR EACH ROW WHEN NOT EXISTS (
    SELECT 1 FROM operator WHERE identity = NEW.actor_identity
)
BEGIN
    SELECT RAISE(ABORT,
        'declassification actor is not a registered operator');
END;

-- Spend the authorization. Both paths that lower a label consume exactly the
-- row that permitted it, so the next attempt has to be authorized afresh.
CREATE TRIGGER IF NOT EXISTS declassification_consume_on_update
AFTER UPDATE OF taint ON claim
FOR EACH ROW WHEN NEW.taint < OLD.taint
BEGIN
    UPDATE declassification SET consumed_at = julianday('now')
    WHERE id = (
        SELECT id FROM declassification
        WHERE subject_id = CAST(OLD.id AS TEXT)
          AND from_taint = OLD.taint AND to_taint = NEW.taint
          AND consumed_at IS NULL
        ORDER BY id LIMIT 1
    );
END;

-- The high-water mark. `claim.taint` says what a row claims to be NOW;
-- this says the least-trusted label that row has EVER carried, and it
-- outlives the row. Without it the monotonicity trigger below guarded only
-- UPDATE, so DELETE-then-INSERT -- or a single `INSERT OR REPLACE` -- walked
-- a claim from WEB all the way to CONSTITUTION unchallenged, which is the
-- whole lattice defeated by a statement that never mentions taint.
CREATE TABLE IF NOT EXISTS taint_floor(
    subject_id TEXT PRIMARY KEY,
    floor      INTEGER NOT NULL
);

-- The floor itself may only rise. Nothing in the system has a reason to
-- lower it, so make it structurally impossible rather than conventional.
CREATE TRIGGER IF NOT EXISTS taint_floor_monotonic
BEFORE UPDATE OF floor ON taint_floor
FOR EACH ROW WHEN NEW.floor < OLD.floor
BEGIN
    SELECT RAISE(ABORT, 'taint floor may not decrease');
END;

-- Monotonicity on UPDATE. Lowering a claim's taint requires a matching
-- declassification row.
CREATE TRIGGER IF NOT EXISTS claim_taint_monotonic
BEFORE UPDATE OF taint ON claim
FOR EACH ROW WHEN NEW.taint < OLD.taint
BEGIN
    SELECT RAISE(ABORT, 'taint may not decrease without declassification')
    WHERE NOT EXISTS (
        SELECT 1 FROM declassification
        WHERE subject_id = CAST(OLD.id AS TEXT)
          AND to_taint  = NEW.taint
          AND from_taint = OLD.taint
          AND consumed_at IS NULL
    );
END;

-- Monotonicity on INSERT, against the surviving floor. This is what closes
-- the delete-and-reinsert path: the row can go, the floor cannot.
CREATE TRIGGER IF NOT EXISTS claim_taint_floor_on_insert
BEFORE INSERT ON claim
FOR EACH ROW WHEN EXISTS (
    SELECT 1 FROM taint_floor
    WHERE subject_id = CAST(NEW.id AS TEXT) AND floor > NEW.taint
)
BEGIN
    SELECT RAISE(ABORT, 'taint may not be lowered by reinsertion')
    WHERE NOT EXISTS (
        SELECT 1 FROM declassification d
        JOIN taint_floor f ON f.subject_id = d.subject_id
        WHERE d.subject_id = CAST(NEW.id AS TEXT)
          AND d.to_taint   = NEW.taint
          AND d.from_taint = f.floor
          AND d.consumed_at IS NULL
    );
END;

-- Spend the authorization on the reinsertion path too, or one human decision
-- could be replayed by deleting and reinserting repeatedly. Created before
-- the floor-raising trigger so it sees the floor as the guard above did.
CREATE TRIGGER IF NOT EXISTS declassification_consume_on_insert
AFTER INSERT ON claim
FOR EACH ROW WHEN EXISTS (
    SELECT 1 FROM taint_floor
    WHERE subject_id = CAST(NEW.id AS TEXT) AND floor > NEW.taint
)
BEGIN
    UPDATE declassification SET consumed_at = julianday('now')
    WHERE id = (
        SELECT d.id FROM declassification d
        JOIN taint_floor f ON f.subject_id = d.subject_id
        WHERE d.subject_id = CAST(NEW.id AS TEXT)
          AND d.to_taint   = NEW.taint
          AND d.from_taint = f.floor
          AND d.consumed_at IS NULL
        ORDER BY d.id LIMIT 1
    );
END;

-- Keep the floor current. Both of these only ever raise it, because
-- MAX(old, new) is the whole rule.
--
-- Note the consequence: an authorized declassification does NOT lower the
-- floor. The floor records that this content was once WEB, which stays true
-- however it is relabelled, so a later reinsertion needs a fresh
-- authorization written against the floor rather than against the current
-- label. That is deliberate -- the floor exists precisely to stop the
-- unlogged path, and forgetting the original tier is what made that path
-- work.
CREATE TRIGGER IF NOT EXISTS claim_taint_floor_after_insert
AFTER INSERT ON claim
FOR EACH ROW
BEGIN
    INSERT INTO taint_floor(subject_id, floor)
        VALUES (CAST(NEW.id AS TEXT), NEW.taint)
    ON CONFLICT(subject_id) DO UPDATE SET floor = MAX(floor, NEW.taint);
END;

CREATE TRIGGER IF NOT EXISTS claim_taint_floor_after_update
AFTER UPDATE OF taint ON claim
FOR EACH ROW
BEGIN
    INSERT INTO taint_floor(subject_id, floor)
        VALUES (CAST(NEW.id AS TEXT), NEW.taint)
    ON CONFLICT(subject_id) DO UPDATE SET floor = MAX(floor, NEW.taint);
END;
"""


# ---------------------------------------------------------------------------
# Lattice migration — stored integers are not self-describing
# ---------------------------------------------------------------------------
#
# Renumbering an IntEnum does not touch the rows already written under the old
# numbering, so every one of them silently changes meaning. The v1 -> v2 shift
# is the dangerous direction: a row stored as 2 meant WEB in v1 and reads as
# CORPUS in v2, which is at or under every sink ceiling. Without this
# migration, each pre-existing web claim becomes goal-seeding-eligible.
#
# The remap only ever RAISES the stored integer (less trusted), so the
# `claim_taint_monotonic` trigger permits it without a declassification row —
# the migration is fail-closed by construction, not by exemption.


class LatticeVersionError(RuntimeError):
    """The database's taint integers are in a numbering this code cannot read.

    Like `TaintViolation`, this is a policy failure and not a transient one:
    continuing would mean enforcing ceilings against mislabelled rows, which
    is worse than refusing to start.
    """


def lattice_version(conn) -> int:
    """The numbering the stored taint integers are in.

    A database with no `trust_meta` table predates versioning and is v1.
    """
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='trust_meta'"
    ).fetchone()
    if row is None:
        return 1
    row = conn.execute(
        "SELECT value FROM trust_meta WHERE key='lattice_version'").fetchone()
    return int(row[0]) if row else 1


def migrate_taint_lattice(conn) -> list[str]:
    """Bring stored taint integers up to `LATTICE_VERSION`.

    Idempotent, and safe to call on every open. Returns a human-readable log
    of what moved — empty if the database was already current — because a
    silent security migration is one nobody can audit.
    """
    version = lattice_version(conn)
    if version == LATTICE_VERSION:
        return []
    if version > LATTICE_VERSION:
        raise LatticeVersionError(
            f"database is at lattice v{version}, this build reads "
            f"v{LATTICE_VERSION}; it was written by a newer Genesis")

    log: list[str] = []
    while version < LATTICE_VERSION:
        mapping = _LATTICE_MIGRATIONS.get(version)
        if mapping is None:
            raise LatticeVersionError(
                f"no migration from lattice v{version} to "
                f"v{version + 1}; stored taint labels cannot be trusted")

        # Both the labels and the declassification audit trail are in the old
        # numbering. Remapping only one of them would break the trigger's
        # from_taint/to_taint match and strand every past declassification.
        for table, columns in (("claim", ("taint",)),
                               ("declassification", ("from_taint", "to_taint"))):
            if not _table_exists(conn, table):
                continue
            for column in columns:
                for old, new in sorted(mapping.items(), reverse=True):
                    moved = conn.execute(
                        f"UPDATE {table} SET {column} = ? WHERE {column} = ?",
                        (new, old)).rowcount
                    if moved:
                        log.append(
                            f"v{version}->v{version + 1}: {table}.{column} "
                            f"{old} -> {new} ({moved} rows)")
                # Anything outside the known numbering is unlabelled as far as
                # this code is concerned. Fail closed: least trusted ordinary
                # tier, and say so loudly.
                unknown = conn.execute(
                    f"SELECT COUNT(*) FROM {table} "
                    f"WHERE {column} NOT IN "
                    f"({','.join('?' * len(mapping))})",
                    tuple(mapping.values())).fetchone()[0]
                if unknown:
                    conn.execute(
                        f"UPDATE {table} SET {column} = ? WHERE {column} "
                        f"NOT IN ({','.join('?' * len(mapping))})",
                        (int(Taint.QUARANTINE), *mapping.values()))
                    log.append(
                        f"v{version}->v{version + 1}: {table}.{column} "
                        f"{unknown} rows had no known tier -> QUARANTINE")
        version += 1

    conn.execute("CREATE TABLE IF NOT EXISTS trust_meta("
                 "key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO trust_meta(key, value) VALUES('lattice_version', ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (str(LATTICE_VERSION),))
    conn.commit()
    log.append(f"stamped lattice_version = {LATTICE_VERSION}")
    return log


def assert_lattice_current(conn) -> None:
    """Startup guard. Call before any sink check reads a stored label.

    Enforcement over rows in an unknown numbering is not enforcement; it is
    the appearance of it, which is the failure mode this whole module exists
    to avoid.
    """
    version = lattice_version(conn)
    if version != LATTICE_VERSION:
        raise LatticeVersionError(
            f"database is at lattice v{version}, code expects "
            f"v{LATTICE_VERSION}; run migrate_taint_lattice() first — stored "
            f"taint integers mean different tiers in the two numberings")


def _table_exists(conn, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def sink_report() -> str:
    """Human-readable policy dump. Printed at startup so the operator can
    see what the agent is and is not allowed to do with untrusted data."""
    lines = ["privileged sinks (max taint permitted):"]
    for sink in sorted(PRIVILEGED_SINKS):
        lines.append(f"  {sink:<16} <= {_SINK_CEILING[sink].name}")
    return "\n".join(lines)


def seed_operators(conn, identities: Iterable[str]) -> list[str]:
    """Register operator identities in Python AND in the database.

    Two stores have to agree for the allowlist to mean anything: the Python
    guard on `Declassification`, and the SQL trigger that the agent cannot
    reach around. This writes both from one call so they cannot drift.
    """
    import time
    stored = []
    for identity in identities:
        normalized = register_operator(identity)
        conn.execute(
            "INSERT INTO operator(identity, registered) VALUES(?, ?) "
            "ON CONFLICT(identity) DO NOTHING", (normalized, time.time()))
        stored.append(normalized)
    conn.commit()
    return stored


def write_declassification(conn, d: Declassification) -> int:
    """Insert a declassification, with the normalized identity alongside it.

    Going through here rather than writing the row by hand is what keeps
    `actor_identity` consistent with `_normalize_identity` — the SQL trigger
    checks that column, so a hand-written row with the wrong normalization is
    rejected rather than silently trusted.
    """
    cur = conn.execute(
        "INSERT INTO declassification"
        "(subject_id, from_taint, to_taint, actor, reason, at, actor_identity)"
        " VALUES(?,?,?,?,?,?,?)",
        (d.subject_id, int(d.from_taint), int(d.to_taint), d.actor,
         d.reason, d.at, _normalize_identity(d.actor)))
    conn.commit()
    return cur.lastrowid


def provenance_json(t: Tainted) -> str:
    return json.dumps({"taint": int(t.taint), "speaker": int(t.speaker),
                       "provenance": list(t.provenance)}, sort_keys=True)
