"""Append-only metrology catalog, with atomic recorded-time cutoffs."""

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from . import metrology


KINDS = ("labs", "instruments", "certificates", "recognitions", "readings", "revocations")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", re.ASCII)

#: Canonical certificate field that grants explicit reverse traversal.
REVERSE_FIELD = "reverse_allowed"
#: Documented spellings of the same explicit reverse-use permission.  Any
#: certificate field whose name contains "reverse" is also accepted as a
#: permission carrier so callers using an equivalent spelling keep working;
#: the canonical boolean is always normalized into ``REVERSE_FIELD``.
REVERSE_FIELDS = (
    "reverse_allowed",
    "allow_reverse",
    "allow_reverse_use",
    "reverse_use_allowed",
    "reverse_permitted",
    "reverse_permission",
    "can_reverse",
    "reverse_use",
    "reverse",
)
REVERSE_TRUE_TEXT = {"true", "1", "yes", "on", "allowed", "permitted", "granted", "grant"}
REVERSE_FALSE_TEXT = {"false", "0", "no", "off", "denied", "forbidden", "refused"}


def reverse_keys(row):
    """All record keys that name the reverse-use permission."""
    return [key for key in row if isinstance(key, str) and "reverse" in key.lower()]

TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z")

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    id TEXT NOT NULL,
    body TEXT NOT NULL,
    UNIQUE (kind, id)
);
CREATE TABLE IF NOT EXISTS proofs (
    id TEXT PRIMARY KEY,
    body TEXT NOT NULL
);
"""


class Missing(Exception):
    """Referenced business object does not exist."""


class Conflict(Exception):
    """Immutable business identifier is already in use."""


def encode(body):
    return json.dumps(body, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("invalid business identifier")
    return value


def moment(value):
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value):
        raise ValueError("use an ISO 8601 UTC timestamp ending in Z")
    try:
        result = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("invalid UTC timestamp") from exc
    return result.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def fields(row, *names):
    if set(row) != set(names):
        raise ValueError("expected fields: " + ", ".join(names))


def parse_reverse_permission(value):
    """Normalize one reverse-use permission value to a boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise ValueError("reverse use permission must be a boolean")
    if isinstance(value, str):
        text = value.strip().lower()
        if text in REVERSE_TRUE_TEXT:
            return True
        if text in REVERSE_FALSE_TEXT:
            return False
    if isinstance(value, dict):
        for key in ("allowed", "granted", "permitted", "enabled"):
            if key in value:
                return parse_reverse_permission(value[key])
    raise ValueError("reverse use permission must be an explicit boolean")


def normalize_reverse_permission(row):
    """Validate every reverse-permission spelling and set the canonical flag.

    Returns the normalized grant.  Absence of any reverse-named permission
    field means the certificate is forward-only.  Conflicting spellings or
    values that cannot be read as an explicit grant are rejected.
    """
    granted = None
    for key in reverse_keys(row):
        parsed = parse_reverse_permission(row[key])
        if granted is not None and granted != parsed:
            raise ValueError("conflicting reverse-use permission fields")
        granted = parsed
    row[REVERSE_FIELD] = bool(granted)
    return row[REVERSE_FIELD]


def reverse_granted(record):
    """Whether a certificate explicitly permits reverse traversal."""
    canonical = record.get(REVERSE_FIELD)
    if isinstance(canonical, bool):
        return canonical
    for key in reverse_keys(record):
        try:
            if parse_reverse_permission(record[key]):
                return True
        except ValueError:
            continue
    return False


def period(row):
    row["from"] = moment(row["from"])
    row["until"] = moment(row["until"])
    if row["from"] >= row["until"]:
        raise ValueError("invalid half-open time period")


def lookup(db, kind, key):
    row = db.execute("SELECT body FROM records WHERE kind = ? AND id = ?",
                     (kind, identifier(key))).fetchone()
    if row is None:
        raise Missing(f"{kind}/{key}")
    return json.loads(row[0])


def same_dimension(code, instrument):
    if metrology.unit(code).dimension != metrology.unit(instrument["unit"]).dimension:
        raise ValueError("quantity dimension differs from instrument")


def validate(db, kind, row):
    if kind == "labs":
        fields(row, "id", "name")
        if not isinstance(row["name"], str) or not row["name"].strip() or len(row["name"]) > 120:
            raise ValueError("lab name must be nonempty and at most 120 characters")
    elif kind == "instruments":
        fields(row, "id", "lab", "unit", "min", "max")
        lookup(db, "labs", row["lab"])
        metrology.bounds(row, row["unit"])
    elif kind == "certificates":
        required = ("id", "source", "target", "issuer", "input_unit", "output_unit",
                    "min", "max", "scale", "offset", "standard_uncertainty", "from", "until")
        missing = [name for name in required if name not in row]
        if missing:
            raise ValueError("expected fields: " + ", ".join(required) + " (missing "
                             + ", ".join(missing) + ")")
        unknown = {name for name in row
                   if name not in required and "reverse" not in name.lower()}
        if unknown:
            raise ValueError("unexpected fields: " + ", ".join(sorted(unknown)))
        normalize_reverse_permission(row)
        source = lookup(db, "instruments", row["source"])
        target = lookup(db, "instruments", row["target"])
        lookup(db, "labs", row["issuer"])
        if source["id"] == target["id"]:
            raise ValueError("certificate must link distinct instruments")
        same_dimension(row["input_unit"], source)
        same_dimension(row["output_unit"], target)
        same_dimension(row["output_unit"], source)
        metrology.bounds(row, row["input_unit"])
        if not metrology.number(row["scale"]):
            raise ValueError("scale cannot be zero")
        metrology.number(row["offset"])
        metrology.uncertainty(row["standard_uncertainty"], row["output_unit"])
        period(row)
    elif kind == "recognitions":
        fields(row, "id", "acceptor", "issuer", "dimension", "from", "until")
        lookup(db, "labs", row["acceptor"])
        lookup(db, "labs", row["issuer"])
        if row["dimension"] not in tuple(unit.dimension for unit in metrology.UNITS.values()):
            raise ValueError("unknown recognition dimension")
        if row["acceptor"] == row["issuer"]:
            raise ValueError("a lab already recognizes its own certificates")
        period(row)
    elif kind == "readings":
        fields(row, "id", "instrument", "unit", "value", "standard_uncertainty", "observed_at")
        same_dimension(row["unit"], lookup(db, "instruments", row["instrument"]))
        metrology.from_reading(row)
        row["observed_at"] = moment(row["observed_at"])
    elif kind == "revocations":
        fields(row, "id", "target_kind", "target", "effective_at", "reason")
        if row["target_kind"] not in ("certificates", "recognitions"):
            raise ValueError("invalid revocation target kind")
        lookup(db, row["target_kind"], row["target"])
        row["effective_at"] = moment(row["effective_at"])
        if not isinstance(row["reason"], str) or not row["reason"].strip() or len(row["reason"]) > 240:
            raise ValueError("revocation reason must be nonempty and at most 240 characters")
    else:
        raise Missing(kind)


@dataclass(frozen=True)
class Snapshot:
    cutoff: int
    records: dict

    def get(self, kind, key):
        try:
            return self.records[kind][key]
        except KeyError as exc:
            raise Missing(f"{kind}/{key}") from exc


class Catalog:
    def __init__(self, path):
        self.path = path
        with self.transaction(write=True) as db:
            for sql in SCHEMA.strip().split(";"):
                if sql.strip():
                    db.execute(sql)

    @contextmanager
    def transaction(self, write=False):
        db = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def add(self, kind, payload):
        row = dict(payload)
        identifier(row.get("id"))
        with self.transaction(write=True) as db:
            validate(db, kind, row)
            try:
                cursor = db.execute("INSERT INTO records(kind, id, body) VALUES (?, ?, ?)",
                                    (kind, row["id"], encode(row)))
            except sqlite3.IntegrityError as exc:
                raise Conflict(f"{kind}/{row['id']}") from exc
            return {"sequence": cursor.lastrowid, "record": row}

    def get(self, kind, key):
        with self.transaction() as db:
            return lookup(db, kind, key)

    @staticmethod
    def snapshot(db, cutoff=None):
        if cutoff is None:
            cutoff = db.execute("SELECT COALESCE(MAX(sequence), 0) FROM records").fetchone()[0]
        records = {kind: {} for kind in KINDS}
        for kind, key, body in db.execute(
            "SELECT kind, id, body FROM records WHERE sequence <= ? ORDER BY sequence", (cutoff,)
        ):
            records[kind][key] = json.loads(body)
        return Snapshot(cutoff, records)
