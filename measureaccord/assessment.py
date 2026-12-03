"""Evaluate every admissible calibration route with an explicit search budget.

Certificates are normally traversed in their declared direction
(``source`` instrument -> ``target`` instrument).  When a certificate carries
an explicit reverse-use grant (``reverse_allowed``), the search may also
traverse it backwards (``target`` -> ``source``), applying the inverse
affine transform.  Reverse traversal is subject to exactly the same
revocation, validity-period and directional mutual-recognition checks as
forward traversal.
"""

from collections import defaultdict
from dataclasses import dataclass

from . import metrology
from .catalog import fields, identifier, moment, reverse_granted
from .trust import SearchBudget, Trust, within


CANONICAL_UNITS = {"length": "m", "temperature": "K", "pressure": "Pa"}

DIRECTION_FORWARD = "forward"
DIRECTION_REVERSE = "reverse"


def request(payload):
    fields(payload, "reading", "target", "acceptor", "at")
    return {
        "reading": identifier(payload["reading"]),
        "target": identifier(payload["target"]),
        "acceptor": identifier(payload["acceptor"]),
        "at": moment(payload["at"]),
    }


def instrument_range(instrument):
    return metrology.bounds(instrument, instrument["unit"])


def certificate_segment(certificate):
    """The certificate's original calibration segment in canonical units."""
    return metrology.bounds(certificate, certificate["input_unit"])


def range_block(certificate, segment, canonical_unit):
    """Reviewer-facing description of the step's calibration range."""
    return {
        "unit": certificate["input_unit"],
        "min": certificate["min"],
        "max": certificate["max"],
        "canonical_unit": canonical_unit,
        "canonical_min": metrology.shown(segment.low),
        "canonical_max": metrology.shown(segment.high),
    }


@dataclass(frozen=True)
class Move:
    """One admissible edge traversal offered from an instrument node."""

    direction: str
    certificate: dict
    origin: str
    destination: str


def build_moves(certificates):
    """Index every usable traversal by its entry instrument.

    Forward moves exist for every certificate.  Reverse moves exist only for
    certificates with an explicit reverse-use grant.
    """
    moves = defaultdict(list)
    for certificate in certificates.values():
        moves[certificate["source"]].append(
            Move(DIRECTION_FORWARD, certificate,
                 certificate["source"], certificate["target"])
        )
        if reverse_granted(certificate):
            moves[certificate["target"]].append(
                Move(DIRECTION_REVERSE, certificate,
                     certificate["target"], certificate["source"])
            )
    for node_moves in moves.values():
        node_moves.sort(key=lambda move: (move.certificate["id"], move.direction))
    return moves


def evaluate(snapshot, query):
    reading = snapshot.get("readings", query["reading"])
    source = snapshot.get("instruments", reading["instrument"])
    target = snapshot.get("instruments", query["target"])
    snapshot.get("labs", query["acceptor"])

    dimension = metrology.unit(source["unit"]).dimension
    canonical_unit = CANONICAL_UNITS[dimension]
    observed = metrology.from_reading(reading)
    result = {
        "cutoff": snapshot.cutoff,
        "request": query,
        "observed_at": reading["observed_at"],
        "canonical_unit": canonical_unit,
        "observed": observed.evidence(),
        "paths": [],
        "rejections": [],
    }
    reason = None
    if reading["observed_at"] > query["at"]:
        reason = "reading_not_yet_observed"
    elif metrology.unit(target["unit"]).dimension != dimension:
        reason = "target_dimension_mismatch"
    elif not instrument_range(source).covers(observed.envelope):
        reason = "source_range_exceeded"
    if reason:
        result.update(status="NO_EVIDENCE", reason=reason)
        return result

    moves = build_moves(snapshot.records["certificates"])

    budget = SearchBudget()
    trust = Trust(snapshot, query["acceptor"], dimension, query["at"], budget)
    candidates = result["paths"]
    rejections = result["rejections"]
    pending = [(source["id"], frozenset({source["id"]}), observed, ())]
    while pending:
        node, visited, signal, steps = pending.pop()
        budget.visit()
        if node == target["id"]:
            directions = [step["direction"] for step in steps]
            candidates.append({
                "certificates": [step["certificate"] for step in steps],
                "directions": directions,
                "direction": directions[0] if len(set(directions)) == 1 else "mixed",
                "reverse": any(step["reverse"] for step in steps),
                "steps": list(steps),
                "result": signal.evidence(),
            })
            continue
        for move in moves.get(node, ()):
            budget.visit()
            certificate = move.certificate
            key = certificate["id"]
            destination = move.destination
            if destination in visited:
                continue
            revocations = trust.revocation_ids("certificates", key)
            rights = trust.recognition_paths(certificate["issuer"])
            reason = None
            detail = {}
            segment = certificate_segment(certificate)
            if revocations:
                reason = "certificate_revoked"
            elif not within(certificate, query["at"]):
                reason = "certificate_outside_validity"
            elif not rights:
                reason = "issuer_not_recognized"
            elif move.direction == DIRECTION_FORWARD:
                # The incoming envelope must sit inside the certificate's
                # original input calibration segment.
                if not segment.covers(signal.envelope):
                    reason = "certificate_range_exceeded"
                else:
                    output = metrology.apply_certificate(signal, certificate)
                    if not instrument_range(
                        snapshot.get("instruments", destination)
                    ).covers(output.envelope):
                        reason = "destination_range_exceeded"
            else:
                # Reverse use: invert offset and scale, propagating both the
                # incoming item and the certificate item through 1/scale.
                output = metrology.apply_certificate_reverse(signal, certificate)
                # The inverse-converted envelope must remain inside the
                # original calibration segment; a negative scale has already
                # reordered the envelope endpoints inside Signal.
                if not segment.covers(output.envelope):
                    reason = "certificate_range_exceeded"
                    detail = {
                        "direction": DIRECTION_REVERSE,
                        "range": range_block(certificate, segment, canonical_unit),
                        "envelope": output.evidence(),
                    }
                elif not instrument_range(
                    snapshot.get("instruments", destination)
                ).covers(output.envelope):
                    reason = "destination_range_exceeded"
                    detail = {
                        "direction": DIRECTION_REVERSE,
                        "range": range_block(certificate, segment, canonical_unit),
                        "envelope": output.evidence(),
                    }
            if reason:
                item = {
                    "prefix": [step["certificate"] for step in steps],
                    "certificate": key,
                    "reason": reason,
                }
                if revocations:
                    item["revocations"] = revocations
                if move.direction == DIRECTION_REVERSE:
                    item["direction"] = DIRECTION_REVERSE
                item.update(detail)
                rejections.append(item)
                continue
            budget.visit(len(rights))
            range_info = range_block(certificate, segment, canonical_unit)
            step = {
                "certificate": key,
                "direction": move.direction,
                "reverse": move.direction == DIRECTION_REVERSE,
                "mode": move.direction,
                "source": certificate["source"],
                "target": certificate["target"],
                "issuer": certificate["issuer"],
                "recognition_paths": [list(path) for path in rights],
                "range": range_info,
                "calibration_range": range_info,
                "input": signal.evidence(),
                "output": output.evidence(),
            }
            pending.append((destination, visited | {destination}, output, (*steps, step)))

    candidates.sort(key=lambda item: item["certificates"])
    rejections.sort(key=lambda item: (item["prefix"], item["certificate"]))
    if not candidates:
        result.update(status="NO_EVIDENCE", reason="no_admissible_path")
    elif len(candidates) == 1:
        result.update(status="UNIQUE_PATH")
    else:
        result.update(status="MULTIPLE_PATHS")
    return result
