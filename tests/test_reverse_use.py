"""Reverse certificate use: explicit permission, inverse propagation, gates,
and reviewer-visible direction/range in signed proofs."""

import json
import tempfile
import threading
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from measureaccord import metrology
from measureaccord.api import Server
from measureaccord.metrology import PRECISION, Interval, Signal

EXAMPLE = json.loads(
    (Path(__file__).resolve().parents[1] / "examples" / "reverse.json").read_text(encoding="utf-8")
)

AT = "2026-06-02T00:00:00Z"
OBSERVED = "2026-06-01T08:00:00Z"
WINDOW = ("2026-01-01T00:00:00Z", "2027-01-01T00:00:00Z")


class ReverseHTTPFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "catalog.sqlite"
        self.server = Server(("127.0.0.1", 0), self.database)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.stop_server)

    def stop_server(self):
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join(timeout=3)
            self.server.server_close()

    def call(self, route, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(f"http://127.0.0.1:{self.server.server_port}/{route}", data, headers)
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def post(self, resource, body, expected=201):
        status, result = self.call(resource, body)
        self.assertEqual(status, expected, result)
        return result

    def preview(self, query):
        status, result = self.call("assessments/preview", query)
        self.assertEqual(status, 200, result)
        return result

    def base_world(self, reverse_field="reverse_allowed", reverse_value=True,
                   include_recognition=True, reverse_cert_id="CNEG",
                   scale="-2", offset="4", seg_min="0", seg_max="10",
                   cert_u="0", reading_value="2.00", reading_u="0.10",
                   instrument_a_range=("0", "100"), target_range=("0", "10"),
                   extra_certs=()):
        """Build the negative-scale reverse geometry used by the gate tests.

        CNEG is declared source=refL -> target=a with y = scale*x + offset.
        Reverse traversal starts from the reading on a and lands on refL,
        which is also the assessment target.
        """
        self.post("labs", {"id": "lab-a", "name": "Owner of probe side"})
        self.post("labs", {"id": "lab-b", "name": "Issuer of reverse cert"})
        self.post("instruments", {"id": "a", "lab": "lab-a", "unit": "m",
                                 "min": instrument_a_range[0], "max": instrument_a_range[1]})
        self.post("instruments", {"id": "refL", "lab": "lab-b", "unit": "m",
                                  "min": target_range[0], "max": target_range[1]})
        if include_recognition:
            self.post("recognitions", {"id": "ra-b", "acceptor": "lab-a", "issuer": "lab-b",
                                       "dimension": "length", "from": WINDOW[0], "until": WINDOW[1]})
        cert = {
            "id": reverse_cert_id, "source": "refL", "target": "a", "issuer": "lab-b",
            "input_unit": "m", "output_unit": "m", "min": seg_min, "max": seg_max,
            "scale": scale, "offset": offset, "standard_uncertainty": cert_u,
            "from": WINDOW[0], "until": WINDOW[1],
        }
        if reverse_field is not None:
            cert[reverse_field] = reverse_value
        self.post("certificates", cert)
        for extra in extra_certs:
            self.post("certificates", extra)
        self.post("readings", {"id": "r", "instrument": "a", "unit": "m",
                               "value": reading_value, "standard_uncertainty": reading_u,
                               "observed_at": OBSERVED})
        return {"reading": "r", "target": "refL", "acceptor": "lab-a", "at": AT}


class ReverseExampleProofTests(ReverseHTTPFixture):
    def setUp(self):
        super().setUp()
        for entry in EXAMPLE["records"]:
            self.post(entry["resource"], entry["body"])
        self.query = dict(EXAMPLE["query"])

    def test_both_directions_reach_reference_with_same_value_and_are_distinct(self):
        result = self.preview(self.query)
        self.assertEqual(result["status"], "MULTIPLE_PATHS")
        self.assertEqual([p["certificates"] for p in result["paths"]],
                         [["C-FWD"], ["C-REV"]])
        self.assertEqual([p["directions"] for p in result["paths"]],
                         [["forward"], ["reverse"]])
        self.assertEqual([p["direction"] for p in result["paths"]],
                         ["forward", "reverse"])
        self.assertEqual([p["reverse"] for p in result["paths"]], [False, True])
        # The terminal values coincide by construction.
        self.assertEqual([p["result"]["value"] for p in result["paths"]], ["293.15", "293.15"])

        forward, reverse = result["paths"]
        fstep = forward["steps"][0]
        rstep = reverse["steps"][0]

        self.assertEqual(fstep["direction"], "forward")
        self.assertFalse(fstep["reverse"])
        self.assertEqual(fstep["mode"], "forward")
        self.assertEqual((fstep["source"], fstep["target"]), ("probe", "reference"))
        self.assertEqual(fstep["range"]["canonical_min"], "250")
        self.assertEqual(fstep["range"]["canonical_max"], "370")
        self.assertEqual(fstep["range"]["unit"], "K")
        self.assertEqual(fstep["recognition_paths"], [["review-juniper"]])

        self.assertEqual(rstep["direction"], "reverse")
        self.assertTrue(rstep["reverse"])
        self.assertEqual(rstep["mode"], "reverse")
        # Traversal order is target-side entry -> source-side exit.
        self.assertEqual((rstep["source"], rstep["target"]), ("reference", "probe"))
        self.assertEqual(rstep["input"]["value"], "293.15")
        self.assertEqual(rstep["output"]["value"], "293.15")
        self.assertEqual(rstep["range"]["canonical_min"], "250")
        self.assertEqual(rstep["range"]["canonical_max"], "370")
        self.assertEqual(rstep["recognition_paths"], [["review-juniper"]])

        # Inverse propagation: u_x = sqrt(0.05^2 + 0.02^2) / |2|.
        with localcontext() as ctx:
            ctx.prec = PRECISION
            expected_u = ((Decimal("0.05") / Decimal("2")) ** 2
                          + (Decimal("0.02") / Decimal("2")) ** 2).sqrt()
            expected_low = Decimal("293.15") - expected_u
            expected_high = Decimal("293.15") + expected_u
        self.assertEqual(Decimal(rstep["output"]["standard_uncertainty"]), expected_u)
        self.assertEqual(Decimal(rstep["output"]["min"]), expected_low)
        self.assertEqual(Decimal(rstep["output"]["max"]), expected_high)

        # The two routes differ in uncertainty AND in the signed direction/range
        # evidence, so equal terminal values never collapse them.
        self.assertNotEqual(fstep["output"]["standard_uncertainty"],
                             rstep["output"]["standard_uncertainty"])

    def test_issued_proof_carries_direction_and_range_and_replays(self):
        status, proof = self.call("proofs", self.query)
        self.assertEqual(status, 201)
        preview = self.preview(self.query)
        self.assertEqual(proof["assessment"], preview)
        self.assertEqual(self.call("proofs", self.query), (201, proof))

        document = self.call(f"proofs/{proof['id']}")[1]
        self.assertEqual(document["id"], proof["id"])
        steps = [step for path in document["assessment"]["paths"] for step in path["steps"]]
        by_cert = {step["certificate"]: step for step in steps}
        self.assertEqual(by_cert["C-FWD"]["direction"], "forward")
        self.assertEqual(by_cert["C-REV"]["direction"], "reverse")
        self.assertEqual(by_cert["C-REV"]["range"]["canonical_min"], "250")
        self.assertEqual(by_cert["C-REV"]["range"]["canonical_max"], "370")
        self.assertEqual(by_cert["C-REV"]["calibration_range"],
                         by_cert["C-REV"]["range"])

        status, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertEqual(status, 200)
        self.assertTrue(verified["digest_matches"], verified)
        self.assertTrue(verified["replay_matches"], verified)
        self.assertTrue(verified["valid"], verified)

    def test_reverse_route_survives_database_reopen_and_cutoff(self):
        status, proof = self.call("proofs", self.query)
        self.assertEqual(status, 201)
        self.stop_server()
        self.server = Server(("127.0.0.1", 0), self.database)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self.stop_server)
        document = self.call(f"proofs/{proof['id']}")[1]
        directions = {s["certificate"]: s["direction"]
                      for p in document["assessment"]["paths"] for s in p["steps"]}
        self.assertEqual(directions, {"C-FWD": "forward", "C-REV": "reverse"})
        _, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertTrue(verified["valid"], verified)


class ReverseGateTests(ReverseHTTPFixture):
    def test_negative_scale_inverse_restores_value_and_both_endpoints_fit(self):
        query = self.base_world()
        result = self.preview(query)
        self.assertEqual(result["status"], "UNIQUE_PATH", result)
        path = result["paths"][0]
        self.assertEqual(path["certificates"], ["CNEG"])
        self.assertEqual(path["directions"], ["reverse"])
        step = path["steps"][0]
        self.assertEqual(step["direction"], "reverse")
        # x = (2.00 - 4) / (-2) = 1.00 ; negative scale flips the axis.
        self.assertEqual(Decimal(path["result"]["value"]), Decimal("1"))
        # u_x = 0.10 / |-2| = 0.05; envelope [0.95, 1.05].
        self.assertEqual(Decimal(path["result"]["standard_uncertainty"]), Decimal("0.05"))
        self.assertEqual(Decimal(path["result"]["min"]), Decimal("0.95"))
        self.assertEqual(Decimal(path["result"]["max"]), Decimal("1.05"))
        self.assertEqual(step["range"]["canonical_min"], "0")
        self.assertEqual(step["range"]["canonical_max"], "10")

    def test_negative_scale_endpoint_crossing_segment_is_eliminated(self):
        # x0 = (3.82-4)/-2 = 0.09, u_x = 0.10 -> inverse envelope [-0.01, 0.19]
        # crosses the original segment low edge 0 (negative scale swaps ends).
        query = self.base_world(reading_value="3.82", reading_u="0.20")
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertEqual(result["reason"], "no_admissible_path")
        self.assertEqual(len(result["paths"]), 0)
        self.assertEqual(len(result["rejections"]), 1)
        rejection = result["rejections"][0]
        self.assertEqual(rejection["certificate"], "CNEG")
        self.assertEqual(rejection["reason"], "certificate_range_exceeded")
        self.assertEqual(rejection["direction"], "reverse")
        self.assertEqual(rejection["range"]["canonical_min"], "0")
        self.assertEqual(rejection["range"]["canonical_max"], "10")
        self.assertEqual(Decimal(rejection["envelope"]["min"]), Decimal("-0.01"))
        self.assertEqual(Decimal(rejection["envelope"]["max"]), Decimal("0.19"))

        # A signed negative decision records the reverse elimination and replays.
        status, proof = self.call("proofs", query)
        self.assertEqual(status, 201)
        self.assertEqual(proof["assessment"], result)
        _, verified = self.call(f"proofs/{proof['id']}/verify")
        self.assertTrue(verified["replay_matches"], verified)
        self.assertTrue(verified["valid"], verified)

    def test_closed_edge_at_segment_boundary_is_admitted(self):
        # x0 = 0.10, u_x = 0.10 -> envelope [0.00, 0.20]; closed edge at 0.
        query = self.base_world(reading_value="3.80", reading_u="0.20")
        result = self.preview(query)
        self.assertEqual(result["status"], "UNIQUE_PATH", result)
        envelope = result["paths"][0]["result"]
        self.assertEqual(Decimal(envelope["min"]), Decimal("0.00"))
        self.assertEqual(Decimal(envelope["max"]), Decimal("0.20"))

    def test_inverse_envelope_exceeding_landed_instrument_range_rejected(self):
        # Segment [0,10] admits the inverse envelope, but refL instrument
        # range [0,0.5] does not.
        query = self.base_world(target_range=("0", "0.5"))
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        rejection = result["rejections"][0]
        self.assertEqual(rejection["reason"], "destination_range_exceeded")
        self.assertEqual(rejection["direction"], "reverse")

    def test_certificate_without_permission_is_not_traversed_backwards(self):
        query = self.base_world(reverse_field=None)
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertEqual(result["reason"], "no_admissible_path")
        self.assertEqual(result["rejections"], [])

    def test_alias_permission_spelling_is_honoured(self):
        query = self.base_world(reverse_field="reverse", reverse_value=True,
                                reverse_cert_id="CALIAS")
        result = self.preview(query)
        self.assertEqual(result["status"], "UNIQUE_PATH", result)
        self.assertEqual(result["paths"][0]["certificates"], ["CALIAS"])
        self.assertEqual(result["paths"][0]["directions"], ["reverse"])

    def test_camel_case_permission_spelling_is_honoured(self):
        query = self.base_world(reverse_field="reverseUse", reverse_value=True,
                                reverse_cert_id="CCAMEL")
        result = self.preview(query)
        self.assertEqual(result["status"], "UNIQUE_PATH", result)
        self.assertEqual(result["paths"][0]["certificates"], ["CCAMEL"])
        stored = self.call("certificates/CCAMEL")[1]
        self.assertIs(stored["reverse_allowed"], True)

    def test_false_permission_denies_reverse(self):
        query = self.base_world(reverse_field="reverse_allowed", reverse_value=False)
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertEqual(result["rejections"], [])

    def test_revocation_still_applies_to_reverse_traversal(self):
        query = self.base_world()
        self.post("revocations", {"id": "rev-cneg", "target_kind": "certificates",
                                  "target": "CNEG", "effective_at": "2026-06-01T00:00:00Z",
                                  "reason": "Reverse grant withdrawn."})
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        self.assertEqual(result["rejections"][0], {
            "prefix": [], "certificate": "CNEG", "reason": "certificate_revoked",
            "revocations": ["rev-cneg"], "direction": "reverse",
        })

    def test_issuer_recognition_still_required_for_reverse(self):
        query = self.base_world(include_recognition=False)
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        rejection = result["rejections"][0]
        self.assertEqual(rejection["reason"], "issuer_not_recognized")
        self.assertEqual(rejection["direction"], "reverse")

    def test_certificate_validity_still_applies_to_reverse(self):
        query = self.base_world()
        query["at"] = "2027-01-01T00:00:00Z"
        result = self.preview(query)
        self.assertEqual(result["status"], "NO_EVIDENCE")
        rejection = result["rejections"][0]
        self.assertEqual(rejection["reason"], "certificate_outside_validity")
        self.assertEqual(rejection["direction"], "reverse")

    def test_conflicting_permission_fields_rejected(self):
        # Build the world first, then post a conflicting certificate variant.
        self.base_world()
        bad = {
            "id": "CBAD", "source": "refL", "target": "a", "issuer": "lab-b",
            "input_unit": "m", "output_unit": "m", "min": "0", "max": "10",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "reverse_allowed": True, "reverse": False,
            "from": WINDOW[0], "until": WINDOW[1],
        }
        self.post("certificates", bad, expected=400)

    def test_unknown_certificate_field_still_rejected(self):
        self.base_world()
        bad = {
            "id": "CUNKNOWN", "source": "refL", "target": "a", "issuer": "lab-b",
            "input_unit": "m", "output_unit": "m", "min": "0", "max": "10",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "warranty_years": 3,
            "from": WINDOW[0], "until": WINDOW[1],
        }
        self.post("certificates", bad, expected=400)

    def test_unparseable_reverse_permission_rejected(self):
        self.base_world()
        bad = {
            "id": "CBADVAL", "source": "refL", "target": "a", "issuer": "lab-b",
            "input_unit": "m", "output_unit": "m", "min": "0", "max": "10",
            "scale": "1", "offset": "0", "standard_uncertainty": "0",
            "reverse_allowed": "maybe",
            "from": WINDOW[0], "until": WINDOW[1],
        }
        self.post("certificates", bad, expected=400)


class InverseMetrologyTests(unittest.TestCase):
    def test_inverse_restores_offset_scale_and_propagates_both_items(self):
        cert = {"scale": "2", "offset": "-293.15", "standard_uncertainty": "0.02",
                "output_unit": "K"}
        out = metrology.apply_certificate_reverse(Signal(Decimal("293.15"), Decimal("0.05")), cert)
        self.assertEqual(out.value, Decimal("293.15"))
        with localcontext() as ctx:
            ctx.prec = PRECISION
            expected = ((Decimal("0.05") / 2) ** 2 + (Decimal("0.02") / 2) ** 2).sqrt()
        self.assertEqual(out.standard, expected)

    def test_negative_scale_inverse_value_and_uncertainty(self):
        cert = {"scale": "-2", "offset": "4", "standard_uncertainty": "0",
                "output_unit": "m"}
        out = metrology.apply_certificate_reverse(Signal(Decimal("2.00"), Decimal("0.10")), cert)
        self.assertEqual(out.value, Decimal("1"))
        self.assertEqual(out.standard, Decimal("0.05"))
        self.assertEqual(out.envelope, Interval(Decimal("0.95"), Decimal("1.05")))

    def test_inverse_interval_reorders_endpoints_for_negative_scale(self):
        cert = {"scale": "-2", "offset": "4", "standard_uncertainty": "0",
                "output_unit": "m"}
        mapped = metrology.inverse_interval(Interval(Decimal("1.9"), Decimal("2.1")), cert)
        self.assertEqual(mapped, Interval(Decimal("0.95"), Decimal("1.05")))

    def test_positive_scale_inverse_interval_preserves_order(self):
        cert = {"scale": "1", "offset": "0", "standard_uncertainty": "0",
                "output_unit": "K"}
        mapped = metrology.inverse_interval(
            Interval(Decimal("293.10"), Decimal("293.20")), cert)
        self.assertEqual(mapped, Interval(Decimal("293.10"), Decimal("293.20")))

    def test_positive_scale_with_offset_maps_both_ends(self):
        cert = {"scale": "2", "offset": "-293.15", "standard_uncertainty": "0",
                "output_unit": "K"}
        mapped = metrology.inverse_interval(
            Interval(Decimal("293.10"), Decimal("293.20")), cert)
        # x = (y + 293.15) / 2: low end -> 293.125, high end -> 293.175.
        self.assertEqual(mapped, Interval(Decimal("293.125"), Decimal("293.175")))

    def test_forward_transform_unchanged_for_negative_scale(self):
        cert = {"scale": "-1", "offset": "0.03", "standard_uncertainty": "40",
                "output_unit": "um"}
        out = metrology.apply_certificate(Signal(Decimal("0.015"), Decimal("0.00003")), cert)
        self.assertEqual(out.value, Decimal("0.015"))
        self.assertEqual(out.standard, Decimal("0.000050"))


if __name__ == "__main__":
    unittest.main()
