import math
import unittest
from unittest.mock import patch

from valhalla_server.fate_quad_fusion import COUPLING_FLOOR, coupling, fuse


def container(vector, x, activation=1.):
    return {"patch": vector, "center": [x, 0.], "spread": .1, "amplitude": 1., "activation": activation}


class QuadFusionTests(unittest.TestCase):
    def test_one_score_accepts_near_or_high_interference_at_distance(self):
        origin = container([1., 0.], 0.)
        other = [0.8, 0.6]
        near = coupling(origin, container(other, .1))
        far = coupling(origin, container(other, 20.))
        distant_independent = coupling(origin, container([0., 1.], 20.))
        self.assertGreater(near["coupling"], far["coupling"])
        self.assertGreater(far["coupling"], COUPLING_FLOOR)
        self.assertAlmostEqual(far["signed_interference"], near["signed_interference"])
        self.assertLess(far["proximity"], 1e-6)
        self.assertLess(distant_independent["coupling"], COUPLING_FLOOR)

    def test_destructive_interference_stays_signed_and_complement_is_geometric(self):
        a = container([1., 0.], 0.)
        b = container([-0.8, 0.6], 10.)
        metrics = coupling(a, b)
        self.assertLess(metrics["signed_interference"], 0.)
        self.assertAlmostEqual(metrics["complementarity"], math.sqrt(1 - .8 ** 2))
        self.assertGreater(metrics["coupling"], COUPLING_FLOOR)

    def test_second_pass_requires_both_containers_instead_of_a_quote(self):
        corpus = ["First value equals two.", "Second value equals three."]
        group = {"containers": [{"signal_id": "a", "source_indices": [0]},
                                {"signal_id": "b", "source_indices": [1]}], "selected_signals": ["a", "b"]}

        def native(text):
            return {"features": ["fate_ingress_quad_cycle"],
                    "rows": [{"answer": text, "fog_decision": {"decision": "emit"}}]}

        with patch("valhalla_server.fate_quad_fusion.select_group", return_value=group):
            joined = lambda lines: native("Together they equal five." if len(lines) == 2 else lines[0])
            self.assertEqual(fuse({}, {}, corpus, joined)["answer"], "Together they equal five.")
            self.assertNotIn("answer", fuse({}, {}, corpus, lambda _: native(corpus[0])))
            self.assertNotIn("answer", fuse({}, {}, corpus, lambda _: native("Together they equal five.")))
            corpus.append("Third value is unrelated.")
            group["containers"].append({"signal_id": "c", "source_indices": [2]})
            group["selected_signals"].append("c")
            with patch("valhalla_server.fate_quad_fusion.select_group", return_value=group.copy()):
                def uses_pair(lines):
                    return native("Together they equal five." if set(corpus[:2]) <= set(lines) else lines[0])

                result = fuse({}, {}, corpus, uses_pair)
                self.assertEqual(result["final_signals"], ["a", "b"])
