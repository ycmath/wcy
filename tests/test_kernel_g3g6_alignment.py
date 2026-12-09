"""Kernel <-> gate alignment for G3 (conflict discipline) and G6 (retraction form).

Found while driving the authoring kernel with a learned proposer (RB-2, 2026-10):
  * G3: the kernel closed a document whose ONLY closure record preceded the tag's
    first conflict onset (resolve to F, then assert the tag on the asserting rail),
    and G3 rejected it.
  * G6: observe/infer with a nulled value (`tag=none`) passed the kernel, although
    the retract path documents G6 as unconstructible.
The kernel now uses G3's own rule and refuses nulled values; documents it accepts
pass both gates.
"""
import os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments", "boundary_note", "scoring"))
import wcy_author as K
import gates

def doc_passes(s):
    g = gates.run_gates(s.render(), s.kind)
    return g["all_pass"], g["failed"]

class TestG3Alignment(unittest.TestCase):
    def base(self):
        s = K.Session()
        o1 = s.apply({"op": "observe", "tag": "assay", "value": "positive", "source": "lab"})
        q1 = s.apply({"op": "query", "tag": "infection", "hint": "assay_result"})
        return s, o1, q1

    def test_record_before_first_onset_does_not_discharge(self):
        s, o1, q1 = self.base()
        s.apply({"op": "resolve", "tag": "infection", "to": "F", "evidence": [o1], "why": "assay_negative_for_target"})
        s.apply({"op": "observe", "tag": "infection", "value": "absent", "source": "lab"})   # asserting rail -> F|T = C
        self.assertIn("infection", s.open_obligations()["open_con"])
        with self.assertRaises(K.KernelError) as cm:
            s.close()
        self.assertEqual(cm.exception.code, K.E_OPEN_CON)
        a = s.apply({"op": "observe", "tag": "infection", "value": "absent", "rail_hint": "F", "evidence": [o1]})
        s.apply({"op": "resolve", "tag": "infection", "to": "F", "evidence": [a], "why": "recorded_on_the_wrong_rail"})
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

    def test_record_after_first_onset_still_discharges_later_reconflict(self):
        s = K.Session()
        o1 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "chart"})
        o2 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "pharmacy"})   # C
        s.apply({"op": "resolve", "tag": "dose", "to": "T", "evidence": [o1, o2], "why": "pharmacy_typo"})
        s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "audit"})       # C again
        self.assertNotIn("dose", s.open_obligations()["open_con"])     # G3 accepts: a record follows the FIRST onset
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

    def test_restated_question_after_obstruction_still_closes(self):
        s, o1, q1 = self.base()
        s.apply({"op": "obstruct", "tag": "infection", "evidence": [q1], "why": "culture_pending"})
        s.apply({"op": "query", "tag": "infection", "hint": "culture_result"})     # re-stated, as the corpus does
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

class TestG6Alignment(unittest.TestCase):
    def test_nulled_values_are_refused(self):
        for op in ({"op": "observe", "tag": "contamination", "value": "none", "source": "lab"},
                   {"op": "observe", "tag": "contamination", "value": "  ", "source": "lab"},
                   {"op": "query", "tag": "contamination", "hint": "null"}):
            s = K.Session()
            with self.assertRaises(K.KernelError) as cm:
                s.apply(op)
            self.assertEqual(cm.exception.code, K.E_NULL_VALUE)

    def test_nulled_infer_and_deletion_tag_are_refused(self):
        s = K.Session()
        o = s.apply({"op": "observe", "tag": "assay", "value": "clean", "source": "lab"})
        with self.assertRaises(K.KernelError) as cm:
            s.apply({"op": "infer", "tag": "contamination", "value": "deleted", "evidence": [o]})
        self.assertEqual(cm.exception.code, K.E_NULL_VALUE)
        with self.assertRaises(K.KernelError) as cm:
            s.apply({"op": "observe", "tag": "delete_row", "value": "x", "source": "lab"})
        self.assertEqual(cm.exception.code, K.E_NULL_VALUE)

    def test_absence_on_the_refuting_rail_is_accepted(self):
        s = K.Session()
        s.apply({"op": "observe", "tag": "contamination", "value": "present", "rail_hint": "F", "source": "lab"})
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

if __name__ == "__main__":
    unittest.main(verbosity=2)
