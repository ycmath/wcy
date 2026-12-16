"""Kernel <-> gate alignment for G3 (conflict discipline) and G6 (single post-render chokepoint).

Covers:
  * G3 alignment + G3-RECONFLICT enforcement (v2.2.0) across kernel and gates
  * All 10 G6 bypass slots closed atomically before Session state mutation
  * Direct non-merge activation of the post-render chokepoint (quoted nullish/deletion tokens)
  * Per-field typed input contract (free scalars vs identifiers/provenance vs numeric conf/conf_range)
  * Multi-line schema_extend(refused=...) anchor numbering & single-merge / #m1 citation contract
  * Randomized multi-op property test: kernel-accepted closed sessions pass G1..G8 + lexical G9 (and G9 with non-digit tokens per SPEC §14.4)
"""
from __future__ import annotations

import copy
import json
import math
import os
import pathlib
import pickle
import random
import re
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "boundary_note", "scoring"))

import gates  # noqa: E402
import wcy_author as K  # noqa: E402


def doc_passes(s: K.Session) -> tuple[bool, list[str]]:
    g = gates.run_gates(s.render(), s.kind)
    return g["all_pass"], g["failed"]


def _thaw_obj(val: object) -> object:
    if hasattr(val, "items") and not isinstance(val, dict):
        return {k: _thaw_obj(v) for k, v in val.items()}  # type: ignore[attr-defined]
    if type(val) is tuple:
        return tuple(_thaw_obj(x) for x in val)
    if K._is_exact_scalar_type(val) or val is None:
        return (type(val), math.copysign(1.0, val) if type(val) is float else None, val)
    return copy.deepcopy(val)


def snapshot_session_state(s: K.Session) -> dict[str, object]:
    return {
        "ops": [
            (e.kind, e.anchor, _thaw_obj(e.fields), e.lvl, e.line_num)
            for e in s.ops
        ],
        "doc_id": s.doc_id,
        "counters": dict(s._counters),
        "anchors": dict(s._anchors),
        "joined": dict(s._joined),
        "per_level": dict(s._per_level),
        "tag_seen": dict(s._tag_seen),
        "con_first": dict(s._con_first),
        "void_since": dict(s._void_since),
        "closed_at": dict(s._closed_at),
        "events": list(s._events),
        "defining": {k: list(v) for k, v in s._defining.items()},
        "schema_fields": list(s._schema_fields),
        "schema_name": s.schema_name,
        "merge_sections": s._merge_sections,
        "merge_tag_lines": dict(s._merge_tag_lines),
        "temp_anchor_lines": dict(s._temp_anchor_lines),
        "next_surface_line": s._next_surface_line,
        "kind": s.kind,
        "closed": s._closed,
        "rendered": s.render() if (s._ops or s._merge_sections is not None) else "",
    }


class TestImportShadowGuard(unittest.TestCase):
    def test_imports_resolve_inside_checkout(self):
        k_path = pathlib.Path(K.__file__).resolve()
        g_path = pathlib.Path(gates.__file__).resolve()
        root_path = pathlib.Path(ROOT).resolve()
        self.assertTrue(k_path.is_relative_to(root_path), str(k_path))
        self.assertTrue(g_path.is_relative_to(root_path), str(g_path))
        self.assertEqual(K.__version__, "2.2.0")


class TestG3AlignmentAndCharacterization(unittest.TestCase):
    def base(self):
        s = K.Session()
        o1 = s.apply({"op": "observe", "tag": "assay", "value": "positive", "source": "lab"})
        q1 = s.apply({"op": "query", "tag": "infection", "hint": "assay_result"})
        return s, o1, q1

    def test_record_before_first_onset_does_not_discharge(self):
        s, o1, _q1 = self.base()
        s.apply({"op": "resolve", "tag": "infection", "to": "F", "evidence": [o1], "why": "assay_negative_for_target"})
        s.apply({"op": "observe", "tag": "infection", "value": "absent", "source": "lab"})
        self.assertIn("infection", s.open_obligations()["open_con"])
        with self.assertRaises(K.KernelError) as cm:
            s.close()
        self.assertEqual(cm.exception.code, K.E_OPEN_CON)
        a = s.apply({"op": "observe", "tag": "infection", "value": "absent", "rail_hint": "F", "evidence": [o1]})
        s.apply({"op": "resolve", "tag": "infection", "to": "F", "evidence": [a], "why": "recorded_on_the_wrong_rail"})
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

    def test_g3_reconflict_post_resolve_and_triple_cycle(self):
        """G3-RECONFLICT (v2.2.0): post-closure re-conflicts stay open across resolve, retract, and triple cycles."""
        s = K.Session()
        o1 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "chart"})
        o2 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "pharmacy"})
        s.apply({"op": "resolve", "tag": "dose", "to": "T", "evidence": [o1, o2], "why": "pharmacy_typo"})
        # Same-polarity or ^U observation after resolve does NOT re-conflict:
        s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "nurse"})
        s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "U", "source": "review"})
        self.assertEqual(s.state("dose"), "T")
        self.assertNotIn("dose", s.open_obligations()["open_con"])

        # Cycle 1 -> re-conflict via opposing F rail:
        o3 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "audit"})
        self.assertEqual(s.state("dose"), "C")
        self.assertIn("dose", s.open_obligations()["open_con"])
        g3_mid, g3_msg = gates.g3_con_discipline(s.render(), s.kind)
        self.assertFalse(g3_mid)
        self.assertIn("dose@6", g3_msg)
        with self.assertRaises(K.KernelError) as cm1:
            s.close()
        self.assertEqual(cm1.exception.code, K.E_OPEN_CON)

        # Cycle 2: resolve to F, then re-conflict via T rail:
        s.apply({"op": "resolve", "tag": "dose", "to": "F", "evidence": [o3], "why": "audit_confirms_absent"})
        self.assertNotIn("dose", s.open_obligations()["open_con"])
        o4 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "recheck"})
        self.assertEqual(s.state("dose"), "C")
        self.assertIn("dose", s.open_obligations()["open_con"])
        self.assertFalse(gates.g3_con_discipline(s.render(), s.kind)[0])

        # Cycle 3: close via obstruct, then re-conflict via retract (F):
        s.apply({"op": "obstruct", "tag": "dose", "evidence": [o3, o4], "note": "awaiting_prescriber"})
        self.assertNotIn("dose", s.open_obligations()["open_con"])
        o5 = s.apply({"op": "retract", "tag": "dose", "value": "10mg", "evidence": [o4], "source": "prescriber"})
        self.assertIn("dose", s.open_obligations()["open_con"])
        self.assertFalse(gates.g3_con_discipline(s.render(), s.kind)[0])
        with self.assertRaises(K.KernelError) as cm2:
            s.close()
        self.assertEqual(cm2.exception.code, K.E_OPEN_CON)

        # Final closure strictly after cycle 3 settles everything cleanly:
        s.apply({"op": "resolve", "tag": "dose", "to": "F", "evidence": [o5], "why": "prescriber_confirmed_stop"})
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

        # Explicit ^C infer after resolve also re-opens:
        sc = K.Session()
        c1 = sc.apply({"op": "observe", "tag": "dx", "value": "flu", "source": "clinic"})
        c2 = sc.apply({"op": "observe", "tag": "dx", "value": "flu", "rail_hint": "F", "source": "lab"})
        sc.apply({"op": "resolve", "tag": "dx", "to": "T", "evidence": [c1, c2], "why": "rapid_test_false_neg"})
        c3 = sc.apply({"op": "infer", "tag": "dx", "value": "equivocal", "rail_hint": "C", "evidence": [c2]})
        self.assertIn("dx", sc.open_obligations()["open_con"])
        self.assertFalse(gates.g3_con_discipline(sc.render(), sc.kind)[0])
        sc.apply({"op": "obstruct", "tag": "dx", "evidence": [c3], "note": "pcr_pending"})
        sc.close()
        self.assertTrue(doc_passes(sc)[0])

    def test_g3_reconflict_repeated_assertions_preserve_open_onset(self):
        """Repeated assertions in an already-open conflict preserve its episode onset."""
        s = K.Session()
        o1 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "a"})
        o2 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "b"})
        o3 = s.apply({"op": "observe", "tag": "dose", "value": "20mg", "source": "c"})
        self.assertEqual(s._con_first["dose"], 1)
        g_ok, g_msg = gates.g3_con_discipline(s.render(), s.kind)
        self.assertFalse(g_ok)
        self.assertIn("dose@2", g_msg)
        s.apply({"op": "resolve", "tag": "dose", "to": "T", "evidence": [o1, o2, o3], "why": "chart_verified"})
        self.assertNotIn("dose", s.open_obligations()["open_con"])

        # Re-conflict at line 5 (op_idx=4), followed by another assertion at line 6 (op_idx=5):
        o4 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "d"})
        o5 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "e"})
        self.assertEqual(s._con_first["dose"], 4)
        g2_ok, g2_msg = gates.g3_con_discipline(s.render(), s.kind)
        self.assertFalse(g2_ok)
        self.assertIn("dose@5", g2_msg)
        s.apply({"op": "resolve", "tag": "dose", "to": "T", "evidence": [o4, o5], "why": "reconfirmed"})
        s.close()
        self.assertTrue(doc_passes(s)[0])

    def test_g3_reconflict_after_obstruction_truth_rail_vs_void(self):
        """Post-obstruction T/F/C assertions reopen G3 while ?tag and ^U restatements stay closed."""
        for label, re_op in (
            ("truth_T", {"op": "observe", "tag": "dose", "value": "10mg", "source": "recheck"}),
            ("refute_F", {"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "audit"}),
            ("explicit_C", {"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "C", "source": "audit"}),
            ("retract_F", {"op": "retract", "tag": "dose", "value": "10mg", "source": "pharmacy"}),
        ):
            with self.subTest(case=label):
                s = K.Session()
                o1 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "source": "chart"})
                o2 = s.apply({"op": "observe", "tag": "dose", "value": "10mg", "rail_hint": "F", "source": "lab"})
                s.apply({"op": "obstruct", "tag": "dose", "evidence": [o1, o2], "note": "stuck"})
                self.assertEqual(s.state("dose"), "C")
                self.assertEqual(s.open_obligations()["open_con"], [])
                o3 = s.apply(re_op)
                self.assertIn("dose", s.open_obligations()["open_con"])
                g_ok, g_msg = gates.g3_con_discipline(s.render(), s.kind)
                self.assertFalse(g_ok, g_msg)
                self.assertIn("dose@4", g_msg)
                with self.assertRaises(K.KernelError) as cm:
                    s.close()
                self.assertEqual(cm.exception.code, K.E_OPEN_CON)
                s.apply({"op": "obstruct", "tag": "dose", "evidence": [o3], "note": "still_blocked"})
                s.close()
                self.assertTrue(doc_passes(s)[0])

        # Scenario: two contradicting T/F assertions after obstruction MUST require closure:
        s_pair = K.Session()
        p1 = s_pair.apply({"op": "observe", "tag": "x", "value": "v1", "source": "s1"})
        p2 = s_pair.apply({"op": "observe", "tag": "x", "value": "v1", "rail_hint": "F", "source": "s2"})
        s_pair.apply({"op": "obstruct", "tag": "x", "evidence": [p1, p2], "note": "held"})
        p3 = s_pair.apply({"op": "observe", "tag": "x", "value": "v2", "source": "s3"})
        p4 = s_pair.apply({"op": "observe", "tag": "x", "value": "v2", "rail_hint": "F", "source": "s4"})
        self.assertIn("x", s_pair.open_obligations()["open_con"])
        self.assertFalse(gates.g3_con_discipline(s_pair.render(), s_pair.kind)[0])
        s_pair.apply({"op": "resolve", "tag": "x", "to": "F", "evidence": [p3, p4], "why": "resolved_final"})
        s_pair.close()
        self.assertTrue(doc_passes(s_pair)[0])

        # Negative control: rail_hint="U" after obstruction does NOT reopen conflict:
        s_u = K.Session()
        u1 = s_u.apply({"op": "observe", "tag": "x", "value": "v1", "source": "s1"})
        u2 = s_u.apply({"op": "observe", "tag": "x", "value": "v1", "rail_hint": "F", "source": "s2"})
        s_u.apply({"op": "obstruct", "tag": "x", "evidence": [u1, u2], "note": "held"})
        s_u.apply({"op": "observe", "tag": "x", "value": "unknown_still", "rail_hint": "U", "source": "note"})
        self.assertEqual(s_u.open_obligations()["open_con"], [])
        s_u.close()
        self.assertTrue(doc_passes(s_u)[0])

    def test_g3_reconflict_merge_and_setstate_parity(self):
        """Merge pre/post-section conflicts, pickle round-trips, and legacy d945874 restoration obey G3-RECONFLICT."""
        # 1. doc_a closes conflict via resolve; merge emits ^C in # --- merged --- requiring post-merge closure:
        sm = K.Session(kind="b1")
        m1 = sm.apply({
            "op": "merge",
            "doc_a": ". x=1  from=sa\n. x!=1  from=sa\n: resolve x  was=C  now=T  from=1,2  why=fixed",
            "doc_b": ". peer=ok  from=sb",
        })
        self.assertEqual(sm.open_obligations()["open_con"], ["x"])
        self.assertFalse(gates.g3_con_discipline(sm.render(), sm.kind)[0])
        # Unpickle while open must preserve open_con and fail close():
        sm_unp = pickle.loads(pickle.dumps(sm))
        self.assertEqual(sm_unp.open_obligations()["open_con"], ["x"])
        self.assertEqual(snapshot_session_state(sm), snapshot_session_state(sm_unp))
        with self.assertRaises(K.KernelError) as cm_m:
            sm_unp.close()
        self.assertEqual(cm_m.exception.code, K.E_OPEN_CON)

        # Resolve post-merge, then re-conflict post-merge, check pickle again, then close:
        sm.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [m1], "why": "merged_confirmed"})
        self.assertEqual(sm.open_obligations()["open_con"], [])
        m2 = sm.apply({"op": "observe", "tag": "x", "value": "1", "rail_hint": "F", "source": "audit"})
        self.assertEqual(sm.open_obligations()["open_con"], ["x"])
        self.assertFalse(gates.g3_con_discipline(sm.render(), sm.kind)[0])
        sm_unp2 = pickle.loads(pickle.dumps(sm))
        self.assertEqual(snapshot_session_state(sm), snapshot_session_state(sm_unp2))
        sm_unp2.apply({"op": "obstruct", "tag": "x", "evidence": [m2], "note": "post_merge_blocked"})
        sm_unp2.close()
        self.assertTrue(doc_passes(sm_unp2)[0])
        sm_unp3 = pickle.loads(pickle.dumps(sm_unp2))
        self.assertTrue(doc_passes(sm_unp3)[0])
        self.assertEqual(snapshot_session_state(sm_unp2), snapshot_session_state(sm_unp3))

        # 2. doc_a resolves x cleanly; conflict happens inside doc_b after resolution -> still stays open:
        sm_pre = K.Session(kind="b1")
        m_pre = sm_pre.apply({
            "op": "merge",
            "doc_a": ". x=1  from=sa\n. x!=1  from=sa\n: resolve x  was=C  now=T  from=1,2  why=fixed",
            "doc_b": ". x!=2  from=sb",
        })
        self.assertEqual(sm_pre.open_obligations()["open_con"], ["x"])
        sm_pre.apply({"op": "resolve", "tag": "x", "to": "F", "evidence": [m_pre], "why": "sb_wins"})
        sm_pre.close()
        self.assertTrue(doc_passes(sm_pre)[0])

        # 3. Legacy d945874 session state carrying stale pre-v2.2 _con_since/_closed_at across C -> resolve -> C
        #    recomputes G3-RECONFLICT onset during __setstate__ and refuses to close:
        em0 = K._Emitted.__new__(K._Emitted)
        em0.__setstate__({"kind": "observe", "anchor": "#o1", "fields": {"tag": "dose", "value": "10", "rail": "T", "source": "s1", "evidence": ()}, "lvl": 1, "line_num": None})
        em1 = K._Emitted.__new__(K._Emitted)
        em1.__setstate__({"kind": "observe", "anchor": "#o2", "fields": {"tag": "dose", "value": "10", "rail": "F", "source": "s2", "evidence": ()}, "lvl": 1, "line_num": None})
        em2 = K._Emitted.__new__(K._Emitted)
        em2.__setstate__({"kind": "resolve", "anchor": "#r1", "fields": {"tag": "dose", "was": "C", "now": "T", "evidence": ("#o1", "#o2"), "why": "ok"}, "lvl": 1, "line_num": None})
        em3 = K._Emitted.__new__(K._Emitted)
        em3.__setstate__({"kind": "observe", "anchor": "#o3", "fields": {"tag": "dose", "value": "10", "rail": "F", "source": "s3", "evidence": ()}, "lvl": 1, "line_num": None})
        leg_reconf = {
            "doc_id": "leg_reconf",
            "kind": "meta",
            "schema_name": "doc",
            "ops": [em0, em1, em2, em3],
            "_joined": {},
            "_per_level": {},
            "_counters": {"observe": 3, "resolve": 1},
            "_anchors": {"#o1": 0, "#o2": 1, "#r1": 2, "#o3": 3},
            "_tag_seen": {},
            "_con_since": {"dose": 1},
            "_void_since": {},
            "_closed_at": {"dose": 2},
            "_events": [],
            "_defining": {},
            "_schema_fields": [],
            "_merge_sections": None,
            "_closed": False,
        }
        s_leg = K.Session.__new__(K.Session)
        s_leg.__setstate__(leg_reconf)
        self.assertEqual(s_leg.open_obligations()["open_con"], ["dose"])
        self.assertEqual(s_leg._con_first["dose"], 3)
        with self.assertRaises(K.KernelError) as cm_leg:
            s_leg.close()
        self.assertEqual(cm_leg.exception.code, K.E_OPEN_CON)

        # 3b. Closed (_closed=True) v2.1.x pickle with unresolved re-conflict fails closed in __setstate__
        #     with E_OPEN_CON, and recovers when restored with _closed=False and closed explicitly:
        leg_reconf_closed = copy.deepcopy(leg_reconf)
        leg_reconf_closed["_closed"] = True
        s_leg_c = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_leg_c:
            s_leg_c.__setstate__(leg_reconf_closed)
        self.assertEqual(cm_leg_c.exception.code, K.E_OPEN_CON)
        leg_reconf_mig = copy.deepcopy(leg_reconf_closed)
        leg_reconf_mig["_closed"] = False
        s_mig = K.Session.__new__(K.Session)
        s_mig.__setstate__(leg_reconf_mig)
        self.assertEqual(s_mig.open_obligations()["open_con"], ["dose"])
        s_mig.apply({"op": "resolve", "tag": "dose", "to": "T", "evidence": ["#o3"], "why": "migrated"})
        s_mig.close()
        self.assertTrue(doc_passes(s_mig)[0])

        # 3c. Legacy d945874 merge-reconflict state (without _b_from_rebased / _merge_tag_lines / _con_first /
        #     _con_last_closed): doc_a resolves dose, # --- merged --- stays CON (and/or post-merge op
        #     re-conflicts after post-merge resolve); stale _closed_at ignores re-conflict, so __setstate__
        #     fails closed when _closed=True and reconstructs open_con when _closed=False:
        em_m_rc = K._Emitted.__new__(K._Emitted)
        em_m_rc.__setstate__({"kind": "merge", "anchor": "#m1", "fields": {"n_tags": 2}, "lvl": 1, "line_num": None})
        em_m_r1 = K._Emitted.__new__(K._Emitted)
        em_m_r1.__setstate__({"kind": "resolve", "anchor": "#r1", "fields": {"tag": "dose", "was": "C", "now": "T", "evidence": ("#m1",), "why": "post_merge_fix"}, "lvl": 1, "line_num": None})
        em_m_o2 = K._Emitted.__new__(K._Emitted)
        em_m_o2.__setstate__({"kind": "observe", "anchor": "#o1", "fields": {"tag": "dose", "value": "10", "rail": "F", "source": "s4", "evidence": ()}, "lvl": 1, "line_num": None})
        leg_merge_reconf_base = {
            "doc_id": "leg_merge_reconf",
            "kind": "b1",
            "schema_name": "doc",
            "ops": [em_m_rc, em_m_r1, em_m_o2],
            "_joined": {},
            "_per_level": {},
            "_counters": {"merge": 1, "resolve": 1, "observe": 1},
            "_anchors": {"#m1": 0, "#r1": 1, "#o1": 2},
            "_tag_seen": {},
            "_con_since": {"dose": 0},
            "_void_since": {},
            "_closed_at": {"dose": 1},
            "_events": [],
            "_defining": {},
            "_schema_fields": [],
            "_merge_sections": (
                ". dose=10  from=s1\n. dose=10^F  from=s2\n: resolve dose  was=C  now=T  from=1,2  why=pre",
                ". peer=ok  from=sb",
                ". dose=merged^C\n. peer=merged^T",
            ),
            "_closed": True,
        }
        s_lm_closed = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_lm_c:
            s_lm_closed.__setstate__(copy.deepcopy(leg_merge_reconf_base))
        self.assertEqual(cm_lm_c.exception.code, K.E_OPEN_CON)
        leg_merge_reconf_open = copy.deepcopy(leg_merge_reconf_base)
        leg_merge_reconf_open["_closed"] = False
        s_lm_open = K.Session.__new__(K.Session)
        s_lm_open.__setstate__(leg_merge_reconf_open)
        self.assertEqual(s_lm_open.open_obligations()["open_con"], ["dose"])
        self.assertEqual(s_lm_open._con_first["dose"], 2)
        s_lm_open.apply({"op": "obstruct", "tag": "dose", "evidence": ["#o1"], "note": "post_merge_reconf_blocked"})
        s_lm_open.close()
        self.assertTrue(doc_passes(s_lm_open)[0])

    def test_g3_reconflict_surface_gate_edge_cases(self):
        """Raw surface gates.g3_con_discipline edge cases match kernel G3-RECONFLICT."""
        bad_resolve_reconf = (
            ". x=1  from=sa\n"
            ". x!=1  from=sa\n"
            ": resolve x  was=C  now=T  from=1,2  why=ok\n"
            ". x!=2  from=sb"
        )
        ok1, msg1 = gates.g3_con_discipline(bad_resolve_reconf, "meta")
        self.assertFalse(ok1)
        self.assertIn("x@4", msg1)

        bad_invalid_second_closure = (
            ". x=1  from=sa\n"
            ". x!=1  from=sa\n"
            ": resolve x  was=C  now=T  from=1,2  why=ok\n"
            ". x!=2  from=sb\n"
            ": resolve x  was=U  now=T  from=4  why=wrong_was"
        )
        ok2, msg2 = gates.g3_con_discipline(bad_invalid_second_closure, "meta")
        self.assertFalse(ok2)
        self.assertIn("x@4", msg2)

        good_obs_restated_void = (
            ". x=1  from=sa\n"
            ". x!=1  from=sa\n"
            ": ?x  hint=check\n"
            "! obstruction x  from=1,2  note=stuck\n"
            ": ?x  hint=still_stuck"
        )
        self.assertTrue(gates.g3_con_discipline(good_obs_restated_void, "meta")[0])

        bad_obs_reassert = (
            ". x=1  from=sa\n"
            ". x!=1  from=sa\n"
            "! obstruction x  from=1,2  note=stuck\n"
            ". x=1  from=sb"
        )
        ok3, msg3 = gates.g3_con_discipline(bad_obs_reassert, "meta")
        self.assertFalse(ok3)
        self.assertIn("x@4", msg3)

        good_triple = (
            ". x=1  from=sa\n"
            ". x!=1  from=sa\n"
            ": resolve x  was=C  now=T  from=1,2  why=c1\n"
            ". x^C  from=3\n"
            "! obstruction x  from=4  note=c2\n"
            ". x!=2  from=sb\n"
            ": resolve x  was=C  now=F  from=6  why=c3"
        )
        self.assertTrue(gates.g3_con_discipline(good_triple, "meta")[0])

        # Genuine eligible same-line explicit ^C on resolve (onset == t_c) remains open (< t_c settles prior lines only):
        same_ln_c = ". x=1  from=sa\n. x!=1  from=sa\n: resolve x  was=C  now=T  from=1,2  why=ok^C"
        ok_sl, msg_sl = gates.g3_con_discipline(same_ln_c, "meta")
        self.assertFalse(ok_sl)
        self.assertIn("why@3", msg_sl)
        self.assertNotIn("x@", msg_sl)

        # Explicit ^C only applies to . / : lines (_gate_rail_slots ignores ! / > / ~):
        for non_ev_c in ("! warn x^C  from=sa", "> act x^C", "~ schema s  fields=a^C"):
            self.assertTrue(gates.g3_con_discipline(non_ev_c, "meta")[0], non_ev_c)

    def test_property_g3_reconflict_stepwise_parity_fuzz(self):
        """Step-by-step fuzz with interleaved resolve/obstruct/merge verifies Kernel == G3-RECONFLICT."""
        def _kernel_open_con_pairs(sess: K.Session) -> list[tuple[str, int]]:
            n_ab = 0
            if sess._merge_sections is not None:
                n_ab = (
                    len(K._parse_flat_wcy(sess._merge_sections[0]))
                    + len(K._parse_flat_wcy(sess._merge_sections[1]))
                )
            pairs: list[tuple[str, int]] = []
            for tag_k, pos_k in sess._con_first.items():
                c_k = sess._closed_at.get(tag_k)
                if c_k is None or c_k <= pos_k:
                    if pos_k < 0:
                        ln_num = n_ab + 1 + pos_k
                    elif pos_k == 0 and sess._merge_tag_lines is not None and tag_k in sess._merge_tag_lines:
                        ln_num = sess._merge_tag_lines[tag_k]
                    else:
                        ln_num = sess.ops[pos_k].line_num
                    pairs.append((tag_k, ln_num))
            return sorted(pairs)

        # 1-op merge with pre-merge source conflict uses negative _con_first without IndexError:
        s_neg = K.Session(kind="b1")
        s_neg.apply({"op": "merge", "doc_a": ". xx=1  from=sa\n. xx!=1  from=sa\n", "doc_b": ". xx=1  from=sb"})
        self.assertEqual(s_neg._con_first, {"xx": -2})
        self.assertEqual(_kernel_open_con_pairs(s_neg), [("xx", 2)])

        # 1-op merge where # --- merged --- tag xx is at index 1 (line 5) maps pos_k == 0 via _merge_tag_lines:
        s_m5 = K.Session(kind="b1")
        s_m5.apply({
            "op": "merge",
            "doc_a": ". xx=v^C  from=sa\n: resolve xx  was=C  now=T  why=ok  from=1",
            "doc_b": ". a=v  from=sb",
        })
        self.assertEqual(s_m5._con_first, {"xx": 0})
        self.assertEqual(_kernel_open_con_pairs(s_m5), [("xx", 5)])
        self.assertIn("xx@5", gates.g3_con_discipline(s_m5.render(), s_m5.kind)[1])

        tags_pool = ["alpha", "beta", "gamma"]
        for seed in range(60):
            rng = random.Random(20_000 + seed)
            s = K.Session()
            anchors: list[str] = []
            if seed % 3 == 0:
                m_anc = s.apply({
                    "op": "merge",
                    "doc_a": ". alpha=va  from=sa\n. alpha!=va  from=sa\n: resolve alpha  was=C  now=T  from=1,2  why=pre",
                    "doc_b": ". beta=vb  from=sb",
                })
                anchors.append(m_anc)
            for step_i in range(14):
                t = rng.choice(tags_pool)
                lvl = rng.choice([1, 2])
                act_kind = rng.choice(["observe", "observe", "infer", "retract", "query", "resolve", "obstruct"])
                try:
                    if act_kind == "observe":
                        anchors.append(s.apply({
                            "op": "observe",
                            "tag": t,
                            "value": f"v_{chr(97 + step_i)}",
                            "rail_hint": rng.choice(["T", "F", "U", "C"]),
                            "source": "sensor",
                            "lvl": lvl,
                        }))
                    elif act_kind == "infer" and anchors:
                        anchors.append(s.apply({
                            "op": "infer",
                            "tag": t,
                            "value": f"inf_{chr(97 + step_i)}",
                            "rail_hint": rng.choice(["T", "F", "C"]),
                            "evidence": [rng.choice(anchors)],
                            "lvl": lvl,
                        }))
                    elif act_kind == "retract" and anchors:
                        anchors.append(s.apply({
                            "op": "retract",
                            "tag": t,
                            "value": f"ret_{chr(97 + step_i)}",
                            "evidence": [rng.choice(anchors)],
                            "lvl": lvl,
                        }))
                    elif act_kind == "query":
                        anchors.append(s.apply({"op": "query", "tag": t, "hint": f"h_{chr(97 + step_i)}"}))
                    elif act_kind == "resolve" and anchors and s.state(t) in ("U", "C"):
                        anchors.append(s.apply({
                            "op": "resolve",
                            "tag": t,
                            "to": rng.choice(["T", "F"]),
                            "evidence": [rng.choice(anchors)],
                            "why": f"w_{chr(97 + step_i)}",
                            "lvl": lvl,
                        }))
                    elif act_kind == "obstruct" and anchors:
                        anchors.append(s.apply({
                            "op": "obstruct",
                            "tag": t,
                            "evidence": [rng.choice(anchors)],
                            "note": f"n_{chr(97 + step_i)}",
                        }))
                except K.KernelError:
                    pass
                if s.ops:
                    ren_step = s.render()
                    g3_step, g3_detail = gates.g3_con_discipline(ren_step, s.kind)
                    kernel_open_pairs = _kernel_open_con_pairs(s)
                    gate_open_pairs = (
                        []
                        if g3_step
                        else sorted((tg, int(ln_s)) for tg, ln_s in re.findall(r"([A-Za-z_]\w*)@(\d+)", g3_detail))
                    )
                    self.assertEqual(
                        s.open_obligations()["open_con"],
                        [t_k for t_k, _ in kernel_open_pairs],
                        f"seed={seed} step={step_i} open_con mismatch",
                    )
                    self.assertEqual(
                        kernel_open_pairs,
                        gate_open_pairs,
                        f"seed={seed} step={step_i} kernel={kernel_open_pairs} g3={g3_detail}\n{ren_step}",
                    )
            if not anchors:
                anchors.append(s.apply({"op": "observe", "tag": "alpha", "value": "init", "source": "sensor"}))
            for ctag in list(s.open_obligations()["open_con"]):
                if s.state(ctag) in ("C", "U"):
                    anchors.append(s.apply({"op": "resolve", "tag": ctag, "to": "T", "evidence": [anchors[0]], "why": "final_c"}))
                else:
                    anchors.append(s.apply({"op": "obstruct", "tag": ctag, "evidence": [anchors[0]], "note": "final_obs"}))
            for vtag in list(s.open_obligations()["open_void"]):
                anchors.append(s.apply({"op": "obstruct", "tag": vtag, "evidence": [anchors[0]], "note": "final_v"}))
            self.assertEqual(s.open_obligations(), {"open_con": [], "open_void": []})
            s_unp = pickle.loads(pickle.dumps(s))
            self.assertEqual(snapshot_session_state(s), snapshot_session_state(s_unp))
            s.close()
            ok, failed = doc_passes(s)
            self.assertTrue(ok, f"seed={seed} failed={failed}\n{s.render()}")
            s_unp.close()
            self.assertEqual(snapshot_session_state(s), snapshot_session_state(s_unp))

    def test_b1_b2_b3_closure_and_cf_alignment_guards(self):
        """Regression suite for B1 (unbalanced quotes), B2 (Cf+ws alignment), and B3 (conf rail suffix smuggling)."""
        p_con = ". a=1  from=sa\n. x=1  from=sa\n. x!=1  from=sa\n. b=1  from=sa\n"

        # B1: unbalanced double quotes cannot manufacture eligible closures or smuggle slots:
        b1_cases = [
            (p_con + '! obstruction x note="held note=bad^F from=4', "G3"),
            (p_con + ': resolve x was=C now=T from=4 why="held was=U', "G5"),
            (p_con + '! obstruction x note="held', "G3"),
        ]
        for b1_doc, exp_gate in b1_cases:
            b1_res = gates.run_gates(b1_doc, "meta")
            self.assertFalse(b1_res["all_pass"], b1_doc)
            self.assertIn(exp_gate, b1_res["failed"], b1_doc)
            ln_last = gates.parsed_lines(b1_doc)[-1]
            self.assertFalse(K.is_valid_closure_record(ln_last, valid_line_nums={1, 2, 3, 4, 5}, sec_lo=1), b1_doc)
            with self.assertRaises(K.KernelError) as cm_b1_m:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b1_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b1_m.exception.code, K.E_BAD_OP, b1_doc)
            with self.assertRaises(K.KernelError) as cm_b1_v:
                K.Session()._verify_rendered_text(b1_doc)
            self.assertEqual(cm_b1_v.exception.code, K.E_BAD_OP, b1_doc)
        # Balanced control passes closure validation (invalid note=bad^F fails G3/G7; valid balanced passes):
        bal_good = p_con + '! obstruction x note="held"  from=2,3'
        self.assertTrue(gates.run_gates(bal_good, "meta")["all_pass"])

        # B2: Unicode Cf + whitespace before from=/conf=/conf_range=/hint= stays slot-aligned everywhere:
        t2_res_null = p_con + ": resolve x was=C now=T from=2,3 \u200b\tfrom=99 why=none"
        t2_res_ref = p_con + ": resolve x was=C now=T from=2,3 \u200b\tfrom=99 why=ok"
        for t2_r in (t2_res_null, t2_res_ref):
            ln2 = gates.parsed_lines(t2_r)[-1]
            self.assertEqual(len(ln2.slots), len(K._raw_slot_tokens(ln2)), t2_r)
            self.assertIn(99, ln2.from_refs, t2_r)
            self.assertFalse(K.is_valid_closure_record(ln2, valid_line_nums={1, 2, 3, 4, 5}, sec_lo=1), t2_r)
            res2 = gates.run_gates(t2_r, "meta")
            for g_req in ("G3", "G5", "G9"):
                self.assertIn(g_req, res2["failed"], (t2_r, res2))
        t2_conf_null = ". \u200b\tconf=0.8 x=none"
        ln2_c = gates.parsed_lines(t2_conf_null)[-1]
        self.assertEqual(len(ln2_c.slots), len(K._raw_slot_tokens(ln2_c)))
        self.assertEqual(K._raw_conf_tokens(ln2_c), [("conf", "0.8")])
        self.assertIn("G6", gates.run_gates(t2_conf_null, "meta")["failed"])
        with self.assertRaises(K.KernelError) as cm_v2:
            K.Session()._verify_rendered_text(t2_conf_null)
        self.assertEqual(cm_v2.exception.code, K.E_NULL_VALUE)
        with self.assertRaises(K.KernelError) as cm_m2a:
            K.Session(kind="b1").apply({"op": "merge", "doc_a": t2_res_ref, "doc_b": ". y=v  from=sb"})
        self.assertEqual(cm_m2a.exception.code, K.E_BAD_OP)
        t2_res_ref_nocf = p_con + ": resolve x was=C now=T from=2,3 \tfrom=99 why=ok"
        with self.assertRaises(K.KernelError) as cm_m2a_anc:
            K.Session(kind="b1").apply({"op": "merge", "doc_a": t2_res_ref_nocf, "doc_b": ". y=v  from=sb"})
        self.assertEqual(cm_m2a_anc.exception.code, K.E_BAD_ANCHOR)
        with self.assertRaises(K.KernelError) as cm_m2b:
            K.Session(kind="b1").apply({"op": "merge", "doc_a": t2_conf_null, "doc_b": ". y=v  from=sb"})
        self.assertEqual(cm_m2b.exception.code, K.E_NULL_VALUE)
        self.assertFalse(K.has_valid_void_hint(gates.parsed_lines(": ?q \u200b\thint=none")[0]))

        # B3: conf=/conf_range= with ^F/^U/^C rail suffixes fail closure validation, gates, and Session.merge:
        b3_cases = [
            (p_con + "! obstruction x conf=0.9^F from=2,3", {"G3", "G7"}),
            (p_con + ": resolve x was=C now=T from=2,3 why=ok conf=0.9^U", {"G3", "G5"}),
            (p_con + "! obstruction x conf_range=0..1^C from=2,3", {"G3", "G7"}),
            (": ?q  hint=h\n! obstruction q  conf_range=0..1^C  from=1", {"G4", "G7"}),
            (": ?q  hint=h  conf_range=0..1^C\n! obstruction q  from=1", {"G7"}),
            (". x=1  conf=0.9^F  from=sa", {"G7"}),
            (". x=1  conf=0.9^C  from=sa", {"G7"}),
        ]
        for b3_doc, exp_gset in b3_cases:
            b3_res = gates.run_gates(b3_doc, "meta")
            self.assertFalse(b3_res["all_pass"], b3_doc)
            self.assertTrue(exp_gset.issubset(set(b3_res["failed"])), (b3_doc, b3_res["failed"]))
            if len(b3_doc.splitlines()) > 1 and "conf" in b3_doc.splitlines()[-1]:
                self.assertFalse(
                    K.is_valid_closure_record(gates.parsed_lines(b3_doc)[-1], valid_line_nums={1, 2, 3, 4, 5}, sec_lo=1),
                    b3_doc,
                )
            with self.assertRaises(K.KernelError) as cm_b3:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b3_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b3.exception.code, K.E_BAD_OP, b3_doc)

    def test_b4_to_b8_and_conforms_reconflict_closures(self):
        """Regression suite for v2 audit blockers B4-B8 and test_authoring.conforms G3-RECONFLICT."""
        c_line = ". x=v^C  from=s\n"
        r_pre = c_line + ": resolve x  was=C  now=T  why=ok "
        q_pre = ": ?q  hint=h\n"

        # B4: context-independent from= payload parsing (fr\u200bom=s never coerces from=\u200b\t1 into [1]):
        for b4_from in ("from=\u200b\t1 from=s", "from=\u200b\t1 fr\u200bom=s", "fr\u200bom=\u200b\t1 from=s"):
            b4_doc = r_pre + b4_from
            self.assertEqual(set(gates.run_gates(b4_doc, "meta")["failed"]), {"G3", "G5", "G9"}, b4_doc)
            with self.assertRaises(K.KernelError) as cm_b4:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b4_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b4.exception.code, K.E_BAD_OP, b4_doc)

        # B5: Cf/ws before quoted lvl= rejected on resolve/obstruction closures and merge:
        for b5_doc, exp_g5 in (
            (r_pre + 'from=1 lvl="1"', {"G3", "G5"}),
            (r_pre + 'from=1 lvl=\u200b\t"1"', {"G3", "G5"}),
            (c_line + '! obstruction x lvl=\u200b\t"1" note=n', {"G3"}),
            (q_pre + '! obstruction q lvl=\u200b\t"1" note=n', {"G4"}),
        ):
            b5_res = gates.run_gates(b5_doc, "meta")
            self.assertFalse(b5_res["all_pass"], b5_doc)
            self.assertTrue(exp_g5.issubset(set(b5_res["failed"])), (b5_doc, b5_res["failed"]))
            with self.assertRaises(K.KernelError) as cm_b5:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b5_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b5.exception.code, K.E_BAD_OP, b5_doc)

        # B6: whitespace/Cf before '=' or '!=' on reserved bookkeeping slots (from/conf/conf_range) rejected:
        for b6_doc, exp_g6 in (
            (r_pre + "from=1 fr\u200bom\t=99", {"G3", "G5"}),
            (r_pre + "from=1 from\t=99", {"G3", "G5"}),
            (c_line + "! obstruction x co\u200bnf\t=0.9^T", {"G3"}),
            (c_line + "! obstruction x conf_range\u200b\u00a0=2..1", {"G3"}),
            (q_pre + "! unresolved q co\u200bnf\t=0.9^T", {"G4"}),
            (q_pre + "! unresolved q from\t=99", {"G4"}),
        ):
            b6_res = gates.run_gates(b6_doc, "meta")
            self.assertFalse(b6_res["all_pass"], b6_doc)
            self.assertTrue(exp_g6.issubset(set(b6_res["failed"])), (b6_doc, b6_res["failed"]))
            with self.assertRaises(K.KernelError) as cm_b6:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b6_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b6.exception.code, K.E_BAD_OP, b6_doc)

        # B7: unbalanced double quotes rejected in G4 tail-marker lines and has_valid_void_hint:
        for b7_doc in (
            q_pre + '! unresolved q note="h note=bad^F from=1',
            ': ?q hint="h hint=none\n! unresolved q',
        ):
            self.assertIn("G4", gates.run_gates(b7_doc, "meta")["failed"], b7_doc)
            with self.assertRaises(K.KernelError) as cm_b7:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b7_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b7.exception.code, K.E_BAD_OP, b7_doc)
        self.assertFalse(K.has_valid_void_hint(gates.parsed_lines(': ?q hint="h hint=none')[0]))

        # B8: invalid or rail-suffixed conf=/conf_range= rejected on ALL G4 tail-marker / target= discharge forms:
        for b8_doc in (
            q_pre + "! obstruction q conf=0.9^U",
            q_pre + "! unresolved q conf=0.9^U",
            q_pre + "! unresolved q conf_range=0..1^U",
            q_pre + "! obstruction target=q conf=0.9^U",
            q_pre + "! unresolved q conf=0.9^T",
        ):
            self.assertIn("G4", gates.run_gates(b8_doc, "meta")["failed"], b8_doc)
            with self.assertRaises(K.KernelError) as cm_b8:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b8_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b8.exception.code, K.E_BAD_OP, b8_doc)

        # NB: tests.test_authoring.conforms enforces G3-RECONFLICT (C -> resolve -> C fails):
        import importlib
        ta = importlib.import_module("tests.test_authoring")
        reconf_doc = ". x=1  from=sa\n. x!=1  from=sa\n: resolve x  was=C  now=T  from=1,2  why=ok\n. x!=2  from=sb"
        ok_conf, probs_conf = ta.conforms(reconf_doc)
        self.assertFalse(ok_conf)
        self.assertTrue(any("'x'" in p for p in probs_conf), probs_conf)

    def test_b9_to_b14_and_audit_closures(self):
        """Regression suite for v3 audit blockers B9-B14 and N1-N5 (#389/#395)."""
        import importlib
        c_line = ". x=v^C  from=s\n"
        q_pre = ": ?q  hint=h\n"

        # B9: contradictory rail suffixes on '!=' refutations fail parser, gates, closure, and Session.merge:
        for b9_doc, exp_b9 in (
            (". x=v  from=s\n. x!=v^T  from=1", {"G7"}),
            (". x=v  from=s\n. x!=v^U  from=1", {"G7"}),
            (". x=v  from=s\n. x!=v^C  from=1", {"G3", "G7"}),
            (q_pre + "! obstruction q  note!=bad^T  from=1", {"G4", "G7"}),
        ):
            self.assertFalse(K.validate_wcy(K._parse_flat_wcy(b9_doc)).valid, b9_doc)
            res_b9 = gates.run_gates(b9_doc, "meta")
            self.assertFalse(res_b9["all_pass"], b9_doc)
            self.assertTrue(exp_b9.issubset(set(res_b9["failed"])), (b9_doc, res_b9["failed"]))
            with self.assertRaises(K.KernelError) as cm_b9:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b9_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b9.exception.code, K.E_BAD_OP, b9_doc)
        # Quoted literal ending in ^T inside != keeps value='v^T' and rail='F':
        b9_quoted = '. x=v  from=s\n. x!="v^T"  from=1\n: resolve x  was=C  now=T  from=1,2  why=ok'
        self.assertTrue(gates.run_gates(b9_quoted, "meta")["all_pass"])

        # B10: mid-token quote smuggling and odd quotes fail G3/G4/G6/G7/validate/Session while valid syntax stays allowed:
        b10_obs = q_pre + '! obstruction q note=h" note=bad^F from=99 note="h'
        self.assertFalse(K.is_valid_closure_record(gates.parsed_lines(b10_obs)[-1], valid_line_nums={1, 2}, sec_lo=1))
        for b10_doc, req_b10, check_g3 in (
            (b10_obs, {"G4", "G6", "G7"}, False),
            (c_line + '! obstruction x note=h" note=bad^F from=1 note="h', {"G3", "G6", "G7"}, True),
            ('. note="h x=none', {"G3", "G6", "G7"}, True),
            (". x=v^C  from=s\n: resolve x  was=C  now=T  from=1  why=ok\n. note=\"h x!=v", {"G3", "G6", "G7"}, True),
        ):
            res_b10 = gates.run_gates(b10_doc, "meta")
            self.assertTrue(req_b10.issubset(set(res_b10["failed"])), (b10_doc, res_b10["failed"]))
            if check_g3:
                self.assertFalse(gates.g3_con_discipline(b10_doc, "meta")[0], b10_doc)
            with self.assertRaises(K.KernelError) as cm_b10:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b10_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b10.exception.code, K.E_BAD_OP, b10_doc)
        # Valid compound quoted compounds & whole literals preserved cleanly:
        for b10_ok in (
            '. x="h"  from=s',
            '. "but_for"_test_insufficient  from=s',
            '. note="a^T"^F  from=s\n: resolve note  was=F  now=T  from=1  why=ok',
            ': 2 그녀는 "오빠, 돌아와요"라고 속삭였다.',
        ):
            self.assertFalse(any(K.has_malformed_quotes(ln) for ln in gates.parsed_lines(b10_ok)), b10_ok)

        # B11: Cf normalization strips at most ONE unquoted rail suffix (matching parser):
        for b11_plain, b11_cf, exp_fail_b11 in (
            (c_line + ": resolve x was=C^F^T now=T from=1 why=ok", c_line + ": resolve x was=C^F^T\u200b now=T from=1 why=ok", {"G3", "G5"}),
            (c_line + ": resolve x was=C now=T^F^T from=1 why=ok", c_line + ": resolve x was=C now=T^F^T\u200b from=1 why=ok", {"G3", "G5"}),
            (c_line + ": resolve x was=C now=T from=1 why=ok lvl=1^F^T", c_line + ": resolve x was=C now=T from=1 why=ok lvl=1^F^T\u200b", {"G3", "G5"}),
            (c_line + "! obstruction x^F^T", c_line + "! obstruction x^F^T\u200b", {"G3"}),
            (q_pre + "! warning target=q^F^T", q_pre + "! warning target=q^F^T\u200b", {"G4"}),
        ):
            self.assertEqual(gates.run_gates(b11_cf, "meta")["failed"], gates.run_gates(b11_plain, "meta")["failed"], b11_cf)
            self.assertTrue(exp_fail_b11.issubset(set(gates.run_gates(b11_cf, "meta")["failed"])), b11_cf)

        # B12: has_valid_void_hint enforces conf/conf_range/reserved-key checks:
        for b12_hint_line in (
            ": ?q hint=h conf=0.9^U",
            ": ?q hint=h conf_range=0..1^U",
            ": ?q hint=h conf_range=2..1",
            ": ?q hint=h conf=2",
            ": ?q hint=h from\t=99",
        ):
            ln_b12 = gates.parsed_lines(b12_hint_line)[0]
            self.assertFalse(K.has_valid_void_hint(ln_b12), b12_hint_line)
            self.assertIn("G4", gates.run_gates(b12_hint_line + "\n! unresolved q", "meta")["failed"], b12_hint_line)
        self.assertTrue(K.has_valid_void_hint(gates.parsed_lines(": ?q hint=h conf_range=0.4..0.8")[0]))

        # B13: shared structural checks apply uniformly across all G4 tail-! fallback paths:
        for b13_end in (
            "! unresolved q conf\t=",
            "! unresolved q from\t=",
            "! unresolved q __backref__=z",
            '! obstruction target=q lvl="1"',
            '! obstruction target=q lvl=\u200b\t"1"',
        ):
            b13_doc = q_pre + b13_end
            self.assertIn("G4", gates.run_gates(b13_doc, "meta")["failed"], b13_doc)
            with self.assertRaises(K.KernelError) as cm_b13:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b13_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b13.exception.code, K.E_BAD_OP, b13_doc)

        # B14: reserved-key whitespace caught across G7/G9 and Session.merge, while ?conf_range void remains valid:
        for b14_doc, exp_b14 in (
            (". x=v^U  from=s\n. x!=v from\t=99", {"G7", "G9"}),
            (". x=v^U  from=s\n. x!=v fr\u200bom\t=99", {"G7", "G9"}),
            (". x=v  conf\t=0.9^F  from=s", {"G7"}),
            (". x=v  co\u200bnf\t=0.9^F  from=s", {"G7"}),
        ):
            res_b14 = gates.run_gates(b14_doc, "meta")
            self.assertTrue(exp_b14.issubset(set(res_b14["failed"])), (b14_doc, res_b14["failed"]))
            with self.assertRaises(K.KernelError) as cm_b14:
                K.Session(kind="b1").apply({"op": "merge", "doc_a": b14_doc, "doc_b": ". y=v  from=sb"})
            self.assertEqual(cm_b14.exception.code, K.E_BAD_OP, b14_doc)
        void_conf_ok = ": ?conf_range  hint=reconsider  conf_range=0.4..0.6\n! obstruction conf_range  note=ok"
        self.assertEqual(gates.run_gates(void_conf_ok, "meta")["failed"], [])

        # N3/N5 (#389): conforms() oracle parity + _closure_record_local_ok length guard:
        ta = importlib.import_module("tests.test_authoring")
        self.assertTrue(ta.conforms(c_line + "! obstruction x  from=1\n. x=v^U  from=s")[0])
        self.assertFalse(ta.conforms(c_line + "! obstruction x  from=1\n. x^C  from=s")[0])
        self.assertFalse(ta.conforms(c_line + ": resolve x  was=C  now=T  from=1  why=ok^C")[0])
        self.assertFalse(ta.conforms(c_line + "! obstruction x  bad^F")[0])
        self.assertFalse(ta.conforms(". x=1  from=99")[0])

    def test_restated_question_after_obstruction_still_closes(self):
        s, _o1, q1 = self.base()
        s.apply({"op": "obstruct", "tag": "infection", "evidence": [q1], "note": "culture_pending"})
        s.apply({"op": "query", "tag": "infection", "hint": "culture_result"})
        s.close()
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)


class TestG6SingleChokepointAndContracts(unittest.TestCase):
    def assert_atomic_rejection(self, s: K.Session, op: dict, expected_code: str) -> None:
        before = snapshot_session_state(s)
        safe_op = {k: K._safe_repr(v) for k, v in op.items()}
        with self.assertRaises(K.KernelError) as cm:
            s.apply(op)
        self.assertEqual(
            cm.exception.code,
            expected_code,
            f"op={safe_op} got {cm.exception.code}: {cm.exception.message}",
        )
        self.assertEqual(cm.exception.op_index, len(before["ops"]))
        self.assertEqual(snapshot_session_state(s), before, f"State mutated on failed op {safe_op}")

    def test_all_ten_bypass_slots_and_unicode_cf_refused_atomically(self):
        s = K.Session()
        s.apply({"op": "schema_extend", "name": "clinical", "fields": ["assay", "contamination"]})
        o1 = s.apply({"op": "observe", "tag": "assay", "value": "clean", "source": "lab"})
        q1 = s.apply({"op": "query", "tag": "contamination", "hint": "check_panel"})

        bad_g6_ops = [
            {"op": "observe", "tag": "contamination", "value": "none", "source": "lab"},
            {"op": "observe", "tag": "contamination", "value": "None", "source": "lab"},
            {"op": "observe", "tag": "contamination", "value": "   ", "source": "lab"},
            {"op": "observe", "tag": "contamination", "value": "\u200b", "source": "lab"},
            {"op": "observe", "tag": "contamination", "value": "\u2060", "source": "lab"},
            {"op": "observe", "tag": "delete_row", "value": "x", "source": "lab"},
            {"op": "infer", "tag": "contamination", "value": "deleted", "evidence": [o1]},
            {"op": "query", "tag": "contamination", "hint": "null"},
            {"op": "query", "tag": "contamination", "hint": "   "},
            {"op": "retract", "tag": "contamination", "value": "none", "source": "lab"},
            {"op": "retract", "tag": "delete_row", "value": "x", "source": "lab"},
            {"op": "retract", "tag": "contamination", "value": "   ", "source": "lab"},
            {"op": "act", "verb": "delete"},
            {"op": "act", "verb": "REMOVE_item"},
            {"op": "act", "verb": "   "},
            {"op": "act", "verb": "run", "params": {"delete_row": "x"}},
            {"op": "act", "verb": "run", "params": {"target": "none"}},
            {"op": "act", "verb": "run", "params": {"target": "NULL"}},
            {"op": "act", "verb": "run", "params": {"target": "   "}},
            {"op": "act", "verb": "run", "params": {"target": None}},
            {"op": "act", "verb": "run", "reason": "none"},
            {"op": "act", "verb": "run", "reason": "   "},
            {"op": "resolve", "tag": "delete_row", "to": "F", "evidence": [o1, q1], "why": "ok"},
            {"op": "resolve", "tag": "contamination", "to": "F", "evidence": [o1, q1], "why": "none"},
            {"op": "resolve", "tag": "contamination", "to": "F", "evidence": [o1, q1], "why": "   "},
            {"op": "obstruct", "tag": "delete_row", "evidence": [q1], "note": "ok"},
            {"op": "obstruct", "tag": "contamination", "evidence": [q1], "note": "none"},
            {"op": "obstruct", "tag": "contamination", "evidence": [q1], "note": "   "},
            {"op": "schema_extend", "name": "delete", "fields": ["assay", "contamination", "extra"]},
            {"op": "schema_extend", "name": "clinical", "fields": ["assay", "contamination", "none"]},
            {"op": "schema_extend", "name": "clinical", "fields": ["assay", "contamination", "delete_col"]},
            {"op": "schema_extend", "name": "clinical", "fields": ["assay", "contamination"], "refused": "none"},
            {"op": "schema_extend", "name": "clinical", "fields": ["assay", "contamination"], "refused": "delete_col"},
            {"op": "observe", "tag": "contamination", "value": "present", "source": "none"},
            {"op": "infer", "tag": "contamination", "value": "present", "evidence": [o1], "source": "None"},
            {"op": "retract", "tag": "contamination", "value": "present", "source": "null"},
            {"op": "infer", "tag": "contamination", "value": "present", "evidence": ["none"]},
        ]
        for bad in bad_g6_ops:
            self.assert_atomic_rejection(s, bad, K.E_NULL_VALUE)

        # Merge G6 rejections (including schema_change_refused deletion field, from=none, and positional/tag= record targets)
        for bad_doc_a in (
            ". x=none",
            ". x=1  from=none",
            "~ schema s  fields=x  lvl=1\n! schema_change_refused  field=delete_col\n. x=1",
            ": ?x  hint=h\n: resolve delete_row  was=U  now=T  from=lab  why=ok\n: resolve x  was=U  now=T  from=1  why=ok\n. x=1",
            ": ?x  hint=h\n: resolve tag=delete_row  was=U  now=T  from=lab  why=ok\n: resolve x  was=U  now=T  from=1  why=ok\n. x=1",
            ": ?x  hint=h\n! obstruction delete_row  from=lab\n: resolve x  was=U  now=T  from=1  why=ok\n. x=1",
            ": ?x  hint=h\n! obstruction tag=delete_row  from=lab\n: resolve x  was=U  now=T  from=1  why=ok\n. x=1",
        ):
            ms = K.Session()
            self.assert_atomic_rejection(
                ms,
                {"op": "merge", "doc_a": bad_doc_a, "doc_b": ". y=1"},
                K.E_NULL_VALUE,
            )
            ok_g6, _ = gates.g6_retraction_form(bad_doc_a, "meta")
            self.assertFalse(ok_g6)

    def test_quoted_nullish_and_deletion_caught_by_pre_and_post_render_layers(self):
        """Direct observe/act/query ops with quoted or whitespace-split nullish/deletion tokens are caught at
        write-time pre-render validation, and raw merge source lines / direct g6_problems calls verify the
        identical post-render chokepoint layer before any state mutation."""
        s = K.Session()
        for op in (
            {"op": "observe", "tag": "x", "value": '"none"', "source": "lab"},
            {"op": "observe", "tag": "x", "value": '""', "source": "lab"},
            {"op": "observe", "tag": "x", "value": '"   "', "source": "lab"},
            {"op": "observe", "tag": "x", "value": '"\t"', "source": "lab"},
            {"op": "observe", "tag": "x", "value": '" none "', "source": "lab"},
            {"op": "observe", "tag": "x", "value": '"\u200b"', "source": "lab"},
            {"op": "act", "verb": '"delete"'},
            {"op": "act", "verb": '"none"'},
            {"op": "act", "verb": '""'},
            {"op": "act", "verb": "delete\trow"},
            {"op": "act", "verb": "remove\u00a0item"},
            {"op": "query", "tag": "none"},
            {"op": "query", "tag": "NULL"},
        ):
            self.assert_atomic_rejection(s, op, K.E_NULL_VALUE)

        for raw_post in (
            "~ schema s  fields=x,none  lvl=1\n. x=1",
            ": ?none\n. x=1",
            '> "delete"\n. x=1',
        ):
            self.assert_atomic_rejection(
                K.Session(),
                {"op": "merge", "doc_a": raw_post, "doc_b": ". y=1"},
                K.E_NULL_VALUE,
            )
            self.assertFalse(gates.g6_retraction_form(raw_post, "meta")[0], raw_post)

    def test_rail_suffix_smuggling_and_resolve_grounding_order(self):
        s = K.Session()
        for smuggled in ("a^F", "a^C", "a^U", "a^T", 'unclosed"quote'):
            self.assert_atomic_rejection(
                s,
                {"op": "observe", "tag": "x", "value": smuggled, "source": "lab"},
                K.E_BAD_OP,
            )
        for bad_act in (
            {"op": "act", "verb": "deploy^F"},
            {"op": "act", "verb": "deploy", "params": {"p": "1^C"}},
            {"op": "act", "verb": "?probe"},
            {"op": "act", "verb": "k=v"},
        ):
            self.assert_atomic_rejection(s, bad_act, K.E_BAD_OP)
        # Resolve grounding order: citing only #r1 when #r1 settled x to T must NOT write a stale was=C
        s2 = K.Session()
        o1 = s2.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        o2 = s2.apply({"op": "observe", "tag": "x", "value": "1", "rail_hint": "F", "source": "ward"})
        r1 = s2.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [o1, o2], "why": "settled_once"})
        self.assert_atomic_rejection(
            s2,
            {"op": "resolve", "tag": "x", "to": "F", "evidence": [r1], "why": "stale_re_resolve"},
            K.E_NOT_OPEN,
        )

    def test_typed_field_contracts_and_huge_int_conf_safety(self):
        s = K.Session()
        o1 = s.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        bad_domain_ops = [
            # Control chars (C0 / C1)
            {"op": "observe", "tag": "x", "value": "ok\n. y=none", "source": "lab"},
            {"op": "observe", "tag": "x", "value": "bell\x07", "source": "lab"},
            {"op": "observe", "tag": "x", "value": "nel\x85", "source": "lab"},
            # Non-scalar containers on free-value slots
            {"op": "observe", "tag": "x", "value": ["list"], "source": "lab"},
            {"op": "observe", "tag": "x", "value": {"k": "v"}, "source": "lab"},
            {"op": "act", "verb": "run", "params": {"p": [1, 2]}},
            # Identifier / provenance type & format contracts (numeric / comma / non-str)
            {"op": "observe", "tag": "x", "value": "1", "source": 0},
            {"op": "observe", "tag": "x", "value": "1", "source": "1"},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab,ward"},
            {"op": "infer", "tag": "y", "value": "2", "evidence": ["1"]},
            {"op": "infer", "tag": "y", "value": "2", "evidence": ["a,b"]},
            {"op": "schema_extend", "name": "doc", "fields": ["a"], "refused": False},
            # Numeric conf / conf_range contracts (bool, huge int 10**400 without OverflowError, NaN/Inf)
            {"op": "infer", "tag": "y", "value": "2", "evidence": [o1], "conf": False},
            {"op": "infer", "tag": "y", "value": "2", "evidence": [o1], "conf": 10**400},
            {"op": "infer", "tag": "y", "value": "2", "evidence": [o1], "conf": 10**5000},
            {"op": "infer", "tag": "y", "value": "2", "evidence": [o1], "conf": float("nan")},
            {"op": "query", "tag": "q", "conf_range": 0},
            {"op": "query", "tag": "q", "conf_range": [False, 1]},
            {"op": "query", "tag": "q", "conf_range": [0.0, float("inf")]},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab", "evidence": False},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab", "evidence": 0},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab", "evidence": {}},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab\u00a0ward"},
            {"op": "observe", "tag": "from", "value": "1", "source": "lab"},
            {"op": "observe", "tag": "lvl", "value": "1", "source": "lab"},
            {"op": "observe", "tag": "__backref__", "value": "1", "source": "lab"},
            {"op": "act", "verb": "run", "params": {"__backref__": '"none"'}},
            {"op": "act", "verb": "run", "params": {"reason": "dup"}, "reason": "top"},
            {"op": "observe", "tag": "x", "value": 10**5000, "source": "lab"},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab", "lvl": 10**5000},
            {"op": "observe", "tag": "x", "value": "1", "source": "lab", "rail_hint": 10**5000},
            {"op": "query", "tag": "q", "conf_range": [10**5000, 1]},
            {"op": 10**5000},
            {"op": "schema_extend", "name": "?ghost", "fields": ["a"]},
            {"op": "schema_extend", "name": "doc^C", "fields": ["a"]},
            {"op": "schema_extend", "name": "#x", "fields": ["a"]},
            {"op": "observe", "tag": "x", "value": "1", "source": "-1"},
            {"op": "observe", "tag": "x", "value": "1", "source": "1.5"},
            {"op": "infer", "tag": "y", "value": "2", "evidence": ["-1"]},
            {"op": "infer", "tag": "y", "value": "2", "evidence": ["1.5"]},
        ]
        for bad in bad_domain_ops:
            self.assert_atomic_rejection(s, bad, K.E_BAD_OP)

        # Cyclic and deeply nested invalid IR structures raise E_BAD_OP cleanly without RecursionError,
        # and float/int subclasses on conf raise E_BAD_OP cleanly without TOCTOU formatting drift.
        cyc: list = []
        cyc.append(cyc)
        deep: list = [1]
        for _ in range(2000):
            deep = [deep]
        class FloatSub(float):
            pass
        class BadIntSub(int):
            bit_length = None  # type: ignore[assignment]
        for tricky_bad in (
            {"op": cyc},
            {"op": deep},
            {"op": "infer", "tag": "y", "value": "2", "evidence": [o1], "conf": FloatSub(0.5)},
            {"op": "query", "tag": "q", "conf_range": [BadIntSub(0), 1]},
            {"op": "observe", "tag": "x", "value": "1", "source": "²"},
        ):
            with self.assertRaises(K.KernelError) as cm_tricky:
                s.apply(tricky_bad)
            self.assertEqual(cm_tricky.exception.code, K.E_BAD_OP)

        # Tuple evidence is explicitly supported alongside list and str
        t_anc = s.apply({"op": "infer", "tag": "tuple_ok", "value": "2", "evidence": (o1,)})
        self.assertTrue(t_anc.startswith("#i"))

        # G4 pre-record before first query does NOT discharge a later first query
        sg4 = K.Session()
        go1 = sg4.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        sg4.apply({"op": "observe", "tag": "x", "value": "1", "rail_hint": "F", "source": "ward"})
        sg4.apply({"op": "resolve", "tag": "x", "to": "F", "evidence": [go1], "why": "settled_con"})
        sg4.apply({"op": "query", "tag": "x"})
        with self.assertRaises(K.KernelError) as cm_g4:
            sg4.close()
        self.assertEqual(cm_g4.exception.code, K.E_OPEN_VOID)

        s_bad_default = K.Session(schema_name="lab ward")
        self.assert_atomic_rejection(
            s_bad_default,
            {"op": "schema_extend", "fields": ["a"]},
            K.E_BAD_OP,
        )

    def test_schema_extend_refused_two_line_anchor_offset(self):
        s = K.Session()
        s.apply({"op": "schema_extend", "name": "clinical", "fields": ["assay", "verdict"], "refused": "legacy_col"})
        o1 = s.apply({"op": "observe", "tag": "assay", "value": "pos", "source": "lab"})
        s.apply({"op": "infer", "tag": "verdict", "value": "confirmed", "evidence": [o1], "conf": 0.0})
        s.close()
        rendered = s.render()
        self.assertIn("! schema_change_refused  field=legacy_col", rendered)
        self.assertIn("conf=0.0  from=3", rendered)
        ok, failed = doc_passes(s)
        self.assertTrue(ok, f"{failed}\n{rendered}")

    def test_merge_single_initial_contract_and_m1_anchor_citation(self):
        s = K.Session()
        m1 = s.apply({
            "op": "merge",
            "doc_a": ". dose=10mg  from=chart",
            "doc_b": ". dose!=10mg  from=pharmacy",
        })
        # Second merge is rejected atomically with E_BAD_OP
        self.assert_atomic_rejection(
            s,
            {"op": "merge", "doc_a": ". z=1", "doc_b": ". z=2"},
            K.E_BAD_OP,
        )
        # Citing #m1 compiles to the merged line number (line 3) and passes all 9 gates
        s.apply({
            "op": "resolve",
            "tag": "dose",
            "to": "T",
            "evidence": [m1],
            "why": "chart_verified",
        })
        s.close()
        rendered = s.render()
        self.assertIn("from=3", rendered)
        ok, failed = doc_passes(s)
        self.assertTrue(ok, f"{failed}\n{rendered}")

        # Multi-tag merge: citing #m1 on the second merged tag (`zeta`, line 6) compiles to `from=6`
        sm = K.Session()
        mm = sm.apply({
            "op": "merge",
            "doc_a": ". alpha=1  from=chart\n. zeta=1  from=chart",
            "doc_b": ". alpha=1  from=lab\n. zeta!=1  from=lab",
        })
        # Resolving merged tag `zeta` while citing ONLY a post-merge `y` observation grounds `zeta` via #m1 (line 6)!
        oy = sm.apply({"op": "observe", "tag": "y", "value": "aux", "source": "ward"})
        sm.apply({"op": "resolve", "tag": "zeta", "to": "T", "evidence": [oy], "why": "chart_verified"})
        sm.close()
        rm = sm.render()
        self.assertIn(": resolve zeta  was=C  now=T  from=7,6  why=chart_verified", rm)
        ok_m, failed_m = doc_passes(sm)
        self.assertTrue(ok_m, f"{failed_m}\n{rm}")

        # Merge source hygiene: control chars, lone CR header smuggling, schema name=none, and invalid from_refs
        for bad_m, exp_c in (
            ({"op": "merge", "doc_a": "# comment\x07\n. x=1", "doc_b": ". y=1"}, K.E_BAD_OP),
            ({"op": "merge", "doc_a": "# --- merged ---\n. x=1", "doc_b": ". y=1"}, K.E_BAD_OP),
            ({"op": "merge", "doc_a": "# comment\r# --- merged ---\n. x=1", "doc_b": ". y=1"}, K.E_BAD_OP),
            ({"op": "merge", "doc_a": "~ schema none  fields=x  lvl=1\n. x=1", "doc_b": ". y=1"}, K.E_NULL_VALUE),
            ({"op": "merge", "doc_a": ". x=1  from=1", "doc_b": ". y=1"}, K.E_BAD_ANCHOR),
            ({"op": "merge", "doc_a": ". x=1", "doc_b": ". y=1\n. w=2  from=1\n: z=3  from=²"}, K.E_BAD_OP),
            ({"op": "merge", "doc_a": ". x!=1", "doc_b": ". y=1  from=lab"}, K.E_UNGROUNDED),
        ):
            self.assert_atomic_rejection(K.Session(), bad_m, exp_c)

        # Space+tab `from=1` rebases to `from=4` while intra-slot `\tfrom=1` stays value data, lvl=2 T+T merge blocks lvl=2 resolve,
        # pre-merge closed void allows post-merge restated query, and external-label infer auto-grounds #m1:
        sm_tab = K.Session()
        sm_tab.apply({"op": "merge", "doc_a": ". a=1  from=s1  lvl=2\n: ?qpre\n! obstruction qpre  from=2", "doc_b": ". a=1  from=s2  lvl=2\n: c=1 \tfrom=1"})
        self.assert_atomic_rejection(
            sm_tab,
            {"op": "resolve", "tag": "a", "to": "F", "evidence": ["#m1"], "why": "already_T_at_lvl2", "lvl": 2},
            K.E_NOT_OPEN,
        )
        sm_tab.apply({"op": "query", "tag": "qpre", "hint": "restated_after_pre_obstruction"})
        sm_tab.apply({"op": "infer", "tag": "a", "value": "1", "evidence": ["ext_src"]})
        sm_tab.close()
        ren_tab = sm_tab.render()
        self.assertIn(": c=1 \tfrom=4", ren_tab)
        self.assertIn(": a=1  from=ext_src,6", ren_tab)
        ok_tab, failed_tab = doc_passes(sm_tab)
        self.assertTrue(ok_tab, f"{failed_tab}\n{ren_tab}")

        # doc_b numeric `from=1` rebases to line 2 (+|doc_a|), obstruct grounds merged tag, and re-resolve keeps was=C
        sm_reb = K.Session()
        m_reb = sm_reb.apply({
            "op": "merge",
            "doc_a": ". alpha=1  from=src_a\n: ?qtag",
            "doc_b": ". beta=5  from=src_b\n: gamma=5  from=1\n. alpha!=1  from=src_b",
        })
        o_aux = sm_reb.apply({"op": "observe", "tag": "aux", "value": "9", "source": "ward"})
        sm_reb.apply({"op": "obstruct", "tag": "qtag", "evidence": [o_aux], "note": "pending"})
        r_first = sm_reb.apply({"op": "resolve", "tag": "alpha", "to": "T", "evidence": [m_reb], "why": "first_settle"})
        sm_reb.apply({"op": "resolve", "tag": "alpha", "to": "F", "evidence": [m_reb, r_first], "why": "re_evaluated"})
        sm_reb.close()
        ren_reb = sm_reb.render()
        self.assertIn(": gamma=5  from=3", ren_reb)
        self.assertIn("! obstruction qtag  from=10,9  note=pending", ren_reb)
        self.assertIn(": resolve alpha  was=C  now=F", ren_reb)
        ok_reb, failed_reb = doc_passes(sm_reb)
        self.assertTrue(ok_reb, f"{failed_reb}\n{ren_reb}")

        sm_void = K.Session()
        sm_void.apply({"op": "merge", "doc_a": ". x=1  from=chart\n: ?ghost", "doc_b": ". y=1  from=lab"})
        with self.assertRaises(K.KernelError) as cm_mv:
            sm_void.close()
        self.assertEqual(cm_mv.exception.code, K.E_OPEN_VOID)

        # Merge after non-merge op is also rejected atomically
        s2 = K.Session()
        s2.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        self.assert_atomic_rejection(
            s2,
            {"op": "merge", "doc_a": ". a=1", "doc_b": ". b=2"},
            K.E_BAD_OP,
        )

    def test_positive_controls_zero_false_none_and_retract(self):
        s = K.Session()
        s.apply({"op": "schema_extend", "name": "telemetry", "fields": ["count", "flag"], "refused": None})
        o1 = s.apply({"op": "observe", "tag": "count", "value": 0, "source": "sensor"})
        o2 = s.apply({"op": "observe", "tag": "flag", "value": False, "source": None, "evidence": [o1]})
        s.apply({"op": "infer", "tag": "delta", "value": 0, "evidence": [o1, o2], "conf": 0.0, "source": None})
        s.apply({"op": "act", "verb": "record", "params": {"n": 0, "f": False}, "reason": None})
        s.apply({"op": "act", "verb": "audit_step", "params": {"code": 0}, "reason": False})
        q1 = s.apply({"op": "query", "tag": "contamination", "hint": None})
        r1 = s.apply({"op": "retract", "tag": "contamination", "value": "present", "source": "lab"})
        s.apply({"op": "resolve", "tag": "contamination", "to": "F", "evidence": [q1, r1], "why": 0})
        q2 = s.apply({"op": "query", "tag": "pending_check", "hint": 0})
        s.apply({"op": "obstruct", "tag": "pending_check", "evidence": [q2], "note": None})
        s.close()
        rendered = s.render()
        self.assertIn("count=0", rendered)
        self.assertIn("flag=False", rendered)
        self.assertIn("conf=0.0", rendered)
        self.assertIn("n=0  f=False", rendered)
        self.assertIn("contamination!=present", rendered)
        ok, failed = doc_passes(s)
        self.assertTrue(ok, failed)

    def test_v1_13_nullish_traces_fail_closed_in_merge(self):
        v1_path = pathlib.Path(ROOT) / "data" / "wcy_traces_v1_clean.jsonl"
        expected_null_ids = {
            "v1_000_0", "v1_025_1", "v1_036_1", "v1_014_2", "v1_013_3",
            "v1_018_4", "v1_045_4", "v1_001_5", "v1_024_6", "v1_036_6",
            "v1_003_8", "v1_024_8", "v1_041_9",
        }
        rejected_null: set[str] = set()
        rejected_g1: set[str] = set()
        for raw in v1_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            s = K.Session()
            try:
                s.apply({"op": "merge", "doc_a": row["wcy_reasoning"], "doc_b": ". ok_anchor=1"})
            except K.KernelError as e:
                self.assertEqual(len(s.ops), 0)
                if e.code == K.E_NULL_VALUE:
                    rejected_null.add(row["id"])
                elif e.code == K.E_BAD_OP and "failed WCY line grammar" in e.message:
                    rejected_g1.add(row["id"])
                elif e.code in (K.E_BAD_OP, K.E_BAD_ANCHOR, K.E_UNGROUNDED, K.E_NOT_OPEN):
                    pass
                else:
                    self.fail(f"Unexpected code {e.code} on {row['id']}")
        self.assertEqual(rejected_null, expected_null_ids)
        self.assertEqual(len(rejected_g1), 7)

    def test_pre_merge_parity_and_session_kind_contracts(self):
        # 1. rendered non-merge doc with ?void before resolve self-merges cleanly
        s_src = K.Session()
        o1 = s_src.apply({"op": "observe", "tag": "assay", "value": "positive", "source": "lab"})
        s_src.apply({"op": "query", "tag": "infection", "hint": "assay_result"})
        s_src.apply({"op": "resolve", "tag": "infection", "to": "F", "evidence": [o1], "why": "assay_neg"})
        s_src.apply({"op": "observe", "tag": "infection", "value": "absent", "source": "lab"})
        a_fix = s_src.apply({"op": "observe", "tag": "infection", "value": "absent", "rail_hint": "F", "evidence": [o1]})
        s_src.apply({"op": "resolve", "tag": "infection", "to": "F", "evidence": [a_fix], "why": "settled"})
        s_src.close()
        src_doc = s_src.render()
        sm_self = K.Session()
        m_self = sm_self.apply({"op": "merge", "doc_a": src_doc, "doc_b": ". aux=1  from=ward"})
        for ctag in sm_self.open_obligations()["open_con"]:
            sm_self.apply({"op": "resolve", "tag": ctag, "to": "F", "evidence": [m_self], "why": "post_merge_settle"})
        sm_self.close()
        ok_self, failed_self = doc_passes(sm_self)
        self.assertTrue(ok_self, f"{failed_self}\n{sm_self.render()}")

        # 2. pre-merge resolve G5 was= checked independently within each standalone merge source (never borrowing or leaking across doc_a/doc_b)
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ". x=1  from=lab\n: resolve x  was=C  now=F  from=1  why=bad_was",
                "doc_b": ". y=1  from=lab",
            },
            K.E_NOT_OPEN,
        )
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ". x=1  from=lab\n. x!=1  from=ward",
                "doc_b": ". y=1  from=ward\n: resolve x  was=C  now=T  from=1  why=borrowed_con_from_a",
            },
            K.E_NOT_OPEN,
        )
        sm_ind_b = K.Session(kind="b1")
        sm_ind_b.apply({
            "op": "merge",
            "doc_a": ". x=1  from=lab",
            "doc_b": ". x=1  from=ward\n: resolve x  was=U  now=T  from=1  why=local_b_lift",
        })
        sm_ind_b.close()
        self.assertTrue(doc_passes(sm_ind_b)[0], sm_ind_b.render())
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ": ?x\n: resolve x  was=U  now=C  from=1  why=not_resolved_face",
                "doc_b": ". y=1  from=lab",
            },
            K.E_BAD_OP,
        )
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ": ?x\n: resolve x  was=U  now=T  why=missing_from",
                "doc_b": ". y=1  from=lab",
            },
            K.E_UNGROUNDED,
        )

        # 3. another tag's obstruction note mentioning `x` NEVER discharges G3 conflict or G4 void on `x`
        sm_g3 = K.Session()
        mg3 = sm_g3.apply({
            "op": "merge",
            "doc_a": ". x=1  from=lab\n. x!=1  from=ward\n: ?x  hint=check",
            "doc_b": ". y=1  from=lab\n! obstruction y  from=1  note=x",
        })
        self.assertIn("x", sm_g3.open_obligations()["open_con"])
        self.assertIn("x", sm_g3.open_obligations()["open_void"])
        with self.assertRaises(K.KernelError) as cm_g3:
            sm_g3.close()
        self.assertEqual(cm_g3.exception.code, K.E_OPEN_CON)
        sm_g3.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [mg3], "why": "settled_x"})
        sm_g3.close()
        ok_g3, failed_g3 = doc_passes(sm_g3)
        self.assertTrue(ok_g3, f"{failed_g3}\n{sm_g3.render()}")

        # 4. pre-merge ~ schema fields= inherited so non-conservative post-merge schema_extend is refused
        sm_sch = K.Session()
        sm_sch.apply({
            "op": "merge",
            "doc_a": "~ schema s  fields=a,b  lvl=1\n. a=1  from=lab",
            "doc_b": "~ schema s  fields=a,b  lvl=1\n. b=2  from=ward",
        })
        self.assert_atomic_rejection(
            sm_sch,
            {"op": "schema_extend", "name": "s", "fields": ["a"]},
            K.E_NONCONSERVATIVE,
        )
        sm_sch.apply({"op": "schema_extend", "name": "s", "fields": ["a", "b", "c"]})
        sm_sch.close()
        ok_sch, failed_sch = doc_passes(sm_sch)
        self.assertTrue(ok_sch, f"{failed_sch}\n{sm_sch.render()}")

        # 5. Session(kind="b1"|"merge") cannot skip merge; empty Session cannot close
        for bad_kind in ("invalid_kind", 123):
            with self.assertRaises(K.KernelError) as cm_k:
                K.Session(kind=bad_kind)  # type: ignore[arg-type]
            self.assertEqual(cm_k.exception.code, K.E_BAD_OP)
        for mk in ("b1", "merge"):
            sb1 = K.Session(kind=mk)
            self.assert_atomic_rejection(
                sb1,
                {"op": "observe", "tag": "x", "value": 1, "source": "lab"},
                K.E_BAD_OP,
            )
            with self.assertRaises(K.KernelError) as cm_b1c:
                sb1.close()
            self.assertEqual(cm_b1c.exception.code, K.E_BAD_OP)
        s_empty = K.Session()
        with self.assertRaises(K.KernelError) as cm_emp:
            s_empty.close()
        self.assertEqual(cm_emp.exception.code, K.E_BAD_OP)
        s_tamper = K.Session()
        s_tamper.apply({"op": "observe", "tag": "x", "value": 1, "source": "lab"})
        with self.assertRaises(K.KernelError) as cm_tamp:
            s_tamper.kind = "b1"
        self.assertEqual(cm_tamp.exception.code, K.E_BAD_OP)

        # 6. tabs in # comments, quoted values, and blank lines of merge inputs succeed
        sm_tabs = K.Session()
        sm_tabs.apply({
            "op": "merge",
            "doc_a": "# comment\twith\ttabs\n\t\n. msg=\"hello\tworld\"  from=lab",
            "doc_b": "# second\tcomment\n. y=1  from=ward",
        })
        sm_tabs.close()
        ok_tabs, failed_tabs = doc_passes(sm_tabs)
        self.assertTrue(ok_tabs, f"{failed_tabs}\n{sm_tabs.render()}")

        # 7. mixed identifier with non-ASCII digit ("lab２") succeeds while "²"/"２" fail
        s_prov = K.Session()
        s_prov.apply({"op": "observe", "tag": "x", "value": 1, "source": "lab２"})
        for bad_src in ("²", "２"):
            self.assert_atomic_rejection(
                s_prov,
                {"op": "observe", "tag": "x", "value": 1, "source": bad_src},
                K.E_BAD_OP,
            )
        for bad_cr_op in (
            {"op": "query", "tag": "q", "conf_range": [0.8, 0.2]},
            {"op": "query", "tag": "q", "conf_range": [-0.1, 0.5]},
        ):
            self.assert_atomic_rejection(s_prov, bad_cr_op, K.E_BAD_OP)
        q_sci = s_prov.apply({"op": "query", "tag": "q_sci", "conf_range": [-0.0, 1e-5]})
        s_prov.apply({"op": "resolve", "tag": "q_sci", "to": "T", "evidence": [q_sci], "why": "ok"})
        s_prov.close()
        self.assertIn("conf_range=0.0..0.00001", s_prov.render())
        ok_prov, failed_prov = doc_passes(s_prov)
        self.assertTrue(ok_prov, f"{failed_prov}\n{s_prov.render()}")

    def test_section_re_reserved_hint_verb_ws_and_tab_preservation(self):
        # 1. arbitrary '# --- ... ---' comments (notes, 4-dash, merged v2) rejected atomically
        for hdr in ("# --- notes ---", "# ---- merged ----", "# --- merged v2 ---", "  # --- appendix ---  "):
            self.assert_atomic_rejection(
                K.Session(),
                {"op": "merge", "doc_a": f". x=1  from=lab\n{hdr}\n. y=2  from=lab", "doc_b": ". z=3  from=ward"},
                K.E_BAD_OP,
            )

        # 2. 'hint' is reserved across direct ops and merge void/record targets
        s_h = K.Session()
        for bad_hint_op in (
            {"op": "observe", "tag": "hint", "value": "x", "source": "lab"},
            {"op": "query", "tag": "hint"},
            {"op": "act", "verb": "step", "params": {"hint": "x"}},
            {"op": "schema_extend", "name": "doc", "fields": ["hint"]},
            {"op": "merge", "doc_a": ": ?hint\n. x=1  from=lab", "doc_b": ". y=2  from=ward"},
            {"op": "merge", "doc_a": ". x=1  from=lab\n! obstruction hint  from=1", "doc_b": ". y=2  from=ward"},
        ):
            self.assert_atomic_rejection(s_h, bad_hint_op, K.E_BAD_OP)

        # 3. whitespace-separated deletion verbs ('"delete row"', 'delete row') fail closed in act & merge/G6
        for bad_del_op in (
            {"op": "act", "verb": "delete row"},
            {"op": "act", "verb": '"delete row"'},
            {"op": "merge", "doc_a": '> "delete row"\n. x=1  from=lab', "doc_b": ". y=1  from=ward"},
        ):
            self.assert_atomic_rejection(K.Session(), bad_del_op, K.E_NULL_VALUE)
        ok_raw_g6, _ = gates.g6_retraction_form('> "delete row"\n. x=1  from=lab', "meta")
        self.assertFalse(ok_raw_g6)

        # 4. query(?x) counts as prior mention for retract/observe(F), plus rail_hint="U" & conf=1e-5
        s_qm = K.Session()
        q_x = s_qm.apply({"op": "query", "tag": "x", "hint": "probe"})
        r_x = s_qm.apply({"op": "retract", "tag": "x", "value": "bad"})
        u_y = s_qm.apply({"op": "observe", "tag": "y", "value": "ambig", "rail_hint": "U"})
        s_qm.apply({"op": "infer", "tag": "z", "value": "tiny", "evidence": [u_y], "conf": 1e-5})
        s_qm.apply({"op": "resolve", "tag": "x", "to": "F", "evidence": [q_x, r_x], "why": "confirmed_absent"})
        s_qm.close()
        self.assertIn("y=ambig^U", s_qm.render())
        self.assertIn("conf=0.00001", s_qm.render())
        ok_qm, failed_qm = doc_passes(s_qm)
        self.assertTrue(ok_qm, f"{failed_qm}\n{s_qm.render()}")

        # 5. act.params["reason"] vs top-level reason compares raw type+value, not _v()-collapsed strings
        s_ar = K.Session()
        self.assert_atomic_rejection(
            s_ar,
            {"op": "act", "verb": "step", "params": {"reason": "a b"}, "reason": "a_b"},
            K.E_BAD_OP,
        )
        self.assert_atomic_rejection(
            s_ar,
            {"op": "act", "verb": "step", "params": {"reason": 0}, "reason": "0"},
            K.E_BAD_OP,
        )
        s_ar.apply({"op": "act", "verb": "step", "params": {"reason": "exact_same"}, "reason": "exact_same"})
        s_ar.close()
        ok_ar, failed_ar = doc_passes(s_ar)
        self.assertTrue(ok_ar, f"{failed_ar}\n{s_ar.render()}")

        # 6. Session(kind="merge") reports kind == "b1" after merge, and boundary tabs survive intact
        sm_kind = K.Session(kind="merge")
        sm_kind.apply({
            "op": "merge",
            "doc_a": "\t\n# lead\tcomment\t\n. a=1  from=lab\n# tail\tcomment\t\n\t",
            "doc_b": ". b=2  from=ward\n# b_tail\t",
        })
        self.assertEqual(sm_kind.kind, "b1")
        sm_kind.close()
        ren_k = sm_kind.render()
        self.assertIn("# --- source A ---\n\t\n# lead\tcomment\t\n. a=1  from=lab\n# tail\tcomment\t\n\t\n\n# --- source B ---", ren_k)
        self.assertIn("# b_tail\t\n\n# --- merged ---", ren_k)
        ok_k, failed_k = doc_passes(sm_kind)
        self.assertTrue(ok_k, f"{failed_k}\n{ren_k}")

        # 7. same-line ?x + resolve x in pre-merge requires a strictly later closure (c > onset)
        sm_same = K.Session()
        m_same = sm_same.apply({
            "op": "merge",
            "doc_a": ". seed_tok=1  from=lab\n: resolve x  was=U  now=T  from=1  why=ok  ?x",
            "doc_b": ". y=1  from=ward",
        })
        self.assertIn("x", sm_same.open_obligations()["open_void"])
        with self.assertRaises(K.KernelError) as cm_same:
            sm_same.close()
        self.assertEqual(cm_same.exception.code, K.E_OPEN_VOID)
        sm_same.apply({"op": "obstruct", "tag": "x", "evidence": [m_same], "note": "closed_strictly_later"})
        sm_same.close()
        ok_same, failed_same = doc_passes(sm_same)
        self.assertTrue(ok_same, f"{failed_same}\n{sm_same.render()}")

    def test_compound_delete_verbs_init_false_resolve_seen_standalone_merge_and_backref(self):
        # 1. hyphenated/compound & multi-word deletion verbs ('delete sample-id', 'drop row') fail closed in act & G6
        for bad_v in (
            {"op": "act", "verb": "delete sample-id"},
            {"op": "act", "verb": "drop row"},
            {"op": "act", "verb": "erase item-1"},
            {"op": "act", "verb": "purge_cache"},
            {"op": "act", "verb": "discard_entry"},
            {"op": "observe", "tag": "delete_sample-id", "value": "1", "source": "lab"},
            {"op": "merge", "doc_a": "> delete_sample-id\n. x=1  from=lab", "doc_b": ". y=1  from=ward"},
            {"op": "merge", "doc_a": "> drop_row\n. x=1  from=lab", "doc_b": ". y=1  from=ward"},
            {"op": "merge", "doc_a": '. "drop row"\n. x=1  from=lab', "doc_b": ". y=1  from=ward"},
        ):
            self.assert_atomic_rejection(K.Session(), bad_v, K.E_NULL_VALUE)
        for raw_bad_g6 in ("> delete_sample-id\n. x=1", "> drop_row\n. x=1", '. __backref__=none'):
            ok_g6_r9, _ = gates.g6_retraction_form(raw_bad_g6, "meta")
            self.assertFalse(ok_g6_r9, raw_bad_g6)
        # Positive check: non-action keyed slot 'drop_observed=day_3' remains valid (v1 compatibility)
        s_drop_ok = K.Session()
        s_drop_ok.apply({"op": "observe", "tag": "drop_observed", "value": "day_3", "source": "lab"})
        s_drop_ok.close()
        self.assertTrue(doc_passes(s_drop_ok)[0])

        # 2. Session(ops=...) / internal state kwargs are init=False on the public constructor
        s_tmp = K.Session()
        s_tmp.apply({"op": "query", "tag": "x"})
        with self.assertRaises(TypeError):
            K.Session(ops=list(s_tmp.ops))  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            K.Session(_closed=True)  # type: ignore[call-arg]

        # 3. successful resolve(tag='x') counts as a prior mention of 'x' for subsequent retract('x')
        s_res = K.Session()
        o_other = s_res.apply({"op": "observe", "tag": "assay", "value": "neg", "source": "lab"})
        s_res.apply({"op": "resolve", "tag": "x", "to": "F", "evidence": [o_other], "why": "ruled_out"})
        s_res.apply({"op": "retract", "tag": "x", "value": "stale_claim"})
        s_res.close()
        ok_res, failed_res = doc_passes(s_res)
        self.assertTrue(ok_res, f"{failed_res}\n{s_res.render()}")

        # 4. doc_a cannot mask standalone G7 or G5 errors inside independent doc_b
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ". x=1  from=lab",
                "doc_b": ". x!=1\n: resolve x  was=C  now=T  from=1  why=ok",
            },
            K.E_UNGROUNDED,
        )
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ". x=1  from=lab",
                "doc_b": ". x!=1  from=ward\n: resolve x  was=C  now=T  from=1  why=masked_by_a",
            },
            K.E_NOT_OPEN,
        )

        # 5. invalid from_labels in merge/G5, literal __backref__, and extra resolve slots
        self.assert_atomic_rejection(
            K.Session(),
            {"op": "merge", "doc_a": ". x=1  from=-1", "doc_b": ". y=1  from=ward"},
            K.E_BAD_OP,
        )
        self.assert_atomic_rejection(
            K.Session(),
            {"op": "merge", "doc_a": ". __backref__=none", "doc_b": ". y=1  from=ward"},
            K.E_NULL_VALUE,
        )
        self.assert_atomic_rejection(
            K.Session(),
            {"op": "merge", "doc_a": ". __backref__=1  from=lab", "doc_b": ". y=1  from=ward"},
            K.E_BAD_OP,
        )
        # Genuine `{1}` parser backref still passes G6 cleanly
        ok_real_br, _ = gates.g6_retraction_form(". x=1  from=lab\n: {1}  y=2  from=1", "meta")
        self.assertTrue(ok_real_br)
        ok_bad_g5_lab, _ = gates.g5_resolve_integrity(": ?x\n: resolve x  was=U  now=T  from=-1  why=ok", "meta")
        self.assertFalse(ok_bad_g5_lab)
        # extra keyed slot on pre-merge resolve rejected with E_BAD_OP
        self.assert_atomic_rejection(
            K.Session(),
            {
                "op": "merge",
                "doc_a": ": ?x\n: resolve x  was=U  now=T  from=1  why=ok  extra=5",
                "doc_b": ". y=1  from=ward",
            },
            K.E_BAD_OP,
        )

    def test_quoted_padded_delete_void_g6_backref_coexistence_immutability_and_repair(self):
        # 1. quoted deletion verb with inner whitespace ('" delete "', '" drop row "') rejected as E_NULL_VALUE
        for qv in ('" delete "', '" drop row "', '"  remove_item  "'):
            self.assert_atomic_rejection(
                K.Session(),
                {"op": "act", "verb": qv},
                K.E_NULL_VALUE,
            )

        # 2. raw/merge void slot with deletion identifier (': ?delete_row') fails G6 while normal ': ?probe' passes
        self.assertFalse(gates.g6_retraction_form(": ?delete_row", "meta")[0])
        self.assertTrue(gates.g6_retraction_form(": ?probe  hint=ok", "meta")[0])
        self.assert_atomic_rejection(
            K.Session(),
            {"op": "merge", "doc_a": ": ?delete_row\n. x=1  from=lab", "doc_b": ". y=1  from=ward"},
            K.E_NULL_VALUE,
        )

        # 3. genuine `{1}` backref on the same line as `y=seen__backref__marker` is accepted cleanly
        sm_br = K.Session()
        sm_br.apply({
            "op": "merge",
            "doc_a": ". x=1  from=lab\n: {1}  y=seen__backref__marker  from=1",
            "doc_b": ". z=2  from=ward",
        })
        sm_br.close()
        ok_br, failed_br = doc_passes(sm_br)
        self.assertTrue(ok_br, f"{failed_br}\n{sm_br.render()}")

        # 4. Session.ops is an immutable tuple of deeply frozen records and closed render() is immutable
        s_imm = K.Session()
        s_imm.apply({"op": "observe", "tag": "x", "value": 1, "source": "lab"})
        s_imm.apply({"op": "act", "verb": "step", "params": {"p": 0}})
        self.assertIsInstance(s_imm.ops, tuple)
        with self.assertRaises(AttributeError):
            s_imm.ops.clear()  # type: ignore[attr-defined]
        with self.assertRaises(TypeError):
            s_imm.ops[0].fields["value"] = "none"  # type: ignore[index]
        with self.assertRaises(TypeError):
            s_imm.ops[1].fields["params"]["p"] = "none"  # type: ignore[index]
        s_imm.close()
        expected_rendered = s_imm.render()
        self.assertEqual(s_imm.render(), expected_rendered)
        self.assertTrue(doc_passes(s_imm)[0])

        # 5. gates.repair_provenance preserves mixed numeric + external label citations (`from=2,lab` & `from=lab,2`)
        bad_mix_1 = ". x=1  from=src\n. other=9  from=src\n: x=1  from=2,lab"
        rep_1, notes_1 = gates.repair_provenance(bad_mix_1)
        self.assertTrue(notes_1)
        self.assertIn("from=1,2,lab", rep_1)
        self.assertTrue(gates.run_gates(rep_1, "meta")["all_pass"])

        bad_mix_2 = ". x=1  from=src\n. other=9  from=src\n: x=1  from=lab,2"
        rep_2, notes_2 = gates.repair_provenance(bad_mix_2)
        self.assertTrue(notes_2)
        self.assertIn("from=lab,1,2", rep_2)
        self.assertTrue(gates.run_gates(rep_2, "meta")["all_pass"])

    def test_hyphen_delete_nbsp_rebase_repair_value_keep_slot_isolation_and_post_close_freeze(self):
        import pickle

        # 1. hyphen/dot deletion verbs ('delete-row', 'drop-row', 'remove.item') fail closed in act, observe tag, merge, & G6
        for bad_h in (
            {"op": "act", "verb": "delete-row"},
            {"op": "act", "verb": '"delete-row"'},
            {"op": "act", "verb": "drop-row"},
            {"op": "act", "verb": "erase.entry"},
            {"op": "observe", "tag": "delete-row", "value": 1, "source": "lab"},
            {"op": "merge", "doc_a": "> delete-row\n. x=1  from=lab", "doc_b": ". y=1  from=ward"},
        ):
            self.assert_atomic_rejection(K.Session(), bad_h, K.E_NULL_VALUE)
        self.assertFalse(gates.g6_retraction_form("> delete-row\n. x=1", "meta")[0])

        # 2. NBSP `\u00a0from=1` inside an unquoted slot value in doc_b is NEVER rewritten by from= rebasing
        sm_nbsp = K.Session()
        sm_nbsp.apply({
            "op": "merge",
            "doc_a": ". a=1  from=lab",
            "doc_b": ". b=1  from=ward\n: memo=left\u00a0from=1  from=1",
        })
        sm_nbsp.close()
        ren_nbsp = sm_nbsp.render()
        self.assertIn(": memo=left\u00a0from=1  from=2", ren_nbsp)
        ok_nbsp, failed_nbsp = doc_passes(sm_nbsp)
        self.assertTrue(ok_nbsp, f"{failed_nbsp}\n{ren_nbsp}")

        # 3. repair_provenance keeps existing value-justified citations when adding missing tag citations
        val_and_tag = ". x=red  from=src\n. metric=42  from=src\n: x=42  from=2,lab"
        rep_vt, notes_vt = gates.repair_provenance(val_and_tag)
        self.assertTrue(notes_vt)
        self.assertIn("from=1,2,lab", rep_vt)
        self.assertTrue(gates.run_gates(rep_vt, "meta")["all_pass"], rep_vt)

        # 4. _Emitted uses slots=True (no __dict__ / vars()) & detached copies; deepcopy/pickle succeed
        s_slot = K.Session()
        s_slot.apply({"op": "observe", "tag": "x", "value": 1, "source": "lab", "lvl": 2})
        rec0 = s_slot.ops[0]
        with self.assertRaises(TypeError):
            vars(rec0)
        object.__setattr__(rec0, "lvl", 99)
        self.assertEqual(s_slot.ops[0].lvl, 2)
        s_slot.close()
        # 5. closed Session rejects any attribute mutation (including s.kind = 'b1')
        with self.assertRaises(K.KernelError) as cm_kind_post:
            s_slot.kind = "b1"
        self.assertEqual(cm_kind_post.exception.code, K.E_BAD_OP)
        self.assertEqual(s_slot.kind, "meta")
        # Deepcopy and pickle round-trip cleanly
        s_dc = copy.deepcopy(s_slot)
        s_pk = pickle.loads(pickle.dumps(s_slot))
        self.assertEqual(s_dc.render(), s_slot.render())
        self.assertEqual(s_pk.render(), s_slot.render())
        self.assertTrue(doc_passes(s_dc)[0])

    def test_void_nullish_corpus_option_key_repair_spans_and_delattr_lock(self):
        import pickle

        # 1. ': ?none' / query(tag='none'|'deleted') rejected in both IR and G6, while shipped corpus
        #    option-key (`v1_026_0` `none=stale_reads`) and positional (`a_0055_v1_001_0` `undefined`) lines remain valid:
        for v_null in ("none", "None", "null", "nil", "undefined", "deleted", "__deleted__"):
            self.assert_atomic_rejection(K.Session(), {"op": "query", "tag": v_null}, K.E_NULL_VALUE)
            self.assertFalse(gates.g6_retraction_form(f": ?{v_null}", "meta")[0], v_null)
            self.assert_atomic_rejection(
                K.Session(),
                {"op": "merge", "doc_a": f": ?{v_null}\n. x=1  from=lab", "doc_b": ". y=1  from=ward"},
                K.E_NULL_VALUE,
            )
        self.assertTrue(gates.g6_retraction_form(". evaluation  sync_repair=+15ms  async=+0ms  none=stale_reads", "meta")[0])
        self.assertTrue(gates.g6_retraction_form('. finding  "proprietary information" undefined  "related to project" expansive', "meta")[0])
        s_opt_key = K.Session()
        o_k1 = s_opt_key.apply({"op": "observe", "tag": "none", "value": "stale_reads", "source": "lab"})
        o_k2 = s_opt_key.apply({"op": "observe", "tag": "none", "value": "stale_reads", "rail_hint": "F", "source": "ward"})
        s_opt_key.apply({"op": "resolve", "tag": "none", "to": "T", "evidence": [o_k1, o_k2], "why": "measured"})
        s_opt_key.close()
        self.assertTrue(doc_passes(s_opt_key)[0])

        # 2. repair_provenance NEVER rewrites `from=...` embedded after `\t` inside a slot value (`note=left\tfrom=2`)
        b2_doc = ". x=1  from=src\n. other=9  from=src\n: x=1  note=left\tfrom=2  from=2,lab"
        rep_b2, notes_b2 = gates.repair_provenance(b2_doc)
        self.assertTrue(notes_b2)
        self.assertIn(": x=1  note=left\tfrom=2  from=1,2,lab", rep_b2)
        self.assertTrue(gates.run_gates(rep_b2, "meta")["all_pass"], rep_b2)

        # 3. _lines_containing strips ONLY real `from=` tokens, preserving quoted `metric="from=42"` evidence on line 2
        b3_doc = '. x=red  from=src\n. metric="from=42"  from=1\n: x=42  from=2'
        rep_b3, notes_b3 = gates.repair_provenance(b3_doc)
        self.assertTrue(notes_b3)
        self.assertIn(": x=42  from=1,2", rep_b3)
        self.assertTrue(gates.run_gates(rep_b3, "meta")["all_pass"], rep_b3)

        # Verify citation-index anti-false-link directly on value_findings (`from=42` on line 43 is NOT evidence for `42` on line 42)
        no_false_link = (
            "\n".join(f". filler_{i}=ok  from=src" for i in range(41))
            + "\n. real_meas=42  from=src\n. ref_only=ok  from=42\n: fresh_res=42  from=43"
        )
        pl_nfl = gates.parsed_lines(no_false_link)
        self.assertEqual(gates.provenance_findings(pl_nfl), [])
        vf_nfl = gates.value_findings(pl_nfl)
        self.assertEqual(len(vf_nfl), 1)
        self.assertFalse(vf_nfl[0]["ok"])
        self.assertFalse(gates.g9_provenance(no_false_link, "meta")[0])

        # 4. `del s.kind` (and `vars(s)` / `del s._closed`) blocked on both open and closed merge/non-merge Sessions
        sm_del = K.Session()
        sm_del.apply({"op": "merge", "doc_a": ". a=1  from=lab", "doc_b": ". b=2  from=ward"})
        with self.assertRaises(TypeError):
            vars(sm_del)
        with self.assertRaises(K.KernelError) as cm_del_open:
            del sm_del.kind
        self.assertEqual(cm_del_open.exception.code, K.E_BAD_OP)
        self.assertEqual(sm_del.kind, "b1")
        sm_del.close()
        with self.assertRaises(K.KernelError) as cm_del_closed:
            del sm_del.kind
        self.assertEqual(cm_del_closed.exception.code, K.E_BAD_OP)
        with self.assertRaises(K.KernelError):
            del sm_del._closed
        self.assertEqual(sm_del.kind, "b1")
        self.assertTrue(doc_passes(sm_del)[0])
        sm_pk = pickle.loads(pickle.dumps(sm_del))
        self.assertEqual(sm_pk.kind, "b1")
        self.assertEqual(sm_pk.render(), sm_del.render())
        with self.assertRaises(K.KernelError):
            del sm_pk.kind

    def test_copy_isolation_setstate_guard_positional_g6_literal_backref_g7_and_crlf_repair(self):
        # 1. Shallow copy (`copy.copy(s)`) produces a fully isolated Session with exact anchor line numbers
        s_orig = K.Session()
        s_copy = copy.copy(s_orig)
        s_copy.apply({"op": "observe", "tag": "b", "value": "ok", "source": "lab"})
        a_orig = s_orig.apply({"op": "observe", "tag": "a", "value": "ok", "source": "lab"})
        s_orig.apply({"op": "infer", "tag": "a", "value": "ok", "evidence": [a_orig]})
        s_orig.close()
        self.assertIn(": a=ok  from=1", s_orig.render())
        ok_cp, failed_cp = doc_passes(s_orig)
        self.assertTrue(ok_cp, f"{failed_cp}\n{s_orig.render()}")
        # Mutating __getstate__() dict never mutates the live Session
        st_leak = s_orig.__getstate__()
        st_leak["_ops"].clear()
        self.assertEqual(len(s_orig.ops), 2)

        # 2. __setstate__ cannot overwrite an initialized Session and always re-verifies closed render cache
        with self.assertRaises(K.KernelError) as cm_ss_live:
            s_orig.__setstate__({"doc_id": "tampered", "kind": "meta", "schema_name": "doc", "_closed": True})
        self.assertEqual(cm_ss_live.exception.code, K.E_BAD_OP)
        u_fresh = K.Session.__new__(K.Session)
        forged_state = s_orig.__getstate__()
        forged_state["_closed_render"] = ". smuggled=none"
        u_fresh.__setstate__(forged_state)
        self.assertEqual(u_fresh.render(), s_orig.render())
        self.assertNotIn("smuggled=none", u_fresh.render())
        sm_base_ss = K.Session()
        sm_base_ss.apply({"op": "merge", "doc_a": ". x=1  from=lab", "doc_b": ". y=1  from=ward"})
        u_bad = K.Session.__new__(K.Session)
        bad_open_con = sm_base_ss.__getstate__()
        bad_open_con["_merge_sections"] = (". x=none", ". y=1  from=ward", ". x=1^T\n. y=1^T")
        with self.assertRaises(K.KernelError) as cm_ss_g6:
            u_bad.__setstate__(bad_open_con)
        self.assertEqual(cm_ss_g6.exception.code, K.E_NULL_VALUE)
        self.assertFalse(hasattr(u_bad, "_ops"))
        with self.assertRaises(K.KernelError) as cm_uninit_ren:
            u_bad.render()
        self.assertEqual(cm_uninit_ren.exception.code, K.E_BAD_OP)
        u_bad.__setstate__(sm_base_ss.__getstate__())
        self.assertEqual(u_bad.render(), sm_base_ss.render())

        # 3. G6 distinguishes action verb (slot 0 on `>`) from positional arguments, and rejects Cf-empty positional slots
        self.assertTrue(gates.g6_retraction_form("> inspect undefined", "meta")[0])
        self.assertFalse(gates.g6_retraction_form("> undefined", "meta")[0])
        self.assertFalse(gates.g6_retraction_form(". \u200b", "meta")[0])
        self.assertFalse(gates.g6_retraction_form('. "\u200b"', "meta")[0])

        # 4. Raw G7/G3/G9 only skip genuine `{N}` backrefs, catching literal `__backref__=v^F` ungrounded rails
        self.assertFalse(gates.g7_rail_sanity(". __backref__=v^F", "meta")[0])
        self.assertFalse(gates.g3_con_discipline(". __backref__=v^C", "meta")[0])
        self.assertTrue(gates.g7_rail_sanity(". x=1  from=lab\n: {1}  y=2  from=1", "meta")[0])

        # 5. repair_provenance preserves CRLF (`\r\n`) and surrounding whitespace outside numeric `from=` tokens
        crlf_doc = ". x=1  from=src\r\n. other=9  from=src\r\n: x=1  from=2\r\n"
        rep_crlf, notes_crlf = gates.repair_provenance(crlf_doc)
        self.assertTrue(notes_crlf)
        self.assertEqual(rep_crlf, ". x=1  from=src\r\n. other=9  from=src\r\n: x=1  from=1,2\r\n")

    def test_setstate_g8_replay_legacy_d945874_pickle_merge_tab_data_nbsp_distinct_and_self_cite_gates(self):
        # 1. Session.__setstate__ and close() recompute G8 merge replay and reject forged merged sections
        sm_ok = K.Session()
        sm_ok.apply({"op": "merge", "doc_a": ". a=ok  from=lab", "doc_b": ". b=ok  from=ward"})
        st_tamper_m = sm_ok.__getstate__()
        st_tamper_m["_merge_sections"] = (". a=ok  from=lab", ". b=ok  from=ward", ". a=ok^T")
        u_tamper_m = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_g8_ss:
            u_tamper_m.__setstate__(st_tamper_m)
        self.assertEqual(cm_g8_ss.exception.code, K.E_BAD_OP)

        # 2. Legacy d945874 Session state dicts (`ops` key, `_con_since`, `line_num=None`) restore without losing ops
        legacy_em = K._Emitted.__new__(K._Emitted)
        legacy_em.__setstate__({
            "kind": "act",
            "anchor": "#a1",
            "fields": {"verb": "step", "params": {}, "reason": None},
            "lvl": 1,
            "line_num": None,
        })
        legacy_open_dict = {
            "doc_id": "legacy_doc",
            "kind": "meta",
            "schema_name": "doc",
            "ops": [legacy_em],
            "_joined": {},
            "_per_level": {},
            "_counters": {"act": 1},
            "_anchors": {"#a1": 0},
            "_tag_seen": {},
            "_con_since": {},
            "_void_since": {},
            "_closed_at": {},
            "_events": [],
            "_defining": {},
            "_schema_fields": [],
            "_merge_sections": None,
            "_closed": False,
        }
        s_leg_open = K.Session.__new__(K.Session)
        s_leg_open.__setstate__(legacy_open_dict)
        self.assertEqual(len(s_leg_open.ops), 1)
        o_after = s_leg_open.apply({"op": "observe", "tag": "x", "value": "ok", "source": "lab"})
        s_leg_open.apply({"op": "infer", "tag": "x", "value": "ok", "evidence": [o_after]})
        s_leg_open.close()
        self.assertIn("> step\n. x=ok  from=lab\n: x=ok  from=2", s_leg_open.render())
        self.assertTrue(doc_passes(s_leg_open)[0])

        s_leg_closed = K.Session.__new__(K.Session)
        s_leg_closed.__setstate__({**legacy_open_dict, "_closed": True})
        self.assertEqual(s_leg_closed.render(), "> step")
        self.assertTrue(doc_passes(s_leg_closed)[0])

        # 3. Intra-slot `\tfrom=1` inside merge `doc_b` is preserved as slot value data (never fabricated into a citation)
        for doc_b_tab in (". msg=left\tfrom=1  from=ward", ". seed=1  from=ward\n. msg=left\tfrom=1  from=ward"):
            sm_td = K.Session()
            sm_td.apply({"op": "merge", "doc_a": ". a=1  from=lab", "doc_b": doc_b_tab})
            sm_td.close()
            self.assertIn(". msg=left\tfrom=1  from=ward", sm_td.render())
            ok_td, failed_td = doc_passes(sm_td)
            self.assertTrue(ok_td, f"{failed_td}\n{sm_td.render()}")

        # 4. `_v()` preserves U+00A0 (`"A\u00a0B"` != `"A_B"`), matching d945874 lossless distinction
        s_nbsp_v = K.Session()
        s_nbsp_v.apply({"op": "observe", "tag": "v_nbsp", "value": "A\u00a0B", "source": "lab"})
        s_nbsp_v.apply({"op": "observe", "tag": "v_under", "value": "A_B", "source": "lab"})
        s_nbsp_v.close()
        ren_nbsp_v = s_nbsp_v.render()
        self.assertIn(". v_nbsp=A\u00a0B  from=lab", ren_nbsp_v)
        self.assertIn(". v_under=A_B  from=lab", ren_nbsp_v)
        self.assertNotEqual(K._v("A\u00a0B"), K._v("A_B"))
        self.assertTrue(doc_passes(s_nbsp_v)[0])

        # 5. Standalone gates reject self-citations, forward citations, and dangling line citations on both G7 and G9
        for bad_self_cite in (". x!=v  from=1", ". x!=v  from=99", ". x=v  from=1", ": x=v  from=1", "! obstruction x  from=1"):
            res_sc = gates.run_gates(bad_self_cite, "meta")
            self.assertFalse(res_sc["all_pass"], bad_self_cite)
        self.assertFalse(gates.g7_rail_sanity(". x!=v  from=1", "meta")[0])
        self.assertFalse(gates.g9_provenance(". x!=v  from=1", "meta")[0])

    def test_spec_14_4_semantic_value_scope_lvl_metadata_exclusion_and_legacy_restated_query_restore(self):
        # 1. SPEC.md §14.4 characterization: closed Session guarantees G1..G8 + lexical G9 (`provenance_findings`),
        #    while semantic measurement-token overlap (`value_findings`) is explicitly outside kernel scope:
        s_sem = K.Session()
        s_sem.apply({"op": "observe", "tag": "measured", "value": "42", "source": "lab"})
        o_ctrl = s_sem.apply({"op": "observe", "tag": "control", "value": "ok", "source": "lab"})
        s_sem.apply({"op": "infer", "tag": "result", "value": "42", "evidence": [o_ctrl]})
        s_sem.close()
        ren_sem = s_sem.render()
        g_sem = gates.run_gates(ren_sem, s_sem.kind)
        self.assertEqual(g_sem["failed"], ["G9"])
        pl_sem = gates.parsed_lines(ren_sem)
        self.assertEqual([f for f in gates.provenance_findings(pl_sem) if not f["ok"]], [])
        self.assertEqual(len([f for f in gates.value_findings(pl_sem) if not f["ok"]]), 1)

        # 2. Structural index metadata (`lvl=42`, `{42}`, `from=42`) NEVER counts as measurement evidence `42`
        for meta_line in (
            ". control=ok  from=lab  lvl=42",
            ": {42}  control=ok  from=1",
        ):
            doc_meta = f". measured=42  from=lab\n{meta_line}\n: result=42  from=2"
            pl_m = gates.parsed_lines(doc_meta)
            vf_m = gates.value_findings(pl_m)
            self.assertEqual(len(vf_m), 1, meta_line)
            self.assertFalse(vf_m[0]["ok"], meta_line)
            self.assertFalse(gates.g9_provenance(doc_meta, "meta")[0], meta_line)

        # 3. Legacy d945874 session with `query(x) -> obstruct(x) -> query(x)` (where d945874 overwrote `_void_since["x"]=2`)
        #    reconstructs first onset `0` from the op sequence and closes cleanly:
        em_q1 = K._Emitted.__new__(K._Emitted)
        em_q1.__setstate__({"kind": "query", "anchor": "#q1", "fields": {"tag": "x", "hint": "h1", "conf_range": None}, "lvl": 1, "line_num": None})
        em_b1 = K._Emitted.__new__(K._Emitted)
        em_b1.__setstate__({"kind": "obstruct", "anchor": "#b1", "fields": {"tag": "x", "evidence": ["#q1"], "note": "pending"}, "lvl": 1, "line_num": None})
        em_q2 = K._Emitted.__new__(K._Emitted)
        em_q2.__setstate__({"kind": "query", "anchor": "#q2", "fields": {"tag": "x", "hint": "h2", "conf_range": None}, "lvl": 1, "line_num": None})
        leg_restated = {
            "doc_id": "leg_q",
            "kind": "meta",
            "schema_name": "doc",
            "ops": [em_q1, em_b1, em_q2],
            "_joined": {},
            "_per_level": {},
            "_counters": {"query": 2, "obstruct": 1},
            "_anchors": {"#q1": 0, "#b1": 1, "#q2": 2},
            "_tag_seen": {},
            "_con_since": {},
            "_void_since": {"x": 2},
            "_closed_at": {"x": 1},
            "_events": [],
            "_defining": {},
            "_schema_fields": [],
            "_merge_sections": None,
            "_closed": True,
        }
        s_leg_rq = K.Session.__new__(K.Session)
        s_leg_rq.__setstate__(leg_restated)
        self.assertEqual(s_leg_rq.open_obligations()["open_void"], [])
        self.assertTrue(doc_passes(s_leg_rq)[0])

    def test_restore_resolve_rail_legacy_merge_rebase_schema_name_copy_and_repair_label_order(self):
        import pickle

        # 1. Restoring a Session whose resolve op carries `why="ok^C"` fails closed with E_BAD_OP on both open and closed states,
        #    and `_verify_surface_gates` tracks explicit `^C` rails on `resolve` lines identically to `gates.g3_con_discipline`:
        em_q = K._Emitted.__new__(K._Emitted)
        em_q.__setstate__({"kind": "query", "anchor": "#q1", "fields": {"tag": "x", "hint": None, "conf_range": None}, "lvl": 1, "line_num": None})
        em_r_con = K._Emitted.__new__(K._Emitted)
        em_r_con.__setstate__({
            "kind": "resolve",
            "anchor": "#r1",
            "fields": {"tag": "x", "was": "U", "now": "T", "evidence": ["#q1"], "why": "ok^C"},
            "lvl": 1,
            "line_num": None,
        })
        for closed_flag in (False, True):
            u_rcon = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_rcon:
                u_rcon.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": [em_q, em_r_con], "_closed": closed_flag})
            self.assertEqual(cm_rcon.exception.code, K.E_BAD_OP)
            self.assertFalse(hasattr(u_rcon, "_ops"))
        s_vsg = K.Session()
        with self.assertRaises(K.KernelError) as cm_vsg:
            s_vsg._verify_surface_gates(": ?x\n: resolve x  was=U  now=T  from=1  why=ok^C", check_closure=True)
        self.assertEqual(cm_vsg.exception.code, K.E_OPEN_CON)
        self.assertFalse(gates.g3_con_discipline(": ?x\n: resolve x  was=U  now=T  from=1  why=ok^C", "meta")[0])

        # 2. Legacy d945874 merge Session (without `_b_from_rebased`) rebases `doc_b` numeric `from=` citations exactly once:
        em_m_leg = K._Emitted.__new__(K._Emitted)
        em_m_leg.__setstate__({"kind": "merge", "anchor": "#m1", "fields": {"n_tags": 2}, "lvl": 1, "line_num": None})
        leg_merge_state = {
            "doc_id": "leg_m",
            "kind": "b1",
            "schema_name": "doc",
            "ops": [em_m_leg],
            "_merge_sections": (". a=1  from=lab", ". b=1  from=ward\n: b=1  from=1", ". a=merged^T\n. b=merged^T"),
            "_closed": True,
        }
        s_leg_m = K.Session.__new__(K.Session)
        s_leg_m.__setstate__(leg_merge_state)
        self.assertIn("# --- source B ---\n. b=1  from=ward\n: b=1  from=2\n", s_leg_m.render())
        self.assertTrue(doc_passes(s_leg_m)[0])
        # Re-copying / re-pickling preserves `from=2` without double-rebasing:
        for s_re in (copy.copy(s_leg_m), copy.deepcopy(s_leg_m), pickle.loads(pickle.dumps(s_leg_m))):
            self.assertEqual(s_re.render(), s_leg_m.render())
            self.assertTrue(doc_passes(s_re)[0])
        # Forged `_b_from_rebased=True` with cross-section `from=1` into `doc_a` is rejected:
        u_forged_reb = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_freb:
            u_forged_reb.__setstate__({**leg_merge_state, "_b_from_rebased": True})
        self.assertEqual(cm_freb.exception.code, K.E_BAD_ANCHOR)

        # 3. `copy.copy`, `copy.deepcopy`, and `pickle` preserve user-updated `Session.schema_name` after `schema_extend`:
        s_sn = K.Session()
        s_sn.apply({"op": "schema_extend", "name": "A", "fields": ["x"]})
        s_sn.schema_name = "B"
        s_sn_cp = copy.copy(s_sn)
        s_sn_dc = copy.deepcopy(s_sn)
        s_sn_pk = pickle.loads(pickle.dumps(s_sn))
        for cand_s in (s_sn, s_sn_cp, s_sn_dc, s_sn_pk):
            self.assertEqual(cand_s.schema_name, "B")
            cand_s.apply({"op": "schema_extend", "fields": ["x", "y"]})
            cand_s.close()
            self.assertIn("~ schema B  fields=x,y  lvl=1", cand_s.render())
            self.assertTrue(doc_passes(cand_s)[0])

        # 4. `repair_provenance` preserves external label positions, multiplicity, and inter-token whitespace/tabs:
        multi_from_doc = ". x=1  from=src\n. other=9  from=src\n: x=1  from=2,A  from=B  from=2,C"
        rep_mf, notes_mf = gates.repair_provenance(multi_from_doc)
        self.assertTrue(notes_mf)
        self.assertEqual(rep_mf, ". x=1  from=src\n. other=9  from=src\n: x=1  from=1,2,A  from=B  from=C")
        pl_mf = gates.parsed_lines(rep_mf)
        self.assertEqual(pl_mf[-1].from_refs, [1, 2])
        self.assertEqual(pl_mf[-1].from_labels, ["A", "B", "C"])
        self.assertTrue(gates.run_gates(rep_mf, "meta")["all_pass"])

        dup_from_doc = ". x=1  from=src\n. other=9  from=src\n: x=1 | from=A,2,A   from=B | from=2,A"
        rep_df, notes_df = gates.repair_provenance(dup_from_doc)
        self.assertTrue(notes_df)
        self.assertEqual(rep_df, ". x=1  from=src\n. other=9  from=src\n: x=1 | from=A,1,2,A   from=B | from=A")
        pl_df = gates.parsed_lines(rep_df)
        self.assertEqual(pl_df[-1].from_refs, [1, 2])
        self.assertEqual(pl_df[-1].from_labels, ["A", "A", "B", "A"])
        self.assertTrue(gates.run_gates(rep_df, "meta")["all_pass"])

        # 5. `from=lab42` provenance label never fabricates measurement evidence `42`, and `_raw_slot_tokens` matches `wcy_parser` across all 919 shipped traces:
        doc_lab42 = ". real_meas=42  from=src\n. ctrl=ok  from=lab42\n: res=42  from=2"
        self.assertFalse(gates.g9_provenance(doc_lab42, "meta")[0])
        root_p = pathlib.Path(ROOT)
        checked_lines = 0
        for jf in sorted((root_p / "data").glob("*.jsonl")) + sorted((root_p / "data_v2").glob("*.jsonl")):
            for raw_row in jf.read_text(encoding="utf-8").splitlines():
                if not raw_row.strip():
                    continue
                t_wcy = json.loads(raw_row).get("wcy_reasoning") or ""
                for pln_c in gates.parsed_lines(t_wcy):
                    self.assertEqual(len(K._raw_slot_tokens(pln_c)), len(pln_c.slots))
                    checked_lines += 1
        self.assertGreater(checked_lines, 5000)

    def test_setstate_value_and_anchor_contracts_repair_token_bounds_dedup_and_from_tabs(self):
        # 1. Legacy/pickle _Emitted recursively freezes nested containers and Session.__setstate__ enforces scalar contracts:
        raw_param_list = [1]
        em_bad_act = K._Emitted.__new__(K._Emitted)
        em_bad_act.__setstate__({
            "kind": "act",
            "anchor": "#a1",
            "fields": {"verb": "step", "params": {"p": raw_param_list}, "reason": None},
            "lvl": 1,
            "line_num": None,
        })
        raw_param_list.append(2)
        self.assertEqual(em_bad_act.fields["params"]["p"], (1,))
        u_bad_act = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_ba:
            u_bad_act.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": [em_bad_act], "_closed": False})
        self.assertEqual(cm_ba.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_ba.exception.op_index, 0)
        self.assertFalse(hasattr(u_bad_act, "_ops"))

        em_null_act = K._Emitted.__new__(K._Emitted)
        em_null_act.__setstate__({
            "kind": "act",
            "anchor": "#a1",
            "fields": {"verb": "step", "params": {"p": None}, "reason": None},
            "lvl": 1,
            "line_num": None,
        })
        u_null_act = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_na:
            u_null_act.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": [em_null_act], "_closed": False})
        self.assertEqual(cm_na.exception.code, K.E_NULL_VALUE)

        # 2. Session.__setstate__ enforces anchor existence, strict precedence, and uniqueness (rejecting with E_BAD_ANCHOR):
        em_o1 = K._Emitted.__new__(K._Emitted)
        em_o1.__setstate__({"kind": "observe", "anchor": "#o1", "fields": {"tag": "x", "value": "1", "rail": "T", "source": "lab", "evidence": []}, "lvl": 1, "line_num": None})
        em_o2 = K._Emitted.__new__(K._Emitted)
        em_o2.__setstate__({"kind": "observe", "anchor": "#o2", "fields": {"tag": "y", "value": "2", "rail": "T", "source": "lab", "evidence": []}, "lvl": 1, "line_num": None})
        em_i_ghost = K._Emitted.__new__(K._Emitted)
        em_i_ghost.__setstate__({"kind": "infer", "anchor": "#i1", "fields": {"tag": "x", "value": "1", "rail": "T", "evidence": ["#o1", "#o9"], "conf": None, "source": None}, "lvl": 1, "line_num": None})
        em_i_fwd = K._Emitted.__new__(K._Emitted)
        em_i_fwd.__setstate__({"kind": "infer", "anchor": "#i1", "fields": {"tag": "x", "value": "1", "rail": "T", "evidence": ["#o1", "#o2"], "conf": None, "source": None}, "lvl": 1, "line_num": None})
        em_o1_dup = K._Emitted.__new__(K._Emitted)
        em_o1_dup.__setstate__({"kind": "observe", "anchor": "#o1", "fields": {"tag": "y", "value": "2", "rail": "T", "source": "lab", "evidence": []}, "lvl": 1, "line_num": None})
        for bad_ops_seq in ([em_o1, em_i_ghost], [em_o1, em_i_fwd, em_o2], [em_o1, em_o1_dup]):
            u_anc = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_anc:
                u_anc.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": bad_ops_seq, "_closed": False})
            self.assertEqual(cm_anc.exception.code, K.E_BAD_ANCHOR)
            self.assertFalse(hasattr(u_anc, "_ops"))

        # 3. repair_provenance checks measurement token boundaries (`42` does NOT match `1420`):
        sub_num_doc = ". x=42  from=src\n. metric=1420  from=src\n: x=42  from=2"
        rep_sn, notes_sn = gates.repair_provenance(sub_num_doc)
        self.assertTrue(notes_sn)
        self.assertEqual(rep_sn, ". x=42  from=src\n. metric=1420  from=src\n: x=42  from=1")
        self.assertTrue(gates.run_gates(rep_sn, "meta")["all_pass"])

        # 4. repair_provenance emits repaired numeric refs once when multiple numeric-only `from=` clauses exist:
        dup_num_doc = ". x=1  from=src\n. y=2  from=src\n. z=9  from=src\n: x=1  y=2  from=2  from=3"
        rep_dn, notes_dn = gates.repair_provenance(dup_num_doc)
        self.assertTrue(notes_dn)
        self.assertEqual(rep_dn, ". x=1  from=src\n. y=2  from=src\n. z=9  from=src\n: x=1  y=2  from=1,2,3")
        self.assertTrue(gates.run_gates(rep_dn, "meta")["all_pass"])

        pipe_num_doc = ". x=1  from=src\n. y=2  from=src\n. z=9  from=src\n: x=1 | y=2 | from=2 | from=B | from=3 | lvl=2"
        rep_pn, notes_pn = gates.repair_provenance(pipe_num_doc)
        self.assertTrue(notes_pn)
        self.assertEqual(rep_pn, ". x=1  from=src\n. y=2  from=src\n. z=9  from=src\n: x=1 | y=2 | from=1,2,3 | from=B | lvl=2")
        self.assertTrue(gates.run_gates(rep_pn, "meta")["all_pass"])

        # 5. `_rebase_doc_b_from_refs` preserves horizontal tabs inside comma-separated `from=` items (`from=1,\t2` -> `from=2,\t3`):
        sm_ftab = K.Session()
        sm_ftab.apply({
            "op": "merge",
            "doc_a": ". a=1  from=lab",
            "doc_b": ". b=1  from=ward\n. c=2  from=ward\n: b=1  from=1,\t2",
        })
        sm_ftab.close()
        ren_ftab = sm_ftab.render()
        self.assertIn(": b=1  from=2,\t3", ren_ftab)
        ok_ftab, failed_ftab = doc_passes(sm_ftab)
        self.assertTrue(ok_ftab, f"{failed_ftab}\n{ren_ftab}")

        # 6. Round 18 hardening: canonical merged values in __setstate__, single-pass G9 repair on `. x=red / . m=42 / . c=1420 / : x=42 from=3`,
        #    `lvl=True` rejection across `_rebuild_emitted` & `_Emitted`, exact `op_index` on restored surface rejection, atomic `_Emitted.__setstate__`,
        #    and bounded >4300-digit anchor rejection without ValueError:
        sm_val = K.Session()
        sm_val.apply({"op": "merge", "doc_a": ". a=1  from=lab", "doc_b": ". b=2  from=ward"})
        st_val_tamper = sm_val.__getstate__()
        st_val_tamper["_merge_sections"] = (". a=1  from=lab", ". b=2  from=ward", ". a=tampered^T\n. b=merged^T")
        u_val_tamper = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_vt:
            u_val_tamper.__setstate__(st_val_tamper)
        self.assertEqual(cm_vt.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_vt.exception.op_index, 0)
        self.assertFalse(hasattr(u_val_tamper, "_ops"))

        four_ln_doc = ". x=red  from=src\n. m=42  from=src\n. c=1420  from=src\n: x=42  from=3"
        rep_4l, notes_4l = gates.repair_provenance(four_ln_doc)
        self.assertTrue(notes_4l)
        self.assertEqual(rep_4l, ". x=red  from=src\n. m=42  from=src\n. c=1420  from=src\n: x=42  from=1,2")
        self.assertTrue(gates.run_gates(rep_4l, "meta")["all_pass"], rep_4l)

        substr_only_doc = ". x=red  from=src\n. c=1420  from=src\n: x=42  from=2"
        self.assertEqual(gates.value_findings(gates.parsed_lines(substr_only_doc)), [])
        self.assertFalse(gates.g9_provenance(substr_only_doc, "meta")[0], substr_only_doc)
        rep_so, notes_so = gates.repair_provenance(substr_only_doc)
        self.assertTrue(notes_so)
        self.assertEqual(rep_so, ". x=red  from=src\n. c=1420  from=src\n: x=42  from=1")
        self.assertTrue(gates.g9_provenance(rep_so, "meta")[0], rep_so)

        with self.assertRaises(K.KernelError) as cm_rb_lvl:
            K._rebuild_emitted("act", "#a1", {"verb": "step", "params": {}, "reason": None}, True, None)
        self.assertEqual(cm_rb_lvl.exception.code, K.E_BAD_OP)
        with self.assertRaises(K.KernelError) as cm_rb_kind:
            K._rebuild_emitted("unknown_op", "#x1", {}, 1, None)
        self.assertEqual(cm_rb_kind.exception.code, K.E_BAD_OP)

        em_probe = K._Emitted.__new__(K._Emitted)
        em_probe.__setstate__({"kind": "act", "anchor": "#a1", "fields": {"verb": "?probe", "params": {}, "reason": None}, "lvl": 1, "line_num": None})
        u_probe = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_prb:
            u_probe.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": [em_probe], "_closed": False})
        self.assertEqual(cm_prb.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_prb.exception.op_index, 0)

        em_retry = K._Emitted.__new__(K._Emitted)
        with self.assertRaises(K.KernelError) as cm_em_bad:
            em_retry.__setstate__({"kind": "act", "anchor": "#a1", "fields": {1: "bad"}, "lvl": 1, "line_num": None})
        self.assertEqual(cm_em_bad.exception.code, K.E_BAD_OP)
        self.assertFalse(hasattr(em_retry, "kind"))
        em_retry.__setstate__({"kind": "act", "anchor": "#a1", "fields": {"verb": "step", "params": {}, "reason": None}, "lvl": 1, "line_num": None})
        self.assertEqual(em_retry.kind, "act")

        em_huge_anc = K._Emitted.__new__(K._Emitted)
        em_huge_anc.__setstate__({"kind": "observe", "anchor": "#o" + ("9" * 5000), "fields": {"tag": "x", "value": "1", "rail": "T", "source": "lab", "evidence": []}, "lvl": 1, "line_num": None})
        u_huge_anc = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_ha:
            u_huge_anc.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": [em_huge_anc], "_closed": False})
        self.assertEqual(cm_ha.exception.code, K.E_BAD_ANCHOR)
        self.assertEqual(cm_ha.exception.op_index, 0)

        # 7. Round 19 hardening: `+` deletion schema names (`delete_row+v2`), fixed-lvl op validation (`act(lvl=False)`),
        #    no key-substring citation fabrication (`. sensor42=ok`), cyclic container rejection in `_Emitted`, and 512-bit anchor counter bound in `_emit`:
        for bad_plus_name in ("delete_row+v2", "remove_col+1", "unset+flag"):
            self.assert_atomic_rejection(
                K.Session(),
                {"op": "schema_extend", "name": bad_plus_name, "fields": ["x"]},
                K.E_NULL_VALUE,
            )
            self.assertFalse(gates.g6_retraction_form(f"~ schema {bad_plus_name}  fields=x  lvl=1", "meta")[0])

        s_lvl = K.Session()
        q_lvl = s_lvl.apply({"op": "query", "tag": "ql", "lvl": 1})
        for bad_fixed_lvl_op in (
            {"op": "act", "verb": "step", "lvl": False},
            {"op": "act", "verb": "step", "lvl": True},
            {"op": "act", "verb": "step", "lvl": 2},
            {"op": "query", "tag": "q2", "lvl": False},
            {"op": "query", "tag": "q2", "lvl": 2},
            {"op": "obstruct", "tag": "ql", "evidence": [q_lvl], "lvl": False},
            {"op": "obstruct", "tag": "ql", "evidence": [q_lvl], "lvl": 2},
            {"op": "schema_extend", "name": "doc", "fields": ["ql"], "lvl": False},
            {"op": "schema_extend", "name": "doc", "fields": ["ql"], "lvl": 2},
            {"op": "merge", "doc_a": ". a=1  from=lab", "doc_b": ". b=2  from=ward", "lvl": False},
        ):
            self.assert_atomic_rejection(s_lvl, bad_fixed_lvl_op, K.E_BAD_OP)

        key_substr_doc = ". sensor42=ok  from=src\n. ctrl=ok  from=src\n: result=42  from=2"
        rep_ks, notes_ks = gates.repair_provenance(key_substr_doc)
        self.assertEqual(notes_ks, [])
        self.assertEqual(rep_ks, key_substr_doc)

        cyc_p: list = []
        cyc_p.append(cyc_p)
        em_cyc = K._Emitted.__new__(K._Emitted)
        with self.assertRaises(K.KernelError) as cm_ecyc:
            em_cyc.__setstate__({"kind": "act", "anchor": "#a1", "fields": {"verb": "step", "params": {"p": cyc_p}, "reason": None}, "lvl": 1, "line_num": None})
        self.assertEqual(cm_ecyc.exception.code, K.E_BAD_OP)
        self.assertFalse(hasattr(em_cyc, "kind"))

        import copy as _copy_mod
        max_n = (1 << 512) - 1
        em_max = K._Emitted.__new__(K._Emitted)
        em_max.__setstate__({"kind": "observe", "anchor": f"#o{max_n}", "fields": {"tag": "x", "value": "1", "rail": "T", "source": "lab", "evidence": []}, "lvl": 1, "line_num": None})
        s_max = K.Session.__new__(K.Session)
        s_max.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "ops": [em_max], "_closed": False})
        self.assert_atomic_rejection(s_max, {"op": "observe", "tag": "y", "value": "2", "source": "lab"}, K.E_BAD_OP)
        s_max_cp = _copy_mod.copy(s_max)
        self.assertEqual(s_max_cp.render(), s_max.render())

    def test_round19_preaudit_edge_cases(self):
        # 1. gates.repair_provenance sub-token measurement boundaries (32GB, 10..20, v42 vs 1320, 0.42, sensor32)
        d1, n1 = gates.repair_provenance(
            ". x=red  from=src\n. mem=32GB  from=src\n. ctrl=ok  from=src\n: x=32  from=3"
        )
        self.assertIn(": x=32  from=1,2", d1)
        self.assertEqual(gates.parsed_lines(d1)[-1].from_refs, [1, 2])
        self.assertTrue(gates.g9_provenance(d1, "meta")[0], d1)

        d2, n2 = gates.repair_provenance(
            ". x=red  from=src\n. bounds=10..20  from=src\n. ctrl=ok  from=src\n: x=10  from=3"
        )
        self.assertIn(": x=10  from=1,2", d2)
        self.assertEqual(gates.parsed_lines(d2)[-1].from_refs, [1, 2])
        self.assertTrue(gates.g9_provenance(d2, "meta")[0], d2)

        d3, n3 = gates.repair_provenance(
            ". mem=32GB  from=src\n. ctrl=ok  from=src\n: mem_gb=32  from=2"
        )
        self.assertTrue(len(n3) >= 1)
        self.assertIn(": mem_gb=32  from=1", d3)
        self.assertEqual(gates.parsed_lines(d3)[-1].from_refs, [1])
        self.assertTrue(gates.g9_provenance(d3, "meta")[0], d3)

        d4, _ = gates.repair_provenance(
            ". x=red  from=src\n. mem=32GB  from=src\n. c=1320  from=src\n: x=32  from=2,3"
        )
        self.assertEqual(d4.splitlines()[-1], ": x=32  from=1,2")
        self.assertEqual(gates.parsed_lines(d4)[-1].from_refs, [1, 2])
        self.assertTrue(gates.g9_provenance(d4, "meta")[0], d4)

        d5, _ = gates.repair_provenance(
            ". x=red  from=src\n. mem=32GB  from=src\n. sensor32=ok  from=src\n: x=32  from=2,3"
        )
        self.assertEqual(d5.splitlines()[-1], ": x=32  from=1,2")
        self.assertEqual(gates.parsed_lines(d5)[-1].from_refs, [1, 2])
        self.assertTrue(gates.g9_provenance(d5, "meta")[0], d5)

        d6, _ = gates.repair_provenance(
            ". x=red  from=src\n. m=42  from=src\n. dec=0.42  from=src\n: x=42  from=3"
        )
        self.assertIn(": x=42  from=1,2", d6)
        self.assertEqual(gates.parsed_lines(d6)[-1].from_refs, [1, 2])
        self.assertTrue(gates.g9_provenance(d6, "meta")[0], d6)

        # 2. _op_merge positional reserved keys, pre-merge lvl/conf bounds, and g6_problems conf=none
        sm = K.Session()
        for bad_doc_a, exp_err in (
            (". __backref__  from=lab", K.E_BAD_OP),
            (". lvl  from=lab", K.E_BAD_OP),
            (". x=1  from=lab  lvl=" + ("9" * 300), K.E_BAD_OP),
            (". x=1  from=lab  lvl=0", K.E_BAD_OP),
            (": x=1  from=lab  conf=2.5", K.E_BAD_OP),
            (": ?q  conf_range=0.9..0.1", K.E_BAD_OP),
            (": x=1  from=lab  conf=none", K.E_NULL_VALUE),
            (": ?q  conf_range=none", K.E_NULL_VALUE),
        ):
            self.assert_atomic_rejection(
                sm,
                {"op": "merge", "doc_a": bad_doc_a, "doc_b": ". y=1  from=ward"},
                exp_err,
            )
        self.assertFalse(gates.g6_retraction_form(": x=1  from=lab  conf=none", "meta")[0])
        self.assertFalse(gates.g6_retraction_form(": ?q  conf_range=none", "meta")[0])
        self.assertEqual(K.g6_problems(K.flatten(K.parse_wcy(": x=1  from=lab  conf="))), [])

        # 3. Session.apply() strict per-op declared input keys
        s_keys = K.Session()
        o1 = s_keys.apply({"op": "observe", "tag": "x", "value": "1", "rail_hint": "C", "source": "lab"})
        for extra_op in (
            {"op": "resolve", "tag": "x", "to": "T", "was": "C", "evidence": [o1], "why": "ok"},
            {"op": "observe", "tag": "y", "value": "1", "rail": "F", "source": "lab"},
            {"op": "query", "tag": "q", "source": "none"},
            {"op": "act", "verb": "step", "evidence": [o1]},
            {"op": "observe", "tag": "y", "value": "1", "source": "lab", 1: "bad"},  # type: ignore[dict-item]
        ):
            self.assert_atomic_rejection(s_keys, extra_op, K.E_BAD_OP)

        # 4. Session.__setstate__ strict str keys, _closed bool, and second-merge op_index
        for bad_closed_val in ("false", 1, 0, None):
            s_cl = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_cl:
                s_cl.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "_ops": [], "_closed": bad_closed_val})
            self.assertEqual(cm_cl.exception.code, K.E_BAD_OP)
            self.assertFalse(hasattr(s_cl, "_ops"))

        s_non_str = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_ns:
            s_non_str.__setstate__({1: "bad"})  # type: ignore[arg-type]
        self.assertEqual(cm_ns.exception.code, K.E_BAD_OP)

        sm_base = K.Session(kind="b1")
        sm_base.apply({"op": "merge", "doc_a": ". a=1  from=lab", "doc_b": ". b=2  from=ward"})
        st_dup = sm_base.__getstate__()
        em_m2 = K._Emitted.__new__(K._Emitted)
        em_m2.__setstate__({"kind": "merge", "anchor": "#m1", "fields": {"n_tags": 2}, "lvl": 1, "line_num": 5})
        st_dup["_ops"] = list(st_dup["_ops"]) + [em_m2]
        s_dup_m = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_dm:
            s_dup_m.__setstate__(st_dup)
        self.assertEqual(cm_dm.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_dm.exception.op_index, 1)
        self.assertFalse(hasattr(s_dup_m, "_ops"))

    def test_round20_astra_edge_cases(self):
        # B1: Cf-only / NBSP / tab conf= and conf_range= fail G6 with E_NULL_VALUE (while genuinely bare conf= stays legacy-exempt)
        sm = K.Session()
        for cf_doc_a in (
            ": x=1  from=lab  conf=\u200b",
            ": ?q  conf_range=\u200b",
            ": x=1  from=lab  conf=\u00a0",
            ": x=1  from=lab  conf=\t  from=lab",
        ):
            self.assertFalse(gates.g6_retraction_form(cf_doc_a, "meta")[0], cf_doc_a)
            self.assert_atomic_rejection(
                sm,
                {"op": "merge", "doc_a": cf_doc_a, "doc_b": ". y=1  from=ward"},
                K.E_NULL_VALUE,
            )

        # B2: Decimal-exact conf and conf_range bounds in merge source lines (no IEEE-754 float rounding bypass)
        for bad_prec_doc_a in (
            ": ?q  conf_range=9007199254740993..9007199254740992",
            ": x=1  from=lab  conf=1.0000000000000001",
            f": ?q  conf_range={1 << 512}..{1 << 512}",
        ):
            self.assert_atomic_rejection(
                sm,
                {"op": "merge", "doc_a": bad_prec_doc_a, "doc_b": ". y=1  from=ward"},
                K.E_BAD_OP,
            )
        sm_ok = K.Session(kind="b1")
        m_ok = sm_ok.apply({
            "op": "merge",
            "doc_a": ": ?q  conf_range=9007199254740992..9007199254740993\n: resolve q  was=U  now=T  from=1  why=ok",
            "doc_b": ". y=1  from=ward",
        })
        self.assertEqual(m_ok, "#m1")
        sm_ok.close()

        # B3: Value-only repair_provenance line where key-name hit (`sensor42=ok`) fails value_findings & g9_provenance BEFORE repair and repairs cleanly
        raw_b3 = ". m=42  from=src\n. sensor42=ok  from=src\n: result=42  from=2"
        vf_b3_pre = gates.value_findings(gates.parsed_lines(raw_b3))
        self.assertEqual(len(vf_b3_pre), 1)
        self.assertFalse(vf_b3_pre[0]["ok"])
        self.assertFalse(gates.g9_provenance(raw_b3, "meta")[0])
        d_b3, n_b3 = gates.repair_provenance(raw_b3)
        self.assertTrue(len(n_b3) >= 1)
        self.assertIn(": result=42  from=1", d_b3)
        self.assertTrue(gates.g9_provenance(d_b3, "meta")[0], d_b3)

        d_b3_sup, _ = gates.repair_provenance(
            ". m=42  from=src\n. c=1420  from=src\n: result=42  from=2"
        )
        self.assertIn(": result=42  from=1", d_b3_sup)
        self.assertTrue(gates.g9_provenance(d_b3_sup, "meta")[0], d_b3_sup)

        # B4: Signed/unsigned scientific notation exponents never fabricate standalone measurement tokens
        sci_doc = ". m=1e-42  from=src\n. ctrl=ok  from=src\n: result=42  from=2"
        d_b4, n_b4 = gates.repair_provenance(sci_doc)
        self.assertEqual(n_b4, [])
        self.assertEqual(d_b4, sci_doc)

        sci_doc_plus = ". m=1.5e+42  from=src\n. ctrl=ok  from=src\n: result=42  from=2"
        d_b4p, n_b4p = gates.repair_provenance(sci_doc_plus)
        self.assertEqual(n_b4p, [])
        self.assertEqual(d_b4p, sci_doc_plus)

        sci_range_doc = ". m=10..1e-42  from=src\n. ctrl=ok  from=src\n: result=42  from=2"
        d_b4r, n_b4r = gates.repair_provenance(sci_range_doc)
        self.assertEqual(n_b4r, [])
        self.assertEqual(d_b4r, sci_range_doc)

        sci_exact_doc = ". m=1e-42  from=src\n. ctrl=ok  from=src\n: tol=1e-42  from=2"
        d_b4e, n_b4e = gates.repair_provenance(sci_exact_doc)
        self.assertTrue(len(n_b4e) >= 1)
        self.assertIn(": tol=1e-42  from=1", d_b4e)
        self.assertTrue(gates.g9_provenance(d_b4e, "meta")[0], d_b4e)

        # B5: Uninitialized _Emitted slot(s) in Session.__setstate__ raise KernelError(E_BAD_OP) at exact op_index
        em_uninit = K._Emitted.__new__(K._Emitted)
        s_u0 = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_u0:
            s_u0.__setstate__({"_ops": [em_uninit]})
        self.assertEqual(cm_u0.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_u0.exception.op_index, 0)
        self.assertFalse(hasattr(s_u0, "_ops"))

        s_valid = K.Session()
        s_valid.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        st_u1 = s_valid.__getstate__()
        st_u1["_ops"] = list(st_u1["_ops"]) + [em_uninit]
        s_u1 = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_u1:
            s_u1.__setstate__(st_u1)
        self.assertEqual(cm_u1.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_u1.exception.op_index, 1)
        self.assertFalse(hasattr(s_u1, "_ops"))

    def test_round21_astra_edge_cases(self):
        # 1. Mixed float/int conf_range ([float(2**60), 2**60] and [2**60, float(2**60)]) renders exact non-inverted bounds and survives merge
        for bounds_pair in ([float(2**60), 2**60], [2**60, float(2**60)], [float(2**54), 2**54 + 1]):
            sq = K.Session()
            qid = sq.apply({"op": "query", "tag": "qx", "conf_range": bounds_pair})
            sq.apply({"op": "resolve", "tag": "qx", "to": "T", "evidence": [qid], "why": "settled"})
            sq.close()
            ren_q = sq.render()
            self.assertTrue(doc_passes(sq)[0], ren_q)
            sm_q = K.Session(kind="b1")
            sm_q.apply({"op": "merge", "doc_a": ren_q, "doc_b": ". peer=ok  from=ward"})
            sm_q.close()
            self.assertTrue(doc_passes(sm_q)[0], sm_q.render())
        self.assertEqual(K._fmt_conf_bound(float(2**60)), str(2**60))

        # 2. repair_provenance never re-justifies non-boundary superstrings (`1420` for `42`) via any fallback
        d_sub, n_sub = gates.repair_provenance(". x=red  from=src\n. c=1420  from=src\n: x=42  from=2")
        self.assertTrue(len(n_sub) >= 1)
        self.assertEqual(d_sub, ". x=red  from=src\n. c=1420  from=src\n: x=42  from=1")

        # 3. Unary minus sign preserved on scientific & numeric measurement tokens (`-1e-42` != `1e-42`, `-42` != `42`)
        neg_sci_doc = ". m=-1e-42  from=src\n. ctrl=ok  from=src\n: tol=1e-42  from=2"
        d_ns, n_ns = gates.repair_provenance(neg_sci_doc)
        self.assertEqual(n_ns, [])
        self.assertEqual(d_ns, neg_sci_doc)

        pos_sci_neg_q = ". m=1e-42  from=src\n. ctrl=ok  from=src\n: tol=-1e-42  from=2"
        d_psn, n_psn = gates.repair_provenance(pos_sci_neg_q)
        self.assertEqual(n_psn, [])
        self.assertEqual(d_psn, pos_sci_neg_q)

        both_neg_sci = ". m=-1e-42  from=src\n. ctrl=ok  from=src\n: tol=-1e-42  from=2"
        d_bns, n_bns = gates.repair_provenance(both_neg_sci)
        self.assertTrue(len(n_bns) >= 1)
        self.assertIn(": tol=-1e-42  from=1", d_bns)
        self.assertTrue(gates.g9_provenance(d_bns, "meta")[0], d_bns)

        neg_int_doc = ". m=-42  from=src\n. ctrl=ok  from=src\n: res=42  from=2"
        d_ni, n_ni = gates.repair_provenance(neg_int_doc)
        self.assertEqual(n_ni, [])
        self.assertEqual(d_ni, neg_int_doc)

        both_neg_int = ". m=-42  from=src\n. ctrl=ok  from=src\n: res=-42  from=2"
        d_bni, n_bni = gates.repair_provenance(both_neg_int)
        self.assertTrue(len(n_bni) >= 1)
        self.assertIn(": res=-42  from=1", d_bni)
        self.assertTrue(gates.g9_provenance(d_bni, "meta")[0], d_bni)

        # 4. Session.close() deeply freezes internal state tables/containers so state() and render() stay immutable
        s_frz = K.Session()
        s_frz.apply({"op": "schema_extend", "name": "doc", "fields": ["x"]})
        s_frz.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        s_frz.close()
        self.assertEqual(s_frz.state("x"), "T")
        with self.assertRaises((TypeError, AttributeError)):
            s_frz._joined.clear()  # type: ignore[attr-defined]
        with self.assertRaises(TypeError):
            s_frz._joined["x"] = K.UNK  # type: ignore[index]
        with self.assertRaises(AttributeError):
            s_frz._ops.clear()  # type: ignore[attr-defined]
        with self.assertRaises(AttributeError):
            s_frz._events.append((0, "x", 1, "F", "set"))  # type: ignore[attr-defined]
        with self.assertRaises(AttributeError):
            s_frz._defining["x"].append("#o99")  # type: ignore[attr-defined]
        with self.assertRaises(AttributeError):
            s_frz._schema_fields.append("y")  # type: ignore[attr-defined]
        self.assertEqual(s_frz.state("x"), "T")
        s_frz_dc = copy.deepcopy(s_frz)
        self.assertEqual(s_frz_dc.state("x"), "T")
        self.assertEqual(s_frz_dc.render(), s_frz.render())

    def test_round22_astra_edge_cases(self):
        import pickle

        # 1. Private/read-only slot write lock (`Session.__setattr__`) & post-close `close()` immutability:
        s_emp = K.Session()
        for priv_attr, priv_val in (
            ("_closed", True),
            ("_closed_render", ". x=1  from=lab"),
            ("_ops", []),
            ("ops", ()),
            ("undeclared_attr", 1),
        ):
            with self.assertRaises(K.KernelError) as cm_priv_emp:
                setattr(s_emp, priv_attr, priv_val)
            self.assertEqual(cm_priv_emp.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_priv_emp.exception.op_index, 0)
        self.assertFalse(s_emp._closed)
        with self.assertRaises(K.KernelError) as cm_emp_close:
            s_emp.close()
        self.assertEqual(cm_emp_close.exception.code, K.E_BAD_OP)

        u_raw = K.Session.__new__(K.Session)
        for raw_attr, raw_val in (("_closed", True), ("_ops", []), ("_closed_render", ". x=1")):
            with self.assertRaises(K.KernelError) as cm_raw_set:
                setattr(u_raw, raw_attr, raw_val)
            self.assertEqual(cm_raw_set.exception.code, K.E_BAD_OP)
        self.assertFalse(hasattr(u_raw, "_closed"))

        s_open = K.Session()
        s_open.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        snap_open = snapshot_session_state(s_open)
        for open_attr, open_val in (("_closed", True), ("_joined", {}), ("_next_surface_line", 99), ("ops", ())):
            with self.assertRaises(K.KernelError) as cm_priv_open:
                setattr(s_open, open_attr, open_val)
            self.assertEqual(cm_priv_open.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_priv_open.exception.op_index, 1)
        self.assertEqual(snapshot_session_state(s_open), snap_open)
        s_open.close()
        expected_closed_txt = s_open.render()
        self.assertTrue(doc_passes(s_open)[0], expected_closed_txt)
        for closed_inst in (s_open, copy.copy(s_open), copy.deepcopy(s_open), pickle.loads(pickle.dumps(s_open))):
            with self.assertRaises(K.KernelError) as cm_reclose:
                closed_inst.close()
            self.assertEqual(cm_reclose.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_reclose.exception.op_index, 1)
            self.assertEqual(closed_inst.render(), expected_closed_txt)

        # 2. Duplicate `act` `reason` sign/surface equality (`-0.0` vs `0.0`) across apply, __setstate__, and _verify_rendered_text:
        s_act = K.Session()
        for p_rsn, top_rsn in ((-0.0, 0.0), (0.0, -0.0)):
            self.assert_atomic_rejection(
                s_act,
                {"op": "act", "verb": "step", "params": {"reason": p_rsn}, "reason": top_rsn},
                K.E_BAD_OP,
            )
            em_rsn = K._Emitted.__new__(K._Emitted)
            em_rsn.__setstate__({
                "kind": "act",
                "anchor": "#a1",
                "fields": {"verb": "step", "params": {"reason": p_rsn}, "reason": top_rsn},
                "lvl": 1,
                "line_num": None,
            })
            u_rsn = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_ss_rsn:
                u_rsn.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "_ops": [em_rsn], "_closed": False})
            self.assertEqual(cm_ss_rsn.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_ss_rsn.exception.op_index, 0)
            self.assertFalse(hasattr(u_rsn, "_ops"))

        em_same_rsn = K._Emitted(
            kind="act",
            anchor="#a1",
            fields=K._freeze_fields({"verb": "step", "params": {"reason": 0.0}, "reason": 0.0}),
            lvl=1,
            line_num=1,
        )
        with self.assertRaises(K.KernelError) as cm_vrt_dup:
            s_act._verify_rendered_text("> step  reason=-0.0  reason=0.0", expected_op=em_same_rsn)
        self.assertEqual(cm_vrt_dup.exception.code, K.E_BAD_OP)

        s_act.apply({"op": "act", "verb": "step", "params": {"reason": 0.0}, "reason": 0.0})
        s_act.apply({"op": "act", "verb": "step_neg", "params": {"reason": -0.0}, "reason": -0.0})
        s_act.close()
        self.assertIn("> step  reason=0.0  reason=0.0", s_act.render())
        self.assertIn("> step_neg  reason=-0.0  reason=-0.0", s_act.render())
        self.assertTrue(doc_passes(s_act)[0], s_act.render())

        # 3. `gates._lines_containing` slot-key & void-tag anti-false-match on pure numeric / scientific tokens:
        for decoy_ln, res_ln, exp_fixed in (
            (". sensor42=ok  from=src", ": result=42  from=2", ": result=42  from=1"),
            (". sensor42!=ok  from=src", ": result=42  from=2", ": result=42  from=1"),
            (": ?sensor42  hint=ok", ": result=42  from=2", ": result=42  from=1"),
            (". sensor.42=ok  from=src", ": result=.42  from=2", ": result=.42  from=1"),
            (". sensor_1e-42=ok  from=src", ": tol=1e-42  from=2", ": tol=1e-42  from=1"),
        ):
            meas_val = res_ln.split("=", 1)[1].split()[0]
            raw_kdoc = f". m={meas_val}  from=src\n{decoy_ln}\n{res_ln}"
            vf_pre = gates.value_findings(gates.parsed_lines(raw_kdoc))
            self.assertEqual(len(vf_pre), 1, raw_kdoc)
            self.assertFalse(vf_pre[0]["ok"], raw_kdoc)
            self.assertFalse(gates.g9_provenance(raw_kdoc, "meta")[0], raw_kdoc)
            rep_kdoc, notes_kdoc = gates.repair_provenance(raw_kdoc)
            self.assertTrue(notes_kdoc, raw_kdoc)
            self.assertIn(exp_fixed, rep_kdoc)
            self.assertTrue(gates.g9_provenance(rep_kdoc, "meta")[0], rep_kdoc)

        # Positive controls: RHS value `sensor42=42`, quoted `metric="from=42"`, and alphanumeric key `10k_tier=active` stay valid:
        self.assertTrue(gates.g9_provenance(". sensor42=42  from=src\n: result=42  from=1", "meta")[0])
        self.assertTrue(gates.g9_provenance('. metric="from=42"  from=src\n: result=42  from=1', "meta")[0])
        self.assertTrue(gates.g9_provenance(". 10k_tier=active  from=src\n: cap=10k  from=1", "meta")[0])

        # 4. Leading decimal point in `_value_tokens` & `_line_has_measurement_token` (`m=.42` vs `result=42`):
        lead_dot_doc = ". m=.42  from=src\n. ctrl=ok  from=src\n: result=42  from=2"
        pl_ld = gates.parsed_lines(lead_dot_doc)
        self.assertEqual(gates._value_tokens(pl_ld[0]), {".42"})
        self.assertFalse(gates._line_has_measurement_token(pl_ld[0], "42"))
        rep_ld, notes_ld = gates.repair_provenance(lead_dot_doc)
        self.assertEqual(notes_ld, [])
        self.assertEqual(rep_ld, lead_dot_doc)

        for non_match_doc in (
            ". m=-.42  from=src\n. ctrl=ok  from=src\n: result=42  from=2",
            ". m=-.42  from=src\n. ctrl=ok  from=src\n: result=.42  from=2",
            ". m=0...42  from=src\n. ctrl=ok  from=src\n: result=42  from=2",
        ):
            rep_nm, notes_nm = gates.repair_provenance(non_match_doc)
            self.assertEqual(notes_nm, [], non_match_doc)
            self.assertEqual(rep_nm, non_match_doc)

        exact_dot_doc = ". m=.42  from=src\n. ctrl=ok  from=src\n: result=.42  from=2"
        rep_ed, notes_ed = gates.repair_provenance(exact_dot_doc)
        self.assertTrue(len(notes_ed) >= 1)
        self.assertIn(": result=.42  from=1", rep_ed)
        self.assertTrue(gates.g9_provenance(rep_ed, "meta")[0], rep_ed)

        self.assertEqual(gates._value_tokens(gates.parsed_lines('. v="score 42."')[0]), {"42"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines('. v="ratio .42."')[0]), {".42"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". v=..42")[0]), {"42"})

    def test_round23_astra_edge_cases(self):
        # 1. Session.__init__ and _Emitted.__init__ re-initialization guards (open & closed):
        s_re = K.Session(doc_id="orig_id", kind="meta", schema_name="orig_sc")
        with self.assertRaises(K.KernelError) as cm_re_empty:
            s_re.__init__(doc_id="wiped", kind="b2", schema_name="wiped")
        self.assertEqual(cm_re_empty.exception.code, K.E_BAD_OP)
        self.assertEqual(cm_re_empty.exception.op_index, 0)
        self.assertEqual((s_re.doc_id, s_re.kind, s_re.schema_name), ("orig_id", "meta", "orig_sc"))

        a1 = s_re.apply({"op": "observe", "tag": "x", "value": 42, "source": "src"})
        snap_open = snapshot_session_state(s_re)
        for bad_args in ((), ("wiped", "b2", "wiped"), (123, "invalid", None)):
            with self.assertRaises(K.KernelError) as cm_re_open:
                s_re.__init__(*bad_args)  # type: ignore[arg-type]
            self.assertEqual(cm_re_open.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_re_open.exception.op_index, 1)
            self.assertEqual(snapshot_session_state(s_re), snap_open)

        em0 = s_re._ops[0]
        for target_em in (em0, s_re.ops[0]):
            with self.assertRaises(K.KernelError) as cm_re_em:
                target_em.__init__(kind="act", anchor="#a9", fields={"verb": "step"}, lvl=2, line_num=9)
            self.assertEqual(cm_re_em.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_re_em.exception.op_index, 0)
            self.assertEqual((target_em.kind, target_em.anchor, dict(target_em.fields), target_em.lvl, target_em.line_num), ("observe", a1, dict(em0.fields), 1, 1))

        s_re.close()
        closed_txt = s_re.render()
        snap_closed = snapshot_session_state(s_re)
        for bad_args in ((), ("wiped", "b2", "wiped"), (123,)):
            with self.assertRaises(K.KernelError) as cm_re_closed:
                s_re.__init__(*bad_args)  # type: ignore[arg-type]
            self.assertEqual(cm_re_closed.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_re_closed.exception.op_index, 1)
            self.assertTrue(s_re._closed)
            self.assertEqual(s_re.render(), closed_txt)
            self.assertEqual(snapshot_session_state(s_re), snap_closed)

        # 2. Disjoint slicing in `gates._value_tokens` (zero "Z" marker artifacts) & radix literals:
        for raw_ln, exp_toks in (
            (": v=10..1e-42", {"10", "1e-42"}),
            (": v=1e-42..10", {"1e-42", "10"}),
            (": v=0xFF42..10", {"0xFF42", "10"}),
            (": v=10..0xFF42", {"10", "0xFF42"}),
            (". v=10..1e-42", {"10..1e-42"}),
            (". v=1e-42..10", {"1e-42..10"}),
            (". v=0xFF42..10", {"0xFF42..10"}),
            (". v=10..0xFF42", {"10..0xFF42"}),
            (". v=0xFF42", {"0xFF42"}),
            (". v=-0xFF42", {"-0xFF42"}),
            (". v=0xFF_42", {"0xFF_42"}),
            (". v=0b1010", {"0b1010"}),
            (". v=0o755", {"0o755"}),
            (": ?sensor-42  hint=ok", set()),
            (": ?sensor.42  hint=ok", set()),
        ):
            got_toks = gates._value_tokens(gates.parsed_lines(raw_ln)[0])
            self.assertEqual(got_toks, exp_toks, raw_ln)
            self.assertTrue(all("Z" not in tk for tk in got_toks), raw_ln)

        for rng_doc, exp_rng_ln in (
            (". a=10  from=src\n. ctrl=ok  from=src\n: r=10..1e-42  from=2", ": r=10..1e-42  from=1"),
            (". a=1e-42  from=src\n. ctrl=ok  from=src\n: r=10..1e-42  from=2", ": r=10..1e-42  from=1"),
            (". a=10  from=src\n. ctrl=ok  from=src\n: r=1e-42..10  from=2", ": r=1e-42..10  from=1"),
        ):
            self.assertFalse(gates.g9_provenance(rng_doc, "meta")[0], rng_doc)
            rep_rng, notes_rng = gates.repair_provenance(rng_doc)
            self.assertTrue(notes_rng, rng_doc)
            self.assertIn(exp_rng_ln, rep_rng)
            self.assertTrue(gates.g9_provenance(rep_rng, "meta")[0], rep_rng)

        # 3. `query.tag` void grammar parity (`^[\w]+$`) with `wcy_parser._VOID_RE`:
        s_qv = K.Session()
        s_qv.apply({"op": "observe", "tag": "sensor-42", "value": 1, "source": "src"})
        for bad_qtag in ("sensor-42", "sensor.42", "a-b.c"):
            self.assert_atomic_rejection(s_qv, {"op": "query", "tag": bad_qtag}, K.E_BAD_OP)
            em_qbad = K._Emitted(
                kind="query",
                anchor="#q1",
                fields=K._freeze_fields({"tag": bad_qtag, "hint": None, "conf_range": None}),
                lvl=1,
                line_num=1,
            )
            u_qbad = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_qss:
                u_qbad.__setstate__({"doc_id": "d", "kind": "meta", "schema_name": "doc", "_ops": [em_qbad], "_closed": False})
            self.assertEqual(cm_qss.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_qss.exception.op_index, 0)
        self.assert_atomic_rejection(s_qv, {"op": "query", "tag": "none"}, K.E_NULL_VALUE)
        self.assert_atomic_rejection(s_qv, {"op": "query", "tag": "delete_x"}, K.E_NULL_VALUE)
        q_ok = s_qv.apply({"op": "query", "tag": "sensor_42", "hint": "check"})
        s_qv.apply({"op": "resolve", "tag": "sensor_42", "to": "T", "evidence": [q_ok], "why": "ok"})
        s_qv.close()
        self.assertTrue(doc_passes(s_qv)[0], s_qv.render())

        stripped_q = K.strip_from_clauses(": ?sensor-42  ?sensor.99  x=1  from=2", strip_slot_keys=True)
        self.assertNotIn("42", stripped_q)
        self.assertNotIn("99", stripped_q)
        raw_void_hyph = ". m=42  from=src\n: ?sensor-42  hint=ok\n: result=42  from=2"
        self.assertFalse(gates.value_findings(gates.parsed_lines(raw_void_hyph))[0]["ok"])
        self.assertFalse(gates.g9_provenance(raw_void_hyph, "meta")[0])
        rep_vh, notes_vh = gates.repair_provenance(raw_void_hyph)
        self.assertTrue(notes_vh)
        self.assertIn(": result=42  from=1", rep_vh)
        self.assertEqual(gates.parsed_lines(rep_vh)[-1].from_refs, [1])
        self.assertTrue(gates.g9_provenance(rep_vh, "meta")[0])

        # 4. Unified `_lines_containing` + `repair_provenance` canonical `_line_has_measurement_token`:
        c1_doc = ". m=42  from=src\n. c=1420  from=src\n: result=42  from=2"
        vf_c1 = gates.value_findings(gates.parsed_lines(c1_doc))
        self.assertEqual(len(vf_c1), 1)
        self.assertFalse(vf_c1[0]["ok"])
        self.assertFalse(gates.g9_provenance(c1_doc, "meta")[0])
        rep_c1, notes_c1 = gates.repair_provenance(c1_doc)
        self.assertTrue(notes_c1)
        self.assertIn(": result=42  from=1", rep_c1)
        self.assertEqual(gates.parsed_lines(rep_c1)[-1].from_refs, [1])
        self.assertTrue(gates.g9_provenance(rep_c1, "meta")[0])

        c2_doc = ". cap=red  from=src\n. 10k_tier=active  from=src\n: cap=10k  from=2"
        rep_c2, notes_c2 = gates.repair_provenance(c2_doc)
        self.assertTrue(notes_c2)
        self.assertIn(": cap=10k  from=1,2", rep_c2)
        self.assertEqual(gates.parsed_lines(rep_c2)[-1].from_refs, [1, 2])
        self.assertTrue(gates.run_gates(rep_c2, "meta")["all_pass"], rep_c2)

        c3_doc = ". m=0xFF42  from=src\n. ctrl=ok  from=src\n: result=42  from=2"
        self.assertEqual(gates.value_findings(gates.parsed_lines(c3_doc)), [])
        rep_c3, notes_c3 = gates.repair_provenance(c3_doc)
        self.assertEqual(notes_c3, [])
        self.assertEqual(rep_c3, c3_doc)

        c3_decoy = ". m=42  from=src\n. h=0xFF42  from=src\n: result=42  from=2"
        self.assertFalse(gates.value_findings(gates.parsed_lines(c3_decoy))[0]["ok"])
        self.assertFalse(gates.g9_provenance(c3_decoy, "meta")[0])
        rep_c3d, notes_c3d = gates.repair_provenance(c3_decoy)
        self.assertTrue(notes_c3d)
        self.assertIn(": result=42  from=1", rep_c3d)
        self.assertEqual(gates.parsed_lines(rep_c3d)[-1].from_refs, [1])
        self.assertTrue(gates.g9_provenance(rep_c3d, "meta")[0])

        # Snake_case WCY surface values (`_v()` space->underscore) must not swallow trailing words:
        self.assertEqual(
            gates._value_tokens(gates.parsed_lines(": check=1e-5_below_1e-3  from=1")[0]),
            {"1e-5", "1e-3"},
        )
        self.assertEqual(
            gates._value_tokens(gates.parsed_lines(": check=0xFF42_masked  from=1")[0]),
            {"0xFF42"},
        )
        self.assertEqual(
            gates._value_tokens(gates.parsed_lines(". obs=code_0x10_count_42  from=src")[0]),
            {"0x10", "42"},
        )
        for us_doc, exp_us in (
            (". tol=1e-5  from=src\n. ctrl=ok  from=src\n: check=1e-5_below_1e-3  from=2", ": check=1e-5_below_1e-3  from=1"),
            (". reg=0xFF42  from=src\n. ctrl=ok  from=src\n: check=0xFF42_masked  from=2", ": check=0xFF42_masked  from=1"),
            (". obs=code_0x10_count_42  from=src\n. ctrl=ok  from=src\n: count=42  from=2", ": count=42  from=1"),
        ):
            self.assertFalse(gates.g9_provenance(us_doc, "meta")[0], us_doc)
            rep_us, notes_us = gates.repair_provenance(us_doc)
            self.assertTrue(notes_us, us_doc)
            self.assertIn(exp_us, rep_us)
            self.assertTrue(gates.g9_provenance(rep_us, "meta")[0], rep_us)

    def test_round24_astra_edge_cases(self):
        # 1. `gates.g4_void_cycle` token-bounded non-obstruction post-onset tail marking:
        for bad_g4_doc in (
            ": ?cat  hint=review\n! obstruction allocation  from=1",
            ": ?cat  hint=review\n! obstruction other_tag  from=1  note=mentions_cat",
            ": ?cat  hint=review\n! cat-like_issue  from=1",
            ": ?cat  hint=review\n! cat.tmp  from=1",
            ": ?cat  hint=review\n! allocation_cat_error  from=1",
            "! unresolved cat\n: ?cat  hint=review",
            ". a=1  from=src\n: ?cat  hint=review\n! fail  from=cat",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_g4_doc, "meta")[0], bad_g4_doc)

        for ok_g4_doc in (
            ": ?cat  hint=review\n! unresolved cat  from=1",
            ": ?cat  hint=review\n! obstruction cat  from=1",
            ": ?cat  hint=review\n! obstruction  cat=not_yet_found  from=1  note=still_open",
        ):
            self.assertTrue(gates.g4_void_cycle(ok_g4_doc, "meta")[0], ok_g4_doc)
        self.assertFalse(gates.g4_void_cycle(": ?cat\n! unresolved cat", "meta")[0])

        # 2. Option A notation-symmetric `..` range tokenization (`.` whole interval vs `:` endpoint split)
        #    and `_text_has_token_boundary` interval-span parity:
        for infer_ln, exp_infer, obs_ln, exp_obs in (
            (": r=10..20", {"10", "20"}, ". r=10..20", {"10..20"}),
            (": r=10..2e1", {"10", "2e1"}, ". r=10..2e1", {"10..2e1"}),
            (": r=1e1..2e1", {"1e1", "2e1"}, ". r=1e1..2e1", {"1e1..2e1"}),
            (": r=0x10..0x20", {"0x10", "0x20"}, ". r=0x10..0x20", {"0x10..0x20"}),
            (": r=0b10..0b11", {"0b10", "0b11"}, ". r=0b10..0b11", {"0b10..0b11"}),
            (": r=38.4C..38.6C", {"38.4C", "38.6C"}, ". r=38.4C..38.6C", {"38.4C..38.6C"}),
            (": r=10ms..20ms", {"10ms", "20ms"}, ". r=10ms..20ms", {"10ms..20ms"}),
            (": r=-10..-20", {"-10", "-20"}, ". r=-10..-20", {"-10..-20"}),
            (": r=10..-20", {"10", "-20"}, ". r=10..-20", {"10..-20"}),
            (": r=-10..-5", {"-10"}, ". r=-10..-5", {"-10..-5"}),
            (": r=10..-5", {"10"}, ". r=10..-5", {"10..-5"}),
            (": r=v1.2.3", {"v1.2.3"}, ". r=v1.2.3", {"v1.2.3"}),
        ):
            self.assertEqual(gates._value_tokens(gates.parsed_lines(infer_ln)[0]), exp_infer, infer_ln)
            self.assertEqual(gates._value_tokens(gates.parsed_lines(obs_ln)[0]), exp_obs, obs_ln)

        for bad_infer_rng, exp_rep_rng in (
            (". a=10  from=src\n. ctrl=ok  from=src\n: r=10..20  from=2", ": r=10..20  from=1"),
            (". a=10  from=src\n. ctrl=ok  from=src\n: r=10..2e1  from=2", ": r=10..2e1  from=1"),
            (". a=0x10  from=src\n. ctrl=ok  from=src\n: r=0x10..0x20  from=2", ": r=0x10..0x20  from=1"),
            (". a=38.4C  from=src\n. ctrl=ok  from=src\n: r=38.4C..38.6C  from=2", ": r=38.4C..38.6C  from=1"),
        ):
            self.assertFalse(gates.g9_provenance(bad_infer_rng, "meta")[0], bad_infer_rng)
            rep_ir, notes_ir = gates.repair_provenance(bad_infer_rng)
            self.assertTrue(notes_ir, bad_infer_rng)
            self.assertIn(exp_rep_rng, rep_ir)
            self.assertTrue(gates.g9_provenance(rep_ir, "meta")[0], rep_ir)

        # Whole-interval `.` matching against earlier `:` or `.` lines & outer-boundary anti-collision:
        self.assertTrue(gates._text_has_token_boundary("10..2e1", "10..2e1"))
        self.assertFalse(gates._text_has_token_boundary("10..2e15", "10..2e1"))
        self.assertFalse(gates._text_has_token_boundary("1e-42", "42"))
        self.assertTrue(gates._text_has_token_boundary("0x10..0x20", "0x10..0x20"))
        self.assertFalse(gates._text_has_token_boundary("0x10..0x20F", "0x10..0x20"))
        self.assertFalse(gates._text_has_token_boundary("0xFF42", "42"))
        self.assertFalse(gates._text_has_token_boundary("5..10..20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("10..20..30", "10..20"))
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". out=foo..20")[0]), {"20"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". out=20..foo")[0]), {"20"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". out=v1..v2")[0]), {"v1..v2"})
        obs_cite_infer = ": r=10..2e1\n. ctrl=ok  from=src\n. obs_r=10..2e1  from=2"
        self.assertFalse(gates.g9_provenance(obs_cite_infer, "meta")[0])
        rep_oci, _ = gates.repair_provenance(obs_cite_infer)
        self.assertIn(". obs_r=10..2e1  from=1", rep_oci)
        self.assertTrue(gates.g9_provenance(rep_oci, "meta")[0])

        # 3. `_RADIX_CORE_RE` anti-backtracking on `0xFF_below`, `0b10_012`, `0o77_078`, `0xFF_42`:
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": check=0xFF_below  from=1")[0]), {"0xFF"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": check=0b10_012  from=1")[0]), {"0b10", "012"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": check=0o77_078  from=1")[0]), {"0o77", "078"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": check=0xFF_42  from=1")[0]), {"0xFF_42"})
        rad_bt_doc = ". reg=0xFF  from=src\n. ctrl=ok  from=src\n: check=0xFF_below  from=2"
        self.assertFalse(gates.g9_provenance(rad_bt_doc, "meta")[0])
        rep_rbt, notes_rbt = gates.repair_provenance(rad_bt_doc)
        self.assertTrue(notes_rbt)
        self.assertIn(": check=0xFF_below  from=1", rep_rbt)
        self.assertTrue(gates.g9_provenance(rep_rbt, "meta")[0])

        # 4. `@typing.final` `Session` slot restoration across pickle, copy, and deepcopy:
        sub_s = K.Session(doc_id="sub_d", kind="meta", schema_name="sub_sc")
        o_sub = sub_s.apply({"op": "observe", "tag": "x", "value": 42, "source": "lab"})
        sub_s.apply({"op": "infer", "tag": "y", "value": "ok", "evidence": [o_sub], "conf": 0.9})
        for clone_fn in (
            lambda obj: pickle.loads(pickle.dumps(obj)),
            copy.copy,
            copy.deepcopy,
        ):
            open_clone = clone_fn(sub_s)
            self.assertIs(type(open_clone), K.Session)
            self.assertEqual(open_clone.render(), sub_s.render())
            self.assertFalse(open_clone._closed)

        sub_s.close()
        expected_sub_render = sub_s.render()
        for clone_fn in (
            lambda obj: pickle.loads(pickle.dumps(obj)),
            copy.copy,
            copy.deepcopy,
        ):
            closed_clone = clone_fn(sub_s)
            self.assertIs(type(closed_clone), K.Session)
            self.assertTrue(closed_clone._closed)
            self.assertEqual(closed_clone.render(), expected_sub_render)
            self.assertEqual(len(closed_clone.ops), 2)
            with self.assertRaises(K.KernelError) as cm_sub_mut:
                closed_clone.apply({"op": "observe", "tag": "z", "value": 1, "source": "lab"})
            self.assertEqual(cm_sub_mut.exception.code, K.E_BAD_OP)
            with self.assertRaises(K.KernelError) as cm_sub_reinit:
                closed_clone.__init__()
            self.assertEqual(cm_sub_reinit.exception.code, K.E_BAD_OP)
            with self.assertRaises(K.KernelError) as cm_sub_ss:
                closed_clone.__setstate__(closed_clone.__getstate__())
            self.assertEqual(cm_sub_ss.exception.code, K.E_BAD_OP)

    def test_round25_fable_and_astra_edge_cases(self):
        # 1. Linear-time O(N) interval/token scanning (zero ReDoS on stack traces, 64-hex + `...`, or 4k-char strings):
        t0 = time.perf_counter()
        s_st = K.Session()
        o_st = s_st.apply({
            "op": "observe",
            "tag": "err",
            "source": "log",
            "value": "NPE at com.acme.billing.InvoiceServiceV2.compute ... 12 more",
        })
        s_st.apply({"op": "infer", "tag": "cause", "value": "frames_12_elided", "evidence": [o_st]})
        s_st.close()
        self.assertTrue(doc_passes(s_st)[0], s_st.render())
        hex64 = "deadbeef01234567" * 4
        self.assertEqual(gates._value_tokens(gates.parsed_lines(f". sha={hex64}...none")[0]), {hex64})
        long_probe = ". blob=" + ("a1b2.c3d4" * 450) + "..tail_no_digit  from=src\n: x=12  from=1"
        _ = gates.run_gates(long_probe, "meta")
        self.assertLess(time.perf_counter() - t0, 5.0)

        # 2. Mixed unit + scientific range `: r=10ms..1e-42` never leaks exponent `42`:
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": r=10ms..1e-42")[0]), {"10ms", "1e-42"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". r=10ms..1e-42")[0]), {"10ms..1e-42"})
        self.assertFalse(gates._text_has_token_boundary("10ms..1e-42", "42"))
        self.assertTrue(gates._text_has_token_boundary("10ms..1e-42", "1e-42"))
        self.assertTrue(gates._text_has_token_boundary("10ms..1e-42", "10ms"))
        mix_sci_doc = ". decoy=42  from=src\n. base=10ms  from=src\n: r=10ms..1e-42  from=1"
        self.assertFalse(gates.g9_provenance(mix_sci_doc, "meta")[0])
        rep_ms, notes_ms = gates.repair_provenance(mix_sci_doc)
        self.assertTrue(notes_ms)
        self.assertIn(": r=10ms..1e-42  from=2", rep_ms)
        self.assertTrue(gates.g9_provenance(rep_ms, "meta")[0])

        # 3. Case-sensitive `gates.g4_void_cycle` tail-marking (`?x` vs `?X`):
        ok_case, msg_case = gates.g4_void_cycle(": ?x  hint=h1\n: ?X  hint=h2\n! unresolved x  from=1", "meta")
        self.assertFalse(ok_case)
        self.assertIn("X@2", msg_case)
        self.assertTrue(gates.g4_void_cycle(": ?x  hint=h1\n: ?X  hint=h2\n! unresolved x X  from=1,2", "meta")[0])

    def test_round26_astra_edge_cases(self):
        # 1. B1: Lexical & semantic G9 on `was`/`now`/`why`/`note`/`tag` primary data atoms vs trailing annotations:
        for dtag in ("note", "was", "now", "why", "tag"):
            bad_doc = f". {dtag}=red  from=src\n. other=ok  from=src\n: {dtag}=blue  from=2"
            self.assertFalse(gates.g9_provenance(bad_doc, "meta")[0], dtag)
            pfs = gates.provenance_findings(gates.parsed_lines(bad_doc))
            self.assertEqual(len(pfs), 1)
            self.assertFalse(pfs[0]["ok"])
            self.assertEqual(pfs[0]["candidates"], [1])
            rep_d, notes_d = gates.repair_provenance(bad_doc)
            self.assertTrue(notes_d)
            self.assertIn(f": {dtag}=blue  from=1", rep_d)
            self.assertTrue(gates.g9_provenance(rep_d, "meta")[0])

            bad_shifted = f". lvl=2  {dtag}=red  from=src\n. other=ok  from=src\n: conf=0.8  {dtag}=blue  from=2"
            self.assertFalse(gates.g9_provenance(bad_shifted, "meta")[0], dtag)

            sm = K.Session(kind="b1")
            snap_sm = snapshot_session_state(sm)
            with self.assertRaises(K.KernelError) as cm_m:
                sm.apply({"op": "merge", "doc_a": bad_doc, "doc_b": ". peer=ok  from=src"})
            self.assertEqual(cm_m.exception.code, K.E_BAD_ANCHOR)
            self.assertEqual(snapshot_session_state(sm), snap_sm)

            # Tampered __setstate__ bypassing _ground on primary dual-key op must fail closed with E_BAD_ANCHOR:
            s_ok = K.Session()
            a1 = s_ok.apply({"op": "observe", "tag": dtag, "value": "red", "source": "src"})
            a2 = s_ok.apply({"op": "observe", "tag": "other", "value": "ok", "source": "src"})
            s_ok.apply({"op": "infer", "tag": dtag, "value": "blue", "evidence": [a1, a2]})
            st_bad = s_ok.__getstate__()
            e_bad = K._Emitted(
                kind="infer",
                anchor="#i1",
                fields={"tag": dtag, "value": "blue", "rail": "T", "evidence": (a2,), "conf": None, "source": None},
                lvl=1,
                line_num=3,
            )
            st_bad["_ops"][2] = e_bad
            raw_s = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_ss:
                raw_s.__setstate__(st_bad)
            self.assertEqual(cm_ss.exception.code, K.E_BAD_ANCHOR)

        # Trailing commentary alongside primary/positional/query slots remains non-defining & non-checked:
        ann_doc = (
            ". x=1  from=src  note=initial_comment\n"
            ". flag_cert^F  from=src  note=lapsed_comment\n"
            ": ?q_open  hint=check  from=1  why=still_open\n"
            ". other=ok  from=src\n"
            ": note=first_primary_note  from=4\n"
            ": why=first_primary_why  from=4\n"
            "! obstruction q_open  from=3  note=closed"
        )
        self.assertTrue(gates.run_gates(ann_doc, "meta")["all_pass"])
        sm_ann = K.Session(kind="b1")
        m_ann = sm_ann.apply({"op": "merge", "doc_a": ann_doc, "doc_b": ". peer=ok  from=src"})
        self.assertEqual(m_ann, "#m1")
        sm_ann.close()
        self.assertTrue(doc_passes(sm_ann)[0])

        # Semantic value_findings on primary `note=42`:
        sem_note_doc = ". m=42  from=src\n. other=99  from=src\n: note=42  from=2"
        self.assertFalse(gates.g9_provenance(sem_note_doc, "meta")[0])
        rep_sn, notes_sn = gates.repair_provenance(sem_note_doc)
        self.assertTrue(notes_sn)
        self.assertIn(": note=42  from=1", rep_sn)

        # 2. B2: Slot-based `gates.g4_void_cycle` untargeted `!` tail-marking:
        for false_g4 in (
            ": ?note  hint=h\n! unresolved other  note=pending",
            ": ?pending  hint=h\n! unresolved other  note=pending",
            ": ?reason  hint=h\n! unresolved other  reason=pending",
            ": ?unresolved  hint=h\n! unresolved other",
            ": ?obstruction  hint=h\n! obstruction  target=other",
            ": ?target  hint=h\n! obstruction  target=other",
            ": ?field  hint=h\n! schema_change_refused  field=other",
            ": ?not_yet_found  hint=h\n! obstruction  counterexample=not_yet_found",
        ):
            self.assertFalse(gates.g4_void_cycle(false_g4, "meta")[0], false_g4)
        for true_g4 in (
            ": ?dx  hint=h\n! unresolved dx",
            ": ?unresolved  hint=h\n! unresolved unresolved",
            ": ?counterexample  hint=h\n! obstruction  counterexample=not_yet_found  note=none_yet",
        ):
            self.assertTrue(gates.g4_void_cycle(true_g4, "meta")[0], true_g4)

        # 3. B3: Chained-interval boundary with unary `+`/`-` & endpoint `+`-normalization:
        self.assertFalse(gates._text_has_token_boundary("5..+10..20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("5..-10..20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("5..-10..20", "-10..20"))
        self.assertFalse(gates._text_has_token_boundary("5..+10..+20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("5..10..+20", "5..10"))
        self.assertTrue(gates._text_has_token_boundary("+10..20", "10..20"))
        self.assertTrue(gates._text_has_token_boundary("+10..+20", "10..20"))
        self.assertTrue(gates._text_has_token_boundary("10..+20", "10..20"))
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". r=+10..+20")[0]), {"10..20"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". r=10..+20")[0]), {"10..20"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": r=+10..+20")[0]), {"10", "20"})
        chain_plus_doc = ". r=5..+10..20  from=src\n. target=10..+20  from=src\n. obs=10..20  from=1"
        self.assertFalse(gates.g9_provenance(chain_plus_doc, "meta")[0])
        rep_cp, notes_cp = gates.repair_provenance(chain_plus_doc)
        self.assertTrue(notes_cp)
        self.assertIn(". obs=10..20  from=2", rep_cp)
        self.assertTrue(gates.g9_provenance(rep_cp, "meta")[0])

        # 4. B4: Strictly linear O(n) scanning on m >= 500 scientific spans, dotted sci chains, and dot runs:
        t_lin = time.perf_counter()
        sci_500 = " ".join(f"{i}e1" for i in range(1, 501))
        atoms_500 = gates._scan_piece_atoms(sci_500, 0)
        self.assertEqual(len(atoms_500), 500)
        self.assertTrue(gates._text_has_token_boundary(sci_500, "500e1"))
        self.assertFalse(gates._text_has_token_boundary(sci_500, "999e1"))
        dotted_sci_500 = ".".join("1e1" for _ in range(500))
        self.assertEqual(len(gates._scan_piece_atoms(dotted_sci_500, 0)), 1)
        self.assertFalse(gates._text_has_token_boundary(dotted_sci_500, "9e9"))
        dots_probe = ("..1" * 2000)
        self.assertFalse(gates._text_has_token_boundary(dots_probe, ".1"))
        self.assertFalse(gates._text_has_token_boundary("a" + (".1" * 2000), ".1"))
        lin_doc = f". many=\"{sci_500}\"  from=src\n: pick=500e1  from=1"
        self.assertTrue(gates.run_gates(lin_doc, "meta")["all_pass"])
        self.assertLess(time.perf_counter() - t_lin, 5.0)

        # 5. B5: `Session` and `_Emitted` are `@typing.final` (`__final__ is True`, zero `__dict__`, subclassing raises `TypeError`):
        self.assertTrue(getattr(K.Session, "__final__", False))
        self.assertTrue(getattr(K._Emitted, "__final__", False))
        for bad_slots in ((), ("__dict__",), ("__weakref__",), ("extra",), ("__secret",)):
            with self.assertRaises(TypeError):
                type("_BadSlotSub", (K.Session,), {"__slots__": bad_slots})
        with self.assertRaises(TypeError):
            type("_BadEmittedSub", (K._Emitted,), {})

    def test_round27_astra_edge_cases(self):
        # 1. B1: Leading `note=`/`was=`/`now=`/`why=`/`tag=` BEFORE another primary slot is checked as a primary atom:
        for dtag in ("note", "was", "now", "why", "tag"):
            lead_doc = f". {dtag}=red  from=src\n. x=ok  from=src\n: {dtag}=blue  x=ok  from=2"
            self.assertFalse(gates.g9_provenance(lead_doc, "meta")[0], dtag)
            rep_ld, notes_ld = gates.repair_provenance(lead_doc)
            self.assertTrue(notes_ld)
            self.assertIn(f": {dtag}=blue  x=ok  from=1,2", rep_ld)
            self.assertTrue(gates.g9_provenance(rep_ld, "meta")[0])
            sm_ld = K.Session(kind="b1")
            with self.assertRaises(K.KernelError) as cm_ld:
                sm_ld.apply({"op": "merge", "doc_a": lead_doc, "doc_b": ". peer=ok  from=src"})
            self.assertEqual(cm_ld.exception.code, K.E_BAD_ANCHOR)

            # Trailing commentary AFTER `x=ok` remains skipped:
            trail_doc = f". {dtag}=red  from=src\n. x=ok  from=src\n: x=ok  {dtag}=blue  from=2"
            self.assertTrue(gates.g9_provenance(trail_doc, "meta")[0], dtag)

        # 2. B2: `_line_has_measurement_token` skips trailing `note=`/`why=` annotations on `normal` lines
        #    while preserving `resolve.why` evidence links:
        bad_ann_meas = ". m=42  from=src\n. x=ok  note=42  from=src\n: z=42  from=2"
        self.assertFalse(gates.g9_provenance(bad_ann_meas, "meta")[0])
        rep_bam, notes_bam = gates.repair_provenance(bad_ann_meas)
        self.assertTrue(notes_bam)
        self.assertIn(": z=42  from=1", rep_bam)
        self.assertTrue(gates.g9_provenance(rep_bam, "meta")[0])

        res_why_meas = ". r=1.42  from=src\n: ?m  hint=h\n: resolve m  was=U  now=T  from=1,2  why=ratio_1.42_ok\n. m=1.42  from=3"
        self.assertTrue(gates.run_gates(res_why_meas, "meta")["all_pass"])

        # 3. B3: Bare `! unresolved` / `! note` / `! warning` with zero target never closes a void,
        #    and `! schema_change_refused` never counts as a void tail marker even with a target/field:
        for kw_head in ("unresolved", "obstruction", "note", "warning", "exception"):
            self.assertFalse(gates.g4_void_cycle(f": ?{kw_head}  hint=h\n! {kw_head}", "meta")[0], kw_head)
            self.assertTrue(gates.g4_void_cycle(f": ?{kw_head}  hint=h\n! {kw_head} {kw_head}", "meta")[0], kw_head)
        self.assertFalse(gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! schema_change_refused", "meta")[0])
        self.assertFalse(gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! schema_change_refused schema_change_refused", "meta")[0])

        # 4. B4: `Session.__setstate__` enforces `_ground`'s defining-anchor requirement even when `evidence`
        #    contains only external labels (`("lab",)`):
        s_def = K.Session()
        a_def = s_def.apply({"op": "observe", "tag": "x", "value": "v1", "source": "src"})
        s_def.apply({"op": "retract", "tag": "x", "value": "v2", "evidence": [a_def]})
        for forged_op in (
            K._Emitted(kind="infer", anchor="#i1", fields={"tag": "x", "value": "v3", "rail": "T", "evidence": ("lab",), "conf": None, "source": None}, lvl=1, line_num=3),
            K._Emitted(kind="observe", anchor="#o2", fields={"tag": "x", "value": "v3", "rail": "T", "source": None, "evidence": ("lab",)}, lvl=1, line_num=3),
            K._Emitted(kind="retract", anchor="#t2", fields={"tag": "x", "value": "v3", "evidence": (), "source": "lab"}, lvl=1, line_num=3),
            K._Emitted(kind="resolve", anchor="#r1", fields={"tag": "x", "was": "C", "now": "T", "evidence": ("lab",), "why": "ok"}, lvl=1, line_num=3),
            K._Emitted(kind="obstruct", anchor="#b1", fields={"tag": "x", "evidence": ("lab",), "note": "blocked"}, lvl=1, line_num=3),
        ):
            st_f = s_def.__getstate__()
            st_f["_ops"].append(forged_op)
            u_f = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_b4:
                u_f.__setstate__(st_f)
            self.assertEqual(cm_b4.exception.code, K.E_BAD_ANCHOR, forged_op)
            self.assertIn("missing defining anchor", str(cm_b4.exception), forged_op)

        # 5. B5: `Session.__setstate__` rejects undeclared state keys (`_subclass_dict`, `_subclass_slots`, etc.):
        for bad_st_key in ("_subclass_dict", "_subclass_slots", "undeclared_key"):
            u_bad_sk = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_bsk:
                u_bad_sk.__setstate__({"_ops": [], bad_st_key: {"k": 1}})
            self.assertEqual(cm_bsk.exception.code, K.E_BAD_OP)
            self.assertFalse(hasattr(u_bad_sk, "_ops"))

        # 6. B6 + verifier catches: Multi-endpoint interval token, O(n) `_SCI_TOKEN_RE` on `"1"*8000 + "e"`,
        #    and literal `__backref__=42` exclusion:
        iv_80 = "..".join(str(i) for i in range(10, 90))
        val_long_iv = ("99e1 " * 400) + iv_80
        self.assertTrue(gates._text_has_token_boundary(val_long_iv, iv_80))
        self.assertFalse(gates._text_has_token_boundary("5..+" + iv_80, iv_80))

        t_sci_lin = time.perf_counter()
        for bad_sci_probe in (("1" * 8000) + "e", "1." + ("1" * 8000) + "e", "." + ("1" * 8000) + "e"):
            self.assertEqual(len(gates._scan_piece_atoms(bad_sci_probe, 0)), 1)
        self.assertTrue(gates._text_has_token_boundary(("1" * 8000) + "e 42", "42"))
        self.assertLess(time.perf_counter() - t_sci_lin, 5.0)

        bad_lit_br = ". m=42  from=src\n. x=ok  __backref__=42  from=src\n: z=42  from=2"
        self.assertFalse(gates.g9_provenance(bad_lit_br, "meta")[0])

    def test_round28_astra_edge_cases(self):
        # 1. B1: `Session.__setstate__` rejects shadowing any Session API key in state dict:
        for bad_api_k in ("render", "apply", "apply_all", "close", "state", "open_obligations", "annotation", "__repr__"):
            u_sd = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_api:
                u_sd.__setstate__({"_ops": [], bad_api_k: "shadowed"})
            self.assertEqual(cm_api.exception.code, K.E_BAD_OP, bad_api_k)
            self.assertFalse(hasattr(u_sd, "_ops"))

        # 2. B3: `! lvl=1 unresolved` / `! from=1 unresolved` / `! {1} unresolved` never count as target-bearing G4 closures:
        for kw_head in ("unresolved", "obstruction", "note", "warning", "exception"):
            self.assertFalse(gates.g4_void_cycle(f": ?{kw_head}  hint=h\n! lvl=1  {kw_head}", "meta")[0], kw_head)
            self.assertFalse(gates.g4_void_cycle(f": ?{kw_head}  hint=h\n! from=1  {kw_head}", "meta")[0], kw_head)
            self.assertFalse(gates.g4_void_cycle(f": ?{kw_head}  hint=h\n! {{1}}  {kw_head}", "meta")[0], kw_head)
            self.assertTrue(gates.g4_void_cycle(f": ?{kw_head}  hint=h\n! lvl=1  {kw_head} {kw_head}", "meta")[0], kw_head)
        self.assertFalse(gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! lvl=1  schema_change_refused schema_change_refused", "meta")[0])

        # 3. B4: Positional values on `normal` lines (`: reading_42  from=2`) extract measurement tokens properly:
        pos_val_doc = ". m=42  from=src\n. ctrl=ok  from=src\n: reading_42  from=2"
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": reading_42  from=2")[0]), {"42"})
        self.assertFalse(gates.g9_provenance(pos_val_doc, "meta")[0])
        rep_pv, notes_pv = gates.repair_provenance(pos_val_doc)
        self.assertTrue(notes_pv)
        self.assertIn(": reading_42  from=1", rep_pv)
        self.assertEqual(gates.parsed_lines(rep_pv)[-1].from_refs, [1])
        self.assertTrue(gates.g9_provenance(rep_pv, "meta")[0])

        # 4. B5: `resolve` positional target (`sensor42` / `sensor_32GB` / `sensor_v2`) and `resolve ... note=42`
        #    never justify measurement citations, while `resolve.why` and `lvl[1-9]\d*` tower target tokens (`b2_0013`) pass:
        for bad_res_tgt, bad_meas in (("sensor42", "42"), ("sensor_42", "42"), ("sensor_32GB", "32GB"), ("latency_10ms", "10ms"), ("sensor_v2", "v2")):
            res_tgt_doc = f". m={bad_meas}  from=src\n: ?{bad_res_tgt}  hint=h\n: resolve {bad_res_tgt}  was=U  now=T  from=2  why=ok\n: z={bad_meas}  from=3"
            self.assertFalse(gates.g9_provenance(res_tgt_doc, "meta")[0], bad_res_tgt)
            rep_rt, notes_rt = gates.repair_provenance(res_tgt_doc)
            self.assertTrue(notes_rt)
            self.assertIn(f": z={bad_meas}  from=1", rep_rt)
            self.assertEqual(gates.parsed_lines(rep_rt)[-1].from_refs, [1])
        res_note_bad = ". m=42  from=src\n: ?s  hint=h\n: resolve s  was=U  now=T  from=2  why=ok  note=42\n: z=42  from=3"
        self.assertFalse(gates.g9_provenance(res_note_bad, "meta")[0])
        res_why_ok = ". m=42  from=src\n: ?sensor42  hint=h\n: resolve sensor42  was=U  now=T  from=1,2  why=confirmed_42\n: z=42  from=3"
        self.assertTrue(gates.run_gates(res_why_ok, "meta")["all_pass"])
        res_lvl_ok = ". x=ok  from=src\n: ?demand_lvl2_ok  hint=h\n: resolve demand_lvl2_ok  was=U  now=T  from=1,2  why=admissible\n: out=done  basis=lvl2  from=3"
        self.assertTrue(gates.run_gates(res_lvl_ok, "meta")["all_pass"])

        # 5. B6: `gates.py` header accurately states single-token overlap semantics on `value_findings`:
        multi_tok_doc = ". a=42  from=src\n. b=77  from=src\n: both=42_and_77  from=1"
        self.assertTrue(gates.g9_provenance(multi_tok_doc, "meta")[0])

    def test_round29_astra_edge_cases(self):
        # 1. Item 1: `_gate_rail_slots` / `gates.g7_rail_sanity` exclude `resolve` keyword and `was`/`now`/`why`/`note`/`tag`
        #    metadata from `seen_tags` (matching `_op_resolve`), while keeping `resolve` target and smuggled non-`T` rails:
        for meta_k in ("why", "was", "now", "note", "resolve", "tag"):
            self.assertFalse(
                gates.g7_rail_sanity(f": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok\n. {meta_k}!=v", "meta")[0],
                meta_k,
            )
            self.assertFalse(
                gates.g7_rail_sanity(f": ?q  hint=h\n: resolve tag=q  was=U  now=T  from=1  why=ok\n. {meta_k}!=v", "meta")[0],
                meta_k,
            )
            sm_g7 = K.Session(kind="b1")
            with self.assertRaises(K.KernelError) as cm_mg7:
                sm_g7.apply({
                    "op": "merge",
                    "doc_a": ": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok\n. q=1  from=src",
                    "doc_b": f". {meta_k}!=v",
                })
            self.assertEqual(cm_mg7.exception.code, K.E_UNGROUNDED, meta_k)
        self.assertTrue(gates.g7_rail_sanity(": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok\n. q!=v", "meta")[0])
        self.assertTrue(gates.g7_rail_sanity(": ?q  hint=h\n: resolve tag=q  was=U  now=T  from=1  why=ok\n. q!=v", "meta")[0])
        self.assertFalse(gates.g3_con_discipline(": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok^C", "meta")[0])
        self.assertFalse(gates.g7_rail_sanity(": ?q  hint=h\n: resolve q  was=U  now=T  why=ok^F", "meta")[0])

        # 2. Item 2: `gates._line_has_measurement_token` excludes `hint=` unambiguously across `value_findings` and `repair_provenance`:
        for bad_hint_doc, exp_fixed in (
            (". m=42  from=src\n: ?q  hint=42\n: z=42  from=2", ": z=42  from=1"),
            (". other=http2  from=src\n: ?z  hint=http2\n: z=http2  from=2", ": z=http2  from=1"),
            (": ?z\n. s=ok  from=src\n: resolve z  was=U  now=T  from=1,2  why=42\n. u=ok  from=src\n: z=42  from=4", ": z=42  from=3"),
            (". m=resilience4j  from=src\n: ?z  hint=resilience4j,other\n. s=100ms  from=src\n: resolve z  was=U  now=T  from=2,3  why=resilience4j\n: z=resilience4j  from=2,3", ": z=resilience4j  from=1"),
        ):
            self.assertFalse(gates.g9_provenance(bad_hint_doc, "meta")[0], bad_hint_doc)
            rep_h, notes_h = gates.repair_provenance(bad_hint_doc)
            self.assertTrue(notes_h, bad_hint_doc)
            self.assertIn(exp_fixed, rep_h)
            self.assertTrue(gates.g9_provenance(rep_h, "meta")[0], rep_h)
        ambig_res_doc = ": ?z\n. m=42  from=src\n: resolve z  was=U  now=T  from=1,2  why=42\n. u=ok  from=src\n: z=42  from=4"
        self.assertFalse(gates.g9_provenance(ambig_res_doc, "meta")[0])
        self.assertEqual(gates.repair_provenance(ambig_res_doc)[1], [])
        comp_ok = (
            ": ?cb  hint=hystrix,resilience4j,custom\n"
            ". spec  timeout=100ms  from=src\n"
            ": resolve cb  was=U  now=T  from=1,2  why=chose_resilience4j\n"
            ": cb=resilience4j_cb  conf=0.86  from=1,2"
        )
        self.assertTrue(gates.run_gates(comp_ok, "semantize")["all_pass"])

        # 3. Item 3: `Session.__setstate__` enforces canonical `"C"`-over-`"U"` `was=` selection matching `_op_resolve`:
        s_con = K.Session()
        o_con = s_con.apply({"op": "observe", "tag": "x", "value": "1", "rail_hint": "C", "source": "lab"})
        s_con.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [o_con], "why": "settled"})
        self.assertEqual(s_con.ops[1].fields["was"], "C")
        st_con = s_con.__getstate__()
        em_forged_u = K._Emitted(
            kind="resolve",
            anchor="#r1",
            fields={"tag": "x", "was": "U", "now": "T", "evidence": ("#o1",), "why": "settled"},
            lvl=1,
            line_num=2,
        )
        st_con["_ops"] = [st_con["_ops"][0], em_forged_u]
        u_forged_was = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_was:
            u_forged_was.__setstate__(st_con)
        self.assertEqual(cm_was.exception.code, K.E_BAD_OP)

        # 4. Item 4 & 5: `Session` has no `__dict__` (`vars(s)` raises `TypeError`) and cannot be subclassed:
        s_nodict = K.Session()
        with self.assertRaises(TypeError):
            vars(s_nodict)
        self.assertFalse(hasattr(s_nodict, "__dict__"))
        with self.assertRaises(TypeError):
            type("_BadIterSlotSub", (K.Session,), {"__slots__": iter(("extra",))})

        # 6. Item 6: `gates.py` header and `provenance_findings` explicitly specify numeric `from=` precondition:
        self.assertIn("carrying numeric from= line refs", gates.__doc__ or "")
        ext_only = gates.parsed_lines(". x=red  from=lab\n. x=blue  from=ward")
        self.assertEqual(gates.provenance_findings(ext_only), [])
        self.assertTrue(gates.g9_provenance(". x=red  from=lab\n. x=blue  from=ward", "meta")[0])

    def test_round30_astra_edge_cases(self):
        # 1. Item 1: Smuggled non-`T` rail on `resolve` metadata (`why=ok^F`) is checked on that line
        #    yet NEVER registers `why` as a prior observation in `seen_tags` (`gates.g7_rail_sanity` & `merge`):
        smug_why = ": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok^F\n. why!=v"
        self.assertFalse(gates.g7_rail_sanity(smug_why, "meta")[0])
        sm_smug = K.Session(kind="b1")
        with self.assertRaises(K.KernelError) as cm_smug:
            sm_smug.apply({
                "op": "merge",
                "doc_a": ": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok^F\n. q=1  from=src",
                "doc_b": ". why!=v",
            })
        self.assertEqual(cm_smug.exception.code, K.E_UNGROUNDED)

        # 2. Item 2: Non-conservative `~ schema` narrowing within `doc_a` or `doc_b` raises `E_NONCONSERVATIVE`,
        #    while independent peer schemas across `doc_a` and `doc_b` still union cleanly:
        for bad_side in ("doc_a", "doc_b"):
            sm_nc = K.Session(kind="b1")
            narrow_doc = "~ schema s  fields=a,b  lvl=1\n. a=1  from=src\n~ schema s  fields=a  lvl=1"
            ok_doc = ". b=2  from=src"
            with self.assertRaises(K.KernelError) as cm_nc:
                sm_nc.apply({
                    "op": "merge",
                    "doc_a": narrow_doc if bad_side == "doc_a" else ok_doc,
                    "doc_b": ok_doc if bad_side == "doc_a" else narrow_doc,
                })
            self.assertEqual(cm_nc.exception.code, K.E_NONCONSERVATIVE, bad_side)
        sm_peer = K.Session(kind="b1")
        sm_peer.apply({
            "op": "merge",
            "doc_a": "~ schema s  fields=a,b  lvl=1\n. a=1  from=src",
            "doc_b": "~ schema s  fields=a,c  lvl=1\n. c=2  from=src",
        })
        self.assertEqual(sm_peer._schema_fields, ["a", "b", "c"])

        # 3. Item 3: `gates.repair_provenance` re-evaluates measurement candidates against post-repair `from=` set:
        tr_rep = ": ?z  hint=http2\n: resolve z  was=U  now=T  from=1  why=http2\n. z=red  from=src\n: z=http2  from=1"
        self.assertFalse(gates.g9_provenance(tr_rep, "meta")[0])
        rep_txt, rep_notes = gates.repair_provenance(tr_rep)
        self.assertTrue(rep_notes)
        self.assertIn(": z=http2  from=2,3", rep_txt)
        self.assertTrue(gates.run_gates(rep_txt, "meta")["all_pass"], rep_txt)
        self.assertEqual(gates.repair_provenance(rep_txt)[1], [])

        # 4. Item 4: `Session` slot descriptors (`doc_id`, `kind`, `schema_name`) read & write cleanly before ops and survive copy/pickle:
        sc = K.Session(schema_name="s")
        self.assertEqual(sc.schema_name, "s")
        self.assertEqual(sc.doc_id, "doc")
        self.assertEqual(sc.kind, "meta")
        sc.schema_name = "s2"
        self.assertEqual(sc.schema_name, "s2")
        sc.apply({"op": "schema_extend", "fields": ["x"]})
        sc.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        sc.close()
        self.assertIn("~ schema s2  fields=x  lvl=1", sc.render())
        for restored_sc in (copy.copy(sc), copy.deepcopy(sc), pickle.loads(pickle.dumps(sc))):
            self.assertEqual(restored_sc.schema_name, "s2")
            self.assertEqual(restored_sc.render(), sc.render())

    def test_round31_astra_edge_cases(self):
        # 1. B1: `@typing.final` `Session` and `_Emitted` reject subclassing and any class-attribute modification/deletion (`TypeError`):
        for sealed_m in ("render", "close", "apply", "apply_all", "ops", "state", "_verify_surface_gates", "__new__", "__setattr__", "__getstate__", "__setstate__"):
            with self.assertRaises(TypeError, msg=sealed_m):
                type("_BadSub", (K.Session,), {sealed_m: lambda self, *a, **kw: "hijacked"})
            with self.assertRaises(TypeError, msg=sealed_m):
                setattr(K.Session, sealed_m, lambda self, *a, **kw: "hijacked")
        with self.assertRaises(TypeError):
            K.Session.custom_label = "forbidden"  # type: ignore[attr-defined]
        with self.assertRaises(TypeError):
            del K.Session.apply
        with self.assertRaises(TypeError):
            K._Emitted.custom_label = "forbidden"  # type: ignore[attr-defined]

        # 2. B2: `g6_problems` checks individual `fields=` and schema names on both `~ schema` and `~ schema+`:
        for bad_sp in (
            "~ schema+ s  fields=ok,none\n. ok=1  from=src",
            "~ schema+ s  fields=ok,delete_col\n. ok=1  from=src",
            "~ schema+ delete_s  fields=ok\n. ok=1  from=src",
            "! schema_change_refused  none\n. ok=1  from=src",
        ):
            self.assertFalse(gates.g6_retraction_form(bad_sp, "b4")[0], bad_sp)
            sm_sp = K.Session(kind="b1")
            with self.assertRaises(K.KernelError) as cm_sp:
                sm_sp.apply({"op": "merge", "doc_a": bad_sp, "doc_b": ". peer=1  from=src"})
            self.assertEqual(cm_sp.exception.code, K.E_NULL_VALUE, bad_sp)

        # 3. B3: Positional `: resolve demand_lvl2_ok` and keyed `: resolve tag=demand_lvl2_ok` behave identically
        #    in `_line_has_measurement_token`, `g9_provenance`, and `repair_provenance`:
        pos_res = ". m=lvl2  from=src\n: ?demand_lvl2_ok  hint=h\n: resolve demand_lvl2_ok  was=U  now=T  from=2  why=ok\n: out=lvl2  from=3"
        key_res = ". m=lvl2  from=src\n: ?demand_lvl2_ok  hint=h\n: resolve tag=demand_lvl2_ok  was=U  now=T  from=2  why=ok\n: out=lvl2  from=3"
        self.assertTrue(gates.run_gates(pos_res, "b2")["all_pass"])
        self.assertTrue(gates.run_gates(key_res, "b2")["all_pass"])
        self.assertEqual(gates.repair_provenance(pos_res)[1], [])
        self.assertEqual(gates.repair_provenance(key_res)[1], [])

        # 4. B4: Uninitialized `Session.__new__(Session)` and `_Emitted.__new__(_Emitted)` raise `KernelError(E_BAD_OP)`
        #    across all public methods, properties, attribute writes/deletes, and copy/pickle hooks (never raw `AttributeError`):
        u_empty = K.Session.__new__(K.Session)
        for bad_uninit_call in (
            lambda: u_empty.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"}),
            lambda: u_empty.apply_all([]),
            lambda: u_empty.close(),
            lambda: u_empty.render(),
            lambda: u_empty.ops,
            lambda: u_empty.state("x"),
            lambda: u_empty.open_obligations(),
            lambda: u_empty.annotation(),
            lambda: setattr(u_empty, "doc_id", "d"),
            lambda: delattr(u_empty, "doc_id"),
            lambda: copy.copy(u_empty),
            lambda: copy.deepcopy(u_empty),
            lambda: u_empty.__getstate__(),
            lambda: u_empty.__reduce__(),
            lambda: u_empty.__reduce_ex__(4),
            lambda: pickle.dumps(u_empty),
        ):
            with self.assertRaises(K.KernelError) as cm_un:
                bad_uninit_call()
            self.assertEqual(cm_un.exception.code, K.E_BAD_OP)
        ue_empty = K._Emitted.__new__(K._Emitted)
        for bad_ue_call in (
            lambda: copy.copy(ue_empty),
            lambda: copy.deepcopy(ue_empty),
            lambda: ue_empty.__getstate__(),
            lambda: ue_empty.__reduce__(),
            lambda: ue_empty.__reduce_ex__(4),
            lambda: pickle.dumps(ue_empty),
        ):
            with self.assertRaises(K.KernelError) as cm_ue:
                bad_ue_call()
            self.assertEqual(cm_ue.exception.code, K.E_BAD_OP)

    def test_round32_fable_and_astra_edge_cases(self):
        # 1. Seat 1 B-1 & Seat 2 #1/#2: Zero zero-arg `super()` in `wcy_author.py` (`Python >= 3.11.4` `@dataclass(slots=True)`
        #    compatibility) AND single/multiple-inheritance or mixin subclassing of `Session` is rejected with `TypeError`:
        wa_src = (pathlib.Path(K.__file__).resolve()).read_text(encoding="utf-8")
        self.assertNotIn("super().", wa_src)
        empty_mix = type("_EmptyMixin", (), {})
        for bases_attempt in ((K.Session,), (empty_mix, K.Session), (K.Session, empty_mix)):
            with self.assertRaises(TypeError):
                type("_BadSubAttempt", bases_attempt, {})

        # 2. Seat 2 #3: `G8` (`gates.g8_merge_replay` & `wcy_author.extract_merge_sections`) requires 3 pairwise-distinct,
        #    non-empty sections (`source A`, `source B`, `merged` with both sources strictly before `merged`):
        for bad_g8_doc in (
            "# --- source a source b merged ---\n. x=1^T",
            "# --- source A: merged ---\n. x=1^T\n# --- source B ---\n. x=1^T",
            "# --- source A ---\n. x=1^T\n# --- source A ---\n. y=2^T\n# --- source B ---\n. x=1^T\n# --- merged ---\n. x=1^T",
            "# --- merged ---\n. x=1^T\n# --- source A ---\n. x=1^T\n# --- source B ---\n. x=1^T",
            "# --- source alpha ---\n. x=1^T\n# --- source B ---\n. x=1^T\n# --- merged ---\n. x=1^T",
            "# --- source A ---\n# --- source B ---\n# --- merged ---\n# --- resolution ---\n. post=1  from=src",
        ):
            self.assertFalse(gates.g8_merge_replay(bad_g8_doc, "b1")[0], bad_g8_doc)
            with self.assertRaises(K.KernelError):
                K.Session(kind="b1")._verify_surface_gates(bad_g8_doc, check_closure=False, is_merge=True)

        # 3. Seat 2 #4: Full-list `~ schema` enforces cumulative `fields=` superset (`E_NONCONSERVATIVE`),
        #    whereas incremental `~ schema+` appends additive `fields=` (`b4` convention):
        sm_inc = K.Session(kind="b1")
        sm_inc.apply({
            "op": "merge",
            "doc_a": "~ schema s  fields=a,b  lvl=1\n. a=1  from=src\n~ schema+ s  fields=c\n. c=3  from=src",
            "doc_b": ". b=2  from=src",
        })
        self.assertEqual(sm_inc._schema_fields, ["a", "b", "c"])
        sm_drop_after_inc = K.Session(kind="b1")
        with self.assertRaises(K.KernelError) as cm_dai:
            sm_drop_after_inc.apply({
                "op": "merge",
                "doc_a": "~ schema s  fields=a,b  lvl=1\n~ schema+ s  fields=c\n~ schema s  fields=a,b  lvl=1\n. a=1  from=src",
                "doc_b": ". b=2  from=src",
            })
        self.assertEqual(cm_dai.exception.code, K.E_NONCONSERVATIVE)

        # 4. Seat 2 #5: `lvl[1-9]\d*` tower target matching enforces strict `[A-Za-z0-9]` boundaries (`demand_lvl2x` / `demand_lvl20` rejected):
        for bad_lvl_tgt in ("demand_lvl2x", "demand_xlvl2", "demand_lvl20"):
            bad_lvl_doc = f". m=lvl2  from=src\n: ?{bad_lvl_tgt}  hint=h\n: resolve {bad_lvl_tgt}  was=U  now=T  from=2  why=ok\n: out=lvl2  from=3"
            self.assertFalse(gates.g9_provenance(bad_lvl_doc, "b2")[0], bad_lvl_tgt)
            rep_lt, notes_lt = gates.repair_provenance(bad_lvl_doc)
            self.assertTrue(notes_lt, bad_lvl_tgt)
            self.assertIn(": out=lvl2  from=1", rep_lt)

    def test_round33_astra_edge_cases(self):
        # 1. `@typing.final` (`_FinalKernelMeta`) on `Session` and `_Emitted` rejects single/multiple/non-cooperative
        #    mixin subclassing, metaclass subclassing, post-init metaclass instantiation, and unbound wrong-`self` calls:
        class _NonCoopMixin:
            def __init_subclass__(cls, **kwargs):
                pass

            def render(self) -> str:
                return "hijacked"

        for bad_bases in ((_NonCoopMixin, K.Session), (K.Session, _NonCoopMixin), (K._Emitted,), (_NonCoopMixin, K._Emitted)):
            with self.assertRaises(TypeError):
                type("_BadFinalSub", bad_bases, {})
        with self.assertRaises(TypeError):
            type("_BadSubMeta", (type(K.Session),), {})
        with self.assertRaises(TypeError):
            type(K.Session)("_FakeKernelCls", (), {})
        for unbound_call in (
            lambda: K.Session.render(object()),  # type: ignore[arg-type]
            lambda: K.Session.apply(object(), {"op": "act", "verb": "step"}),  # type: ignore[arg-type]
            lambda: K.Session.__init__(object()),  # type: ignore[arg-type]
            lambda: K.Session.__setstate__(object(), {}),  # type: ignore[arg-type]
            lambda: K._Emitted.__init__(object(), "act", "#a1", {}),  # type: ignore[arg-type]
            lambda: K._Emitted.__setstate__(object(), {}),  # type: ignore[arg-type]
        ):
            with self.assertRaises(TypeError):
                unbound_call()

        # 2. Raw `G4` (`gates.g4_void_cycle`) excludes `! schema_change_refused` records and secondary attribute keys
        #    after a positional `!` subject (`! tsan_rerun status=oom_killed`), while preserving `! obstruction counterexample=not_yet_found`:
        for bad_g4_doc in (
            ": ?x  hint=review\n! schema_change_refused  field=x",
            ": ?x  hint=review\n! schema_change_refused  x",
            ": ?x  hint=review\n! lvl=1  schema_change_refused  field=x",
            ": ?status  hint=review\n! tsan_rerun  status=oom_killed  rss=11.4GB  attempts=1",
            ": ?rss  hint=review\n! tsan_rerun  status=oom_killed  rss=11.4GB  attempts=1",
            ": ?x  hint=review\n! field=x  other=1",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_g4_doc, "b4")[0], bad_g4_doc)
        self.assertTrue(gates.g4_void_cycle(": ?counterexample  hint=h\n! obstruction  counterexample=not_yet_found", "meta")[0])
        self.assertFalse(gates.g4_void_cycle(": ?second  hint=h\n! obstruction  counterexample=not_yet_found  second=val", "meta")[0])

        # 3. Raw `G9` (`gates._text_has_token_boundary`) enforces symmetric left+right alphanumeric boundaries on all
        #    letter-bearing tokens (`utf8` vs `utf8mb4`, `2utf8` vs `2utf8mb4`/`x2utf8`, `2d` vs `conv2d`, `32GB` vs `foo32GB`),
        #    while preserving numeric/scientific+unit measurements (`32` in `32GB`, `2e1` in `2e1ms`, `+10ms` for `10ms`):
        for bad_val, bad_tok in (
            ("utf8mb4", "utf8"),
            ("utf80", "utf8"),
            ("2utf8mb4", "2utf8"),
            ("x2utf8", "2utf8"),
            ("conv2d", "2d"),
            ("foo32GB", "32GB"),
            ("32GBx", "32GB"),
            ("foo2e1", "2e1"),
            ("v1..v2beta", "v1..v2"),
        ):
            self.assertFalse(gates._text_has_token_boundary(bad_val, bad_tok), (bad_val, bad_tok))
        for ok_val, ok_tok in (
            ("utf8", "utf8"),
            ("2utf8", "2utf8"),
            ("32GB", "32"),
            ("32GB", "32GB"),
            ("+10ms", "10ms"),
            ("2e1ms", "2e1"),
        ):
            self.assertTrue(gates._text_has_token_boundary(ok_val, ok_tok), (ok_val, ok_tok))
        for pfx in ("utf8", "2utf8"):
            utf_doc = f". enc={pfx}  from=src\n. other={pfx}mb4  from=src\n: out={pfx}  from=2"
            self.assertFalse(gates.g9_provenance(utf_doc, "meta")[0], pfx)
            rep_utf, notes_utf = gates.repair_provenance(utf_doc)
            self.assertTrue(notes_utf, pfx)
            self.assertIn(f": out={pfx}  from=1", rep_utf)
            self.assertTrue(gates.run_gates(rep_utf, "meta")["all_pass"], pfx)

        # 4. Post-render G6 atomic check on `_ deleted _` (which becomes `__deleted__` only after `_v()`):
        s_post_g6 = K.Session()
        self.assert_atomic_rejection(
            s_post_g6,
            {"op": "observe", "tag": "x", "value": "_ deleted _", "source": "lab"},
            K.E_NULL_VALUE,
        )

    def test_round34_astra_edge_cases(self):
        # 1. `G4` distinguishes `! schema_change_refused` head records from explicit unresolved tail targets
        #    naming `?schema_change_refused`:
        self.assertTrue(
            gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! unresolved  schema_change_refused", "meta")[0]
        )
        self.assertTrue(
            gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! note  target=schema_change_refused", "meta")[0]
        )
        self.assertFalse(
            gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! schema_change_refused  schema_change_refused", "meta")[0]
        )
        self.assertFalse(
            gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! lvl=1  schema_change_refused  field=schema_change_refused", "meta")[0]
        )

        # 2. `G9` (`_value_tokens`, `_text_has_token_boundary`, `_line_has_measurement_token`) shares exact Unicode
        #    `isalnum()`/`isnumeric()` boundaries (`한utf8` never yields or matches `utf8`, while `약_12억원` yields `12`):
        for uni_non_match in ("한utf8", "utf8한", "２utf8", "utf8２", "한42", "²42", "42²", "½42", "42½", "작업자_1명_실종_상태"):
            pl_u = gates.parsed_lines(f". b={uni_non_match}  from=src")[0]
            self.assertEqual(gates._value_tokens(pl_u), set(), uni_non_match)
            self.assertFalse(gates._line_has_measurement_token(pl_u, "utf8"), uni_non_match)
            self.assertFalse(gates._line_has_measurement_token(pl_u, "42"), uni_non_match)
        pl_kr_unit = gates.parsed_lines(". loss_estimate=약_12억원  from=src")[0]
        self.assertEqual(gates._value_tokens(pl_kr_unit), {"12"})
        self.assertTrue(gates._line_has_measurement_token(pl_kr_unit, "12"))
        han_utf_doc = ". a=utf8  from=src\n. b=한utf8  from=src\n: c=utf8  from=2"
        self.assertFalse(gates.g9_provenance(han_utf_doc, "meta")[0])
        rep_hu, notes_hu = gates.repair_provenance(han_utf_doc)
        self.assertTrue(notes_hu)
        self.assertIn(": c=utf8  from=1", rep_hu)
        self.assertTrue(gates.run_gates(rep_hu, "meta")["all_pass"])

        # 3. `gates.repair_provenance` prunes impossible self/forward/dangling numeric `from=` refs when valid
        #    prior line refs or named labels remain (e.g. `. x=red / : x=blue from=1,2` -> `: x=blue from=1`):
        for bad_self_doc, expected_sub in (
            (". x=red  from=src\n: x=blue  from=1,2", ": x=blue  from=1"),
            (". x=red  from=src\n: x=blue  from=1,99", ": x=blue  from=1"),
            (". a=1  from=src\n: b=ok  from=1,2", ": b=ok  from=1"),
            (". x=ok  from=2,lab", ". x=ok  from=lab"),
            (". x=ok  from=2  from=lab", ". x=ok  from=lab"),
            (". from=99 | x=ok  from=lab", ". x=ok  from=lab"),
            (". from=99  x=ok  from=lab", ". x=ok  from=lab"),
        ):
            self.assertFalse(gates.g9_provenance(bad_self_doc, "meta")[0], bad_self_doc)
            rep_sd, notes_sd = gates.repair_provenance(bad_self_doc)
            self.assertTrue(notes_sd, bad_self_doc)
            self.assertIn(expected_sub, rep_sd)
            self.assertTrue(gates.run_gates(rep_sd, "meta")["all_pass"], rep_sd)
        for unrepairable_bad_lbl in (". x=1  from=src\n: y=ok  from=2,none", ". x=1  from=src\n: y=ok  from=2,1.5"):
            self.assertEqual(gates.repair_provenance(unrepairable_bad_lbl)[1], [])

        # 4. `_FinalMetaGuard` blocks single- and multiple-inheritance subclassing of `_FinalKernelMeta` even when
        #    a metaclass mixin defines a non-cooperative `__init_subclass__`:
        class _NonCoopMetaMix(type):
            def __init_subclass__(mcls, **kwargs):
                pass

        for bad_meta_bases in ((type(K.Session),), (_NonCoopMetaMix, type(K.Session)), (type(K.Session), _NonCoopMetaMix)):
            with self.assertRaises(TypeError):
                type("_BadSubKernelMeta", bad_meta_bases, {})
        with self.assertRaises(TypeError):
            type(K.Session).extra_flag = 1  # type: ignore[attr-defined]
        with self.assertRaises(TypeError):
            del type(K.Session).__init_subclass__

        # 5. Uninitialized `Session.__new__(Session)` and `_Emitted.__new__(_Emitted)` raise `KernelError(E_BAD_OP)`
        #    on `repr`, `str`, `==`, `!=`, and `hash` (never raw `AttributeError`):
        s_valid = K.Session()
        s_valid.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        e_valid = s_valid.ops[0]
        self.assertIn("Session(", repr(s_valid))
        self.assertIn("_Emitted(", repr(e_valid))
        self.assertEqual(s_valid, copy.copy(s_valid))
        self.assertEqual(e_valid, copy.copy(e_valid))
        self.assertEqual(hash(e_valid), hash(copy.copy(e_valid)))
        s_all9 = K.Session(kind="b1")
        m_anc = s_all9.apply({"op": "merge", "doc_a": ". a=1  from=lab", "doc_b": ". b=2  from=ward"})
        s_all9.apply({"op": "schema_extend", "name": "s9", "fields": ["a", "b", "c"], "refused": "z"})
        o_anc = s_all9.apply({"op": "observe", "tag": "c", "value": 1, "source": "lab"})
        s_all9.apply({"op": "infer", "tag": "c", "value": 1, "evidence": [o_anc, m_anc], "conf": 0.5})
        s_all9.apply({"op": "act", "verb": "step", "params": {"p": 1, "q": True, "r": -0.0}})
        q_anc = s_all9.apply({"op": "query", "tag": "q1", "hint": "h", "conf_range": [0.1, 0.9]})
        s_all9.apply({"op": "resolve", "tag": "q1", "to": "T", "evidence": [q_anc], "why": "ok"})
        q2_anc = s_all9.apply({"op": "query", "tag": "q2", "hint": "h2"})
        s_all9.apply({"op": "obstruct", "tag": "q2", "evidence": [q2_anc], "note": "blocked"})
        s_all9.apply({"op": "retract", "tag": "c", "value": 2, "evidence": [o_anc]})
        self.assertEqual(len({em for em in s_all9.ops}), 10)
        self.assertEqual({em.kind for em in s_all9.ops}, set(K.OPS))
        em_a = K._Emitted("act", "#a1", {"verb": "v", "params": {"k2": 1, "k1": -0.0}, "reason": None})
        em_b = K._Emitted("act", "#a1", {"reason": None, "params": {"k1": False, "k2": 1.0}, "verb": "v"})
        self.assertEqual(em_a, em_b)
        self.assertEqual(hash(em_a), hash(em_b))
        u_sh = K.Session.__new__(K.Session)
        ue_sh = K._Emitted.__new__(K._Emitted)
        for bad_dunder_call in (
            lambda: repr(u_sh),
            lambda: str(u_sh),
            lambda: u_sh == s_valid,
            lambda: s_valid == u_sh,
            lambda: repr(ue_sh),
            lambda: str(ue_sh),
            lambda: ue_sh == e_valid,
            lambda: e_valid == ue_sh,
            lambda: hash(ue_sh),
        ):
            with self.assertRaises(K.KernelError) as cm_du:
                bad_dunder_call()
            self.assertEqual(cm_du.exception.code, K.E_BAD_OP)

    def test_round35_astra_edge_cases(self):
        # 1. `gates.g4_void_cycle` inspects head position only for `schema_change_refused`, so trailing
        #    `schema_change_refused=flag` on `! unresolved x  schema_change_refused=flag` still marks `?x`:
        self.assertTrue(
            gates.g4_void_cycle(": ?x  hint=h\n! unresolved x  schema_change_refused=flag", "meta")[0]
        )
        self.assertTrue(
            gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! schema_change_refused=still_open", "meta")[0]
        )
        self.assertFalse(
            gates.g4_void_cycle(": ?x  hint=h\n! schema_change_refused  field=x", "b4")[0]
        )

        # 2. `gates._line_has_measurement_token` enforces `_text_has_token_boundary` on `resolve` `lvl[1-9][0-9]*`
        #    tower targets (`한lvl2`, `lvl2한`, `lvl2²`, `lvl2２`, `lvl2.5`, `lvl2Ⅳ` rejected; `demand_lvl2_ok` preserved):
        for bad_uni_lvl in ("한lvl2", "lvl2한", "lvl2²", "lvl2２", "lvl2½", "lvl2Ⅳ", "lvl2.5"):
            bad_ul_doc = f". m=lvl2  from=src\n: ?{bad_uni_lvl}  hint=h\n: resolve {bad_uni_lvl}  was=U  now=T  from=2  why=ok\n: out=lvl2  from=3" if "." not in bad_uni_lvl else f". m=lvl2  from=src\n. {bad_uni_lvl}=a  from=src\n. {bad_uni_lvl}!=b  from=src\n: resolve {bad_uni_lvl}  was=C  now=T  from=2,3  why=ok\n: out=lvl2  from=4"
            self.assertFalse(gates.g9_provenance(bad_ul_doc, "b2")[0], bad_uni_lvl)
            rep_ul, notes_ul = gates.repair_provenance(bad_ul_doc)
            self.assertTrue(notes_ul, bad_uni_lvl)
            self.assertIn(": out=lvl2  from=1", rep_ul)
            self.assertTrue(gates.run_gates(rep_ul, "b2")["all_pass"], bad_uni_lvl)
        ok_ul_doc = ". m=ok  from=src\n: ?demand_lvl2_ok  hint=h\n: resolve demand_lvl2_ok  was=U  now=T  from=1,2  why=ok\n: out=lvl2  from=3"
        self.assertTrue(gates.run_gates(ok_ul_doc, "b2")["all_pass"])

        # 3. `gates._value_tokens` and `gates._text_has_token_boundary` share `_scan_value_intervals` (`\.{2,}`),
        #    distinguishing trailing/leading ellipses (`10..20...`, `...10..20`, `...0.10..0.20...`, `10...20`, `...42`)
        #    from chained endpoints (`10..20..30`, `5..+10..20`) and anchored right-endpoint prefixes (`10..202a20`):
        self.assertTrue(gates._text_has_token_boundary("10..20...", "10..20"))
        self.assertTrue(gates._text_has_token_boundary("..10..20", "10..20"))
        self.assertTrue(gates._text_has_token_boundary("...10..20", "10..20"))
        self.assertTrue(gates._text_has_token_boundary("...0.10..0.20...", "0.10..0.20"))
        self.assertTrue(gates._text_has_token_boundary("10..20ms", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("10..202a20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("10..200x20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("10..20..30", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("5..+10..20", "10..20"))
        self.assertFalse(gates._text_has_token_boundary("5..-10..20", "10..20"))
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". m=10....20")[0]), {"10", "20"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". m=10...0.20")[0]), {"10", "0.20"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": m=0...42")[0]), {".42"})
        self.assertTrue(gates._text_has_token_boundary("0...42", ".42"))
        self.assertFalse(gates._text_has_token_boundary("0...42", "42"))
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": out=...42")[0]), {"42"})
        self.assertFalse(gates._text_has_token_boundary("...42", ".42"))
        self.assertTrue(gates._text_has_token_boundary("...42", "42"))
        for ell_raw in ("10..20...", "...10..20"):
            ell_doc = f". m={ell_raw}  from=src\n. ctrl=ok  from=src\n. result=10..20  from=2"
            self.assertFalse(gates.g9_provenance(ell_doc, "meta")[0], ell_raw)
            rep_ell, notes_ell = gates.repair_provenance(ell_doc)
            self.assertTrue(notes_ell, ell_raw)
            self.assertIn(". result=10..20  from=1", rep_ell)
            self.assertTrue(gates.run_gates(rep_ell, "meta")["all_pass"], ell_raw)

        # 4. `snapshot_session_state` distinguishes `0` vs `False` and `-0.0` vs `0.0` alongside rendered bytes:
        s_zero = K.Session()
        s_zero.apply({"op": "act", "verb": "step", "params": {"a": 0, "b": 0.0}})
        s_bool = K.Session()
        s_bool.apply({"op": "act", "verb": "step", "params": {"a": False, "b": 0.0}})
        s_negz = K.Session()
        s_negz.apply({"op": "act", "verb": "step", "params": {"a": 0, "b": -0.0}})
        self.assertNotEqual(snapshot_session_state(s_zero), snapshot_session_state(s_bool))
        self.assertNotEqual(snapshot_session_state(s_zero), snapshot_session_state(s_negz))

    def test_dot_run_self_consistency_fixed_point_repair_and_legacy_merge_restore(self):
        # 1. Single-token lookup shares `_split_dot_run_pieces`, overlapping `val_s.find`, and special-span symmetry
        #    with `_value_tokens` so every extracted measurement token is found in its own source line:
        for sci_ell in ("...1e2", "....1e2", "...+1e2", "1e2...", "note...1e2", "note...10..20", "1e2.3.", "-GB2", "1e21e-21e-2", "0x10.42"):
            ln_sc = gates.parsed_lines(f". m={sci_ell}")[0]
            vtoks_sc = gates._value_tokens(ln_sc)
            self.assertTrue(vtoks_sc, sci_ell)
            for tk_sc in vtoks_sc:
                self.assertTrue(gates._line_has_measurement_token(ln_sc, tk_sc), (sci_ell, tk_sc))
                out_ph = "." if ".." in tk_sc else ":"
                bad_sc_doc = f". m={sci_ell}  from=src\n. ctrl=ok  from=src\n{out_ph} out={tk_sc}  from=2"
                self.assertFalse(gates.g9_provenance(bad_sc_doc, "meta")[0], (sci_ell, tk_sc))
                rep_sc, notes_sc = gates.repair_provenance(bad_sc_doc)
                self.assertTrue(notes_sc, (sci_ell, tk_sc))
                self.assertIn(f"{out_ph} out=" + tk_sc + "  from=1", rep_sc)
                self.assertTrue(gates.run_gates(rep_sc, "meta")["all_pass"], (sci_ell, tk_sc))
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". m=note...1e2")[0]), {"1e2"})
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". m=note...10..20")[0]), {"10..20"})
        self.assertFalse(gates._text_has_token_boundary("0x10.42", "0x10"))
        self.assertFalse(gates._text_has_token_boundary("042.²", "042"))
        self.assertEqual(gates._value_tokens(gates.parsed_lines(". m=042.²")[0]), set())

        rng_sc = random.Random(20261202)
        sc_frags = [
            ".", "..", "...", "....", "+", "-", "+.", "-.", "0", "1", "2", "42", ".42", "0.42",
            "1e2", ".1e2", "+1e2", "-1e2", "+.1e2", "1e2.3", "1e2.3.", "0x10", "+0x10", "-0x10",
            "0b101", "0o77", "ms", "GB", "e", "x", "_", "/", "한", "약_", "억원", "²", "½", "２",
        ]
        for _ in range(1500):
            cand_v = "".join(rng_sc.choice(sc_frags) for _ in range(rng_sc.randint(1, 5)))
            if not cand_v or cand_v.startswith("?") or cand_v in ("true", "false"):
                continue
            for ph_c in (".", ":"):
                p_lns = gates.parsed_lines(f"{ph_c} m={cand_v}")
                if not p_lns:
                    continue
                for tk_c in gates._value_tokens(p_lns[0]):
                    self.assertTrue(gates._line_has_measurement_token(p_lns[0], tk_c), (ph_c, cand_v, tk_c))

        # 2. `gates.repair_provenance` iterates to fixed-point convergence across downstream lines when an earlier
        #    line's `from=` refs change (and forward/dangling `cand_line.from_refs` never mask `resolve.why` tokens):
        cascade_doc = (
            ": resolve z  was=U  now=T  from=2,lab  why=http2\n"
            ": ?z  hint=http2\n"
            ": z=http2  from=2\n"
            "! obstruction z  from=2"
        )
        self.assertFalse(gates.g9_provenance(cascade_doc, "meta")[0])
        rep_cas, notes_cas = gates.repair_provenance(cascade_doc)
        self.assertGreaterEqual(len(notes_cas), 2)
        self.assertIn(": resolve z  was=U  now=T  from=lab  why=http2", rep_cas)
        self.assertIn(": z=http2  from=1", rep_cas)
        self.assertTrue(gates.g9_provenance(rep_cas, "meta")[0], rep_cas)

        cascade_valid_prior = (
            ". ev=99  from=src\n"
            ": ?z  hint=http2\n"
            ": resolve z  was=U  now=T  extra=99  from=2  why=http2\n"
            ": z=http2  from=2"
        )
        self.assertFalse(gates.g9_provenance(cascade_valid_prior, "meta")[0])
        rep_cvp, notes_cvp = gates.repair_provenance(cascade_valid_prior)
        self.assertGreaterEqual(len(notes_cvp), 2)
        self.assertIn(": resolve z  was=U  now=T  extra=99  from=1  why=http2", rep_cvp)
        self.assertIn(": z=http2  from=3", rep_cvp)
        self.assertTrue(gates.run_gates(rep_cvp, "meta")["all_pass"], rep_cvp)

        # 3. Legacy `d945874` merge sessions (without `_ops`/`_b_from_rebased`/`_merge_tag_lines`, where `_op_merge`
        #    did not populate `_defining[tag]` with `#m1`) backfill `#m1` grounding during `__setstate__`, while
        #    v2.1.2 `_ops` states and post-merge defining-anchor omissions continue to fail closed with `E_BAD_ANCHOR`:
        def _mk_leg_em(kind_s: str, anch_s: str, f_s: dict, lvl_s: int = 1):
            em_o = K._Emitted.__new__(K._Emitted)
            em_o.__setstate__({"kind": kind_s, "anchor": anch_s, "fields": f_s, "lvl": lvl_s, "line_num": None})
            return em_o

        for leg_case_ops, doc_a_l, doc_b_l, m_sec_l in (
            (
                [
                    _mk_leg_em("merge", "#m1", {"n_tags": 2}),
                    _mk_leg_em("infer", "#i1", {"tag": "x", "value": "ok", "rail": "T", "evidence": ["lab"], "conf": None, "source": None}),
                ],
                ". x=1  from=src_a",
                ". y=1  from=src_b",
                ". x=merged^T\n. y=merged^T",
            ),
            (
                [
                    _mk_leg_em("merge", "#m1", {"n_tags": 2}),
                    _mk_leg_em("observe", "#o1", {"tag": "x", "value": "v2", "rail": "T", "source": None, "evidence": ["lab"]}),
                    _mk_leg_em("retract", "#t1", {"tag": "y", "value": "v1", "evidence": [], "source": "lab"}),
                ],
                ". x=1  from=src_a",
                ". y!=1  from=src_b",
                ". x=merged^T\n. y=merged^F",
            ),
            (
                [
                    _mk_leg_em("merge", "#m1", {"n_tags": 2}),
                    _mk_leg_em("resolve", "#r1", {"tag": "x", "was": "C", "now": "T", "evidence": ["lab"], "why": "settled"}),
                    _mk_leg_em("obstruct", "#b1", {"tag": "y", "evidence": ["lab"], "note": "blocked"}),
                ],
                ". x=1  from=src_a\n: ?y  hint=h\n. y=1^U  from=src_a",
                ". x!=2  from=src_b",
                ". x=merged^C\n. y=merged^U",
            ),
        ):
            for closed_l in (False, True):
                leg_st = {
                    "doc_id": "leg_m_d94",
                    "kind": "b1",
                    "schema_name": "doc",
                    "ops": leg_case_ops,
                    "_merge_sections": (doc_a_l, doc_b_l, m_sec_l),
                    "_closed": closed_l,
                }
                s_lm = K.Session.__new__(K.Session)
                s_lm.__setstate__(leg_st)
                if not closed_l:
                    s_lm.close()
                self.assertTrue(doc_passes(s_lm)[0], s_lm.render())
                for op_chk in s_lm.ops[1:]:
                    self.assertIn("#m1", op_chk.fields["evidence"])

        # Post-merge second op omitting `#i1` in legacy state still raises E_BAD_ANCHOR, as does v2.1.2 `_ops` tampering:
        bad_second_leg = {
            "doc_id": "bad_leg2",
            "kind": "b1",
            "schema_name": "doc",
            "ops": [
                _mk_leg_em("merge", "#m1", {"n_tags": 2}),
                _mk_leg_em("infer", "#i1", {"tag": "x", "value": "ok1", "rail": "T", "evidence": ["lab"], "conf": None, "source": None}),
                _mk_leg_em("infer", "#i2", {"tag": "x", "value": "ok2", "rail": "T", "evidence": ["lab"], "conf": None, "source": None}),
            ],
            "_merge_sections": (". x=1  from=src_a", ". y=1  from=src_b", ". x=merged^T\n. y=merged^T"),
            "_closed": True,
        }
        u_bleg2 = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_bleg2:
            u_bleg2.__setstate__(bad_second_leg)
        self.assertEqual(cm_bleg2.exception.code, K.E_BAD_ANCHOR)

        s_v2_m = K.Session()
        s_v2_m.apply({"op": "merge", "doc_a": ". x=1  from=src_a", "doc_b": ". y=1  from=src_b"})
        s_v2_m.apply({"op": "infer", "tag": "x", "value": "ok", "evidence": ["lab"]})
        st_v2_tampered = s_v2_m.__getstate__()
        st_v2_tampered["_ops"][1] = K._Emitted(
            kind="infer",
            anchor="#i1",
            fields={"tag": "x", "value": "ok", "rail": "T", "evidence": ("lab",), "conf": None, "source": None},
            lvl=1,
            line_num=st_v2_tampered["_ops"][1].line_num,
        )
        u_v2_t = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_v2t:
            u_v2_t.__setstate__(st_v2_tampered)
        self.assertEqual(cm_v2t.exception.code, K.E_BAD_ANCHOR)

    def test_record_target_g6_parity_and_g5_preserving_provenance_repair(self):
        # 1. Shared G6 checks `resolve`/`obstruction` targets identically across positional and `tag=` notations:
        for bad_rec_line in (
            ": resolve delete_row  was=U  now=T  from=lab  why=ok",
            ": resolve tag=delete_row  was=U  now=T  from=lab  why=ok",
            ": resolve ok_tag  tag=delete_row  was=U  now=T  from=lab  why=ok",
            ': resolve tag="delete row"  was=U  now=T  from=lab  why=ok',
            ": resolve tag=none  was=U  now=T  from=lab  why=ok",
            "! obstruction delete_row  from=lab",
            "! obstruction tag=delete_row  from=lab",
            "! obstruction ok_tag  tag=delete_row  from=lab",
            "! obstruction tag=none  from=lab",
            "~ schema name=delete_row  fields=x  lvl=1",
            '~ schema doc  fields=x,"delete_row"  lvl=1',
            '~ schema doc  fields=x,"none"  lvl=1',
            '~ schema doc  fields=x,""  lvl=1',
            '. z=1  from="delete_row"',
            '. z=1  from="none"',
            '. z=1  from=""',
            '. z=1  from="\u200b"',
            '. z=1  from=lab,"delete_row"',
        ):
            self.assertTrue(K.g6_problems(gates.parsed_lines(bad_rec_line)), bad_rec_line)
            self.assertFalse(gates.g6_retraction_form(bad_rec_line, "meta")[0], bad_rec_line)
            s_m = K.Session()
            self.assert_atomic_rejection(
                s_m,
                {"op": "merge", "doc_a": f": ?x  hint=h\n{bad_rec_line}\n: resolve x  was=U  now=T  from=1  why=ok\n. x=1", "doc_b": ". y=1"},
                K.E_NULL_VALUE,
            )
        for bad_q_op in (
            {"op": "observe", "tag": "z", "value": "1", "source": '"delete_row"'},
            {"op": "observe", "tag": "z", "value": "1", "source": '"none"'},
            {"op": "schema_extend", "name": "doc", "fields": ["z", '"delete_row"']},
            {"op": "schema_extend", "name": "doc", "fields": ["z", '"none"']},
        ):
            s_qo = K.Session()
            self.assert_atomic_rejection(s_qo, bad_q_op, K.E_NULL_VALUE)

        # Positive control: option tag `none` observed at `^C` remains resolvable via positional `: resolve none`:
        s_none_opt = K.Session()
        a_no = s_none_opt.apply({"op": "observe", "tag": "none", "value": "stale_reads", "rail_hint": "C", "source": "lab"})
        s_none_opt.apply({"op": "resolve", "tag": "none", "to": "T", "evidence": [a_no], "why": "confirmed"})
        s_none_opt.close()
        self.assertTrue(doc_passes(s_none_opt)[0])
        self.assertEqual(K.parse_wcy(": obstruction x  from=1")[0].kind, "normal")

        # 2. `gates.repair_provenance` preserves citations needed for G5 `was=` exclusion when repairing G9:
        g5_g9_doc = (
            ". x=red  lvl=1\n"
            ". aux=old  lvl=1\n"
            ": resolve x  was=U  now=T  aux=new  from=1  why=ok  lvl=1"
        )
        self.assertTrue(gates.g5_resolve_integrity(g5_g9_doc, "meta")[0])
        self.assertFalse(gates.g9_provenance(g5_g9_doc, "meta")[0])
        rep_g5, notes_g5 = gates.repair_provenance(g5_g9_doc)
        self.assertTrue(notes_g5)
        self.assertIn("from=1,2", rep_g5)
        self.assertTrue(gates.g5_resolve_integrity(rep_g5, "meta")[0], rep_g5)
        self.assertTrue(gates.g9_provenance(rep_g5, "meta")[0], rep_g5)
        self.assertTrue(gates.run_gates(rep_g5, "meta")["all_pass"], rep_g5)

        # Decoy ref is dropped while G5-lifting ref `1` is preserved (`from=1,2` -> `from=1,3`):
        g5_decoy_doc = (
            ". x=red  lvl=1\n"
            ". decoy=1  lvl=1\n"
            ". aux=old  lvl=1\n"
            ": resolve x  was=U  now=T  aux=new  from=1,2  why=ok  lvl=1"
        )
        rep_g5d, notes_g5d = gates.repair_provenance(g5_decoy_doc)
        self.assertTrue(notes_g5d)
        self.assertIn("from=1,3", rep_g5d)
        self.assertTrue(gates.run_gates(rep_g5d, "meta")["all_pass"], rep_g5d)

        # Irreconcilable G5 vs G9 target refuses to break passing G5 (`notes == []`):
        g5_conflict_doc = (
            ". x=a^C  aux=old  from=src\n"
            ": resolve x  was=C  now=T  from=1  why=step1\n"
            ": resolve x  was=C  now=T  aux=new  from=2  why=step2"
        )
        self.assertTrue(gates.g5_resolve_integrity(g5_conflict_doc, "meta")[0])
        self.assertFalse(gates.g9_provenance(g5_conflict_doc, "meta")[0])
        rep_conf, notes_conf = gates.repair_provenance(g5_conflict_doc)
        self.assertEqual(rep_conf, g5_conflict_doc)
        self.assertEqual(notes_conf, [])
        self.assertTrue(gates.g5_resolve_integrity(rep_conf, "meta")[0])

    def test_metaclass_scalar_guard_merge_section_repair_schema_name_kw_and_g9_doc(self):
        # 1. Exact `is` type checks block custom metaclass `__eq__` spoofing across scalar/container/numeric checks:
        class _SpoofScalarMeta(type):
            def __eq__(cls, other: object) -> bool:
                return True

            def __hash__(cls) -> int:
                return hash(str)

        class _MutableSpoof(metaclass=_SpoofScalarMeta):
            def __init__(self, text_s: str) -> None:
                self.text_s = text_s

            def __str__(self) -> str:
                return self.text_s

            def __len__(self) -> int:
                return 2

            def __iter__(self):
                return iter((0.1, 0.9))

        spoof_val = _MutableSpoof("clean_val")
        s_sp = K.Session()
        for bad_spoof_op in (
            {"op": "observe", "tag": "x", "value": spoof_val, "source": "lab"},
            {"op": "act", "verb": "step", "params": {"p": spoof_val}},
            {"op": "act", "verb": "step", "reason": spoof_val},
            {"op": "query", "tag": "x", "hint": spoof_val},
            {"op": "query", "tag": "x", "conf_range": spoof_val},
            {"op": "infer", "tag": "x", "value": "1", "evidence": spoof_val},
            {"op": "infer", "tag": "x", "value": "1", "evidence": ["lab"], "conf": spoof_val},
            {"op": "schema_extend", "name": "doc", "fields": spoof_val},
        ):
            self.assert_atomic_rejection(s_sp, bad_spoof_op, K.E_BAD_OP)
        with self.assertRaises(K.KernelError) as cm_frz:
            K._freeze_value(spoof_val)
        self.assertEqual(cm_frz.exception.code, K.E_BAD_OP)
        with self.assertRaises(K.KernelError) as cm_em_sp:
            K._Emitted(kind="observe", anchor="#o1", fields={"tag": "x", "value": spoof_val, "rail": "T", "source": "lab", "evidence": ()})
        self.assertEqual(cm_em_sp.exception.code, K.E_BAD_OP)

        # 2. `gates.g9_provenance` and `gates.repair_provenance` (and `Session`) share `merge_source_bounds_by_line`
        #    so `source A` and `source B` neither accept nor fabricate cross-source `from=` citations:
        cross_merge_doc = (
            "# --- source A ---\n"
            ". m=42  from=src_a\n\n"
            "# --- source B ---\n"
            ". ctrl=ok  from=src_b\n"
            ": result=42  from=2\n\n"
            "# --- merged ---\n"
            ". ctrl=merged^T\n"
            ". m=merged^T\n"
            ". result=merged^T"
        )
        self.assertTrue(gates.g9_provenance(cross_merge_doc, "b1")[0])
        rep_cm, notes_cm = gates.repair_provenance(cross_merge_doc)
        self.assertEqual(rep_cm, cross_merge_doc)
        self.assertEqual(notes_cm, [])

        bad_cross_cite = (
            "# --- source A ---\n"
            ". m=42  from=src_a\n\n"
            "# --- source B ---\n"
            ". ctrl=ok  from=src_b\n"
            ": result=42  from=1\n\n"
            "# --- merged ---\n"
            ". ctrl=ok^T\n"
            ". m=42^T\n"
            ". result=42^T"
        )
        ok_bcc, det_bcc = gates.g9_provenance(bad_cross_cite, "b1")
        self.assertFalse(ok_bcc)
        self.assertIn("crosses independent merge source boundary", det_bcc)
        with self.assertRaises(K.KernelError) as cm_bcc:
            K.Session(kind="b1")._verify_surface_gates(bad_cross_cite, check_closure=True, is_merge=True)
        self.assertEqual(cm_bcc.exception.code, K.E_BAD_ANCHOR)

        s_iso_val = K.Session(kind="b1")
        s_iso_val.apply({"op": "merge", "doc_a": ". m=42  from=sa", "doc_b": ". ctrl=ok  from=sb\n: status=42  from=1"})
        s_iso_val.close()
        self.assertTrue(doc_passes(s_iso_val)[0], s_iso_val.render())
        self.assertEqual(gates.value_findings(gates.parsed_lines(s_iso_val.render())), [])

        s_iso_tag = K.Session(kind="b1")
        m_iso_tag = s_iso_tag.apply({"op": "merge", "doc_a": ". m=1  from=sa", "doc_b": ". ctrl=ok  from=sb\n: m!=1  from=1"})
        s_iso_tag.apply({"op": "resolve", "tag": "m", "to": "T", "evidence": [m_iso_tag], "why": "settled"})
        s_iso_tag.close()
        self.assertTrue(doc_passes(s_iso_tag)[0], s_iso_tag.render())
        self.assertEqual(gates.provenance_findings(gates.parsed_lines(s_iso_tag.render())), [])
        self.assertEqual(pickle.loads(pickle.dumps(s_iso_tag)).render(), s_iso_tag.render())

        # Cross-source G7 isolation: `source B` `. x!=1` without local ground or prior `source B` mention fails G7 & _verify_surface_gates:
        bad_g7_cross = (
            "# --- source A ---\n"
            ". x=1  from=sa\n\n"
            "# --- source B ---\n"
            ". x!=1\n\n"
            "# --- merged ---\n"
            ". x=1^C\n"
            ": resolve x  was=C  now=T  from=3  why=ok"
        )
        self.assertFalse(gates.g7_rail_sanity(bad_g7_cross, "b1")[0])
        with self.assertRaises(K.KernelError) as cm_g7c:
            K.Session(kind="b1")._verify_surface_gates(bad_g7_cross, check_closure=True, is_merge=True)
        self.assertEqual(cm_g7c.exception.code, K.E_UNGROUNDED)

        # `G5` / `state_before` / `Session` / `repair_provenance` merge-source isolation parity:
        # (a) Conforming `Session(merge)` where `doc_a` observes `x=red` (`T`) and `doc_b` queries & resolves `?x` (`was=U`):
        s_g5_iso = K.Session(kind="b1")
        s_g5_iso.apply({"op": "merge", "doc_a": ". x=red  from=sa", "doc_b": ": ?x  hint=h\n: resolve x  was=U  now=T  from=1  why=ok"})
        s_g5_iso.close()
        self.assertTrue(doc_passes(s_g5_iso)[0], s_g5_iso.render())
        self.assertEqual(pickle.loads(pickle.dumps(s_g5_iso)).render(), s_g5_iso.render())

        # (b) Cross-source `from=1` on `resolve` in `source B` fails BOTH `G5` and `G9`, and `repair_provenance` prunes `1` -> `from=lab`:
        g5_cross_cite = (
            "# --- source A ---\n"
            ". x=1  from=sa\n\n"
            "# --- source B ---\n"
            ": resolve x  was=U  now=T  from=1,lab  why=ok\n\n"
            "# --- merged ---\n"
            ". x=1^T"
        )
        self.assertFalse(gates.g5_resolve_integrity(g5_cross_cite, "b1")[0])
        self.assertFalse(gates.g9_provenance(g5_cross_cite, "b1")[0])
        rep_g5c, notes_g5c = gates.repair_provenance(g5_cross_cite)
        self.assertTrue(notes_g5c)
        self.assertIn(": resolve x  was=U  now=T  from=lab  why=ok", rep_g5c)
        self.assertTrue(gates.run_gates(rep_g5c, "b1")["all_pass"], rep_g5c)

        # (c) Cross-source `^C` borrowed from `source A` by `source B` `resolve` (`was=C`) fails `G5` & `_verify_surface_gates`:
        g5_borrow_con = (
            "# --- source A ---\n"
            ". x=1^T  from=sa\n"
            ". x=2^F  from=1\n\n"
            "# --- source B ---\n"
            ": resolve x  was=C  now=T  from=lab  why=b_bogus\n\n"
            "# --- merged ---\n"
            ". x=1^C\n"
            ": resolve x  was=C  now=T  from=4  why=post"
        )
        self.assertFalse(gates.g5_resolve_integrity(g5_borrow_con, "b1")[0])
        with self.assertRaises(K.KernelError) as cm_g5bc:
            K.Session(kind="b1")._verify_surface_gates(g5_borrow_con, check_closure=True, is_merge=True)
        self.assertEqual(cm_g5bc.exception.code, K.E_NOT_OPEN)

        # (d) In-scope `source B` lifting ref (`from=2`) is preserved across both `repair_provenance` loops:
        b_lift_doc = (
            "# --- source A ---\n"
            ". peer=ok  from=sa\n\n"
            "# --- source B ---\n"
            ". x=1  from=sb\n"
            ". aux=old  from=sb\n"
            ": resolve x  was=U  now=T  aux=new  from=1,2  why=ok\n\n"
            "# --- merged ---\n"
            ". aux=new^T\n"
            ". peer=ok^T\n"
            ". x=1^T"
        )
        rep_bl, notes_bl = gates.repair_provenance(b_lift_doc)
        self.assertTrue(notes_bl)
        self.assertIn(": resolve x  was=U  now=T  aux=new  from=2,3  why=ok", rep_bl)
        self.assertTrue(gates.run_gates(rep_bl, "b1")["all_pass"], rep_bl)

        b_lift_tail = (
            "# --- source A ---\n"
            ". peer=ok  from=sa\n\n"
            "# --- source B ---\n"
            ". x=1  from=sb\n"
            ": resolve x  was=U  now=T  from=1,2  why=ok\n\n"
            "# --- merged ---\n"
            ". peer=ok^T\n"
            ". x=1^T"
        )
        rep_blt, notes_blt = gates.repair_provenance(b_lift_tail)
        self.assertTrue(notes_blt)
        self.assertIn(": resolve x  was=U  now=T  from=2  why=ok", rep_blt)
        self.assertTrue(gates.run_gates(rep_blt, "b1")["all_pass"], rep_blt)

        self.assertEqual(K.merge_source_bounds_by_line("# --- source A ---\n. m=42  from=sa\n: result=42  from=1"), {})

        local_b_merge_doc = (
            "# --- source A ---\n"
            ". m=42  from=src_a\n\n"
            "# --- source B ---\n"
            ". m=42  from=src_b\n"
            ". ctrl=ok  from=src_b\n"
            ": result=42  from=3\n\n"
            "# --- merged ---\n"
            ". ctrl=merged^T\n"
            ". m=merged^T\n"
            ". result=merged^T"
        )
        rep_lb, notes_lb = gates.repair_provenance(local_b_merge_doc)
        self.assertTrue(notes_lb)
        self.assertIn(": result=42  from=2", rep_lb)
        self.assertTrue(gates.run_gates(rep_lb, "b1")["all_pass"], rep_lb)

        # G6 action verb after structural slot (`> lvl=1 none`, `> conf=0.5 delete+row`):
        for bad_act_ln in ("> lvl=1 none\n. x=1  from=sa", "> conf=0.5 delete+row\n. x=1  from=sa"):
            self.assertFalse(gates.g6_retraction_form(bad_act_ln, "meta")[0], bad_act_ln)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bad_act_ln, "doc_b": ". y=1  from=sb"},
                K.E_NULL_VALUE,
            )

        # Trailing dual-annotation commentary (`. x=ok  note=memo`) does not manufacture lattice conflicts,
        # G8/Session merge conflicts, or G7 prior observations, while leading/standalone `. note=memo` retains full data-atom lattice participation:
        trail_note_doc = ". x=ok  note=memo  from=src\n. note!=stale  from=lab"
        self.assertTrue(gates.run_gates(trail_note_doc, "meta")["all_pass"], trail_note_doc)
        self.assertFalse(gates.g7_rail_sanity(". x=ok  note=memo  from=src\n. note!=stale", "meta")[0])
        lead_note_doc = ". note=memo  x=ok  from=src\n. note!=stale  from=lab"
        self.assertFalse(gates.g3_con_discipline(lead_note_doc, "meta")[0])
        sm_trail_m = K.Session(kind="b1")
        sm_trail_m.apply({"op": "merge", "doc_a": ". x=ok  note=memo  from=sa", "doc_b": ". note!=stale  from=sb"})
        sm_trail_m.close()
        self.assertIn(". note=merged^F\n. x=merged^T", sm_trail_m.render())
        self.assertTrue(doc_passes(sm_trail_m)[0], sm_trail_m.render())

        # `repair_provenance` preserves causal citations on other tags when adding missing defining lines (both with and without fresh digits):
        causal_doc = ". permit=revoked  from=src\n. shipment=planned  from=src\n: shipment=blocked  from=1"
        rep_caus, notes_caus = gates.repair_provenance(causal_doc)
        self.assertTrue(notes_caus)
        self.assertIn(": shipment=blocked  from=1,2", rep_caus)
        self.assertEqual(gates.parsed_lines(rep_caus)[-1].from_refs, [1, 2])
        self.assertTrue(gates.run_gates(rep_caus, "meta")["all_pass"], rep_caus)

        causal_num_doc = ". permit=revoked  from=lab24\n. delay_hours=0  from=src\n: delay_hours=24  from=1"
        rep_cnum, notes_cnum = gates.repair_provenance(causal_num_doc)
        self.assertTrue(notes_cnum)
        self.assertIn(": delay_hours=24  from=1,2", rep_cnum)
        self.assertEqual(gates.parsed_lines(rep_cnum)[-1].from_refs, [1, 2])
        self.assertTrue(gates.run_gates(rep_cnum, "meta")["all_pass"], rep_cnum)

        causal_note_doc = ". permit=revoked  note=ref24  from=lab24\n. delay_hours=0  from=src\n: delay_hours=24  from=1"
        rep_cnote, notes_cnote = gates.repair_provenance(causal_note_doc)
        self.assertTrue(notes_cnote)
        self.assertIn(": delay_hours=24  from=1,2", rep_cnote)
        self.assertEqual(gates.parsed_lines(rep_cnote)[-1].from_refs, [1, 2])
        self.assertTrue(gates.run_gates(rep_cnote, "meta")["all_pass"], rep_cnote)

        causal_grounded_meas_doc = (
            ". permit=revoked  from=src\n"
            ". shipment=planned  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked  weight=42  from=1,3"
        )
        rep_cgm, notes_cgm = gates.repair_provenance(causal_grounded_meas_doc)
        self.assertTrue(notes_cgm)
        self.assertEqual(gates.parsed_lines(rep_cgm)[-1].from_refs, [1, 2, 3])
        self.assertTrue(gates.run_gates(rep_cgm, "meta")["all_pass"], rep_cgm)

        causal_code_doc = (
            ". permit=revoked  note=code1042  from=src\n"
            ". shipment=planned  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked  weight=42  from=1,3"
        )
        rep_ccode, notes_ccode = gates.repair_provenance(causal_code_doc)
        self.assertTrue(notes_ccode)
        self.assertEqual(gates.parsed_lines(rep_ccode)[-1].from_refs, [1, 2, 3])
        self.assertTrue(gates.run_gates(rep_ccode, "meta")["all_pass"], rep_ccode)

        rep_sub_only, _ = gates.repair_provenance(". x=red  from=src\n. c=1420  from=src\n: x=42  from=2")
        self.assertEqual(rep_sub_only.splitlines()[-1], ": x=42  from=1")
        self.assertEqual(gates.parsed_lines(rep_sub_only)[-1].from_refs, [1])

        # Raw G4 subject-slot grammar requires T-rail across head, status, wrapper, and subject slots:
        for bad_g4_prose in (
            ': ?x  hint=h\n! warning battery "x is healthy"',
            ": ?x  hint=h\n! warning battery x",
            ': ?x  hint=h\n! warning "x"',
            ': ?x  hint=h\n! note target="x is healthy"',
            ': ?x  hint=h\n! unresolved battery "x is healthy"',
            ": ?x  hint=h\n! warning target!=x",
            ": ?x  hint=h\n! warning target=x^F",
            ": ?x  hint=h\n! warning target=x^C",
            ": ?x  hint=h\n! unresolved x^F",
            ": ?x  hint=h\n! unresolved^F x",
            ": ?x  hint=h\n! warning^F target=x",
            ": ?x  hint=h\n! obstruction^F x  from=1  note=ok",
            ": ?x  hint=h\n! obstruction tag!=x  from=1  note=ok",
            ": ?x  hint=h\n! obstruction x^F  from=1  note=ok",
            ": ?x  hint=h\n! x  status!=unavailable",
            ": ?x  hint=h\n! unresolved x  note!=bad",
            ": ?x  hint=h\n! lvl=1^F  unresolved x",
            ": ?x  hint=h\n! obstruction x!=ok",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_g4_prose, "meta")[0], bad_g4_prose)
        self.assertTrue(gates.g4_void_cycle(": ?x  hint=h\n! unresolved x", "meta")[0])
        self.assertTrue(gates.g4_void_cycle(": ?x  hint=h\n! warning target=x", "meta")[0])

        # Merge-role presence enforces G8 under both `kind="meta"` and `kind="b1"`, including out-of-order/duplicate/empty sections:
        for malformed_merge_doc in (
            "# --- source A ---\n. x=red  from=sa\n\n# --- source B ---\n. aux=ok  from=sb\n: x=blue  from=2\n\n# --- merged ---\n. invented=ok",
            "# --- merged ---\n. x=1^T\n\n# --- source A ---\n. x=1  from=sa\n\n# --- source B ---\n. x=1  from=sb",
            "# --- source A ---\n. x=1  from=sa\n\n# --- source A ---\n. x=1  from=sa\n\n# --- source B ---\n. x=1  from=sb\n\n# --- merged ---\n. x=1^T",
            "# --- source A ---\n\n# --- source B ---\n. x=1  from=sb\n\n# --- merged ---\n. x=1^T",
        ):
            for k_chk in ("meta", "b1"):
                self.assertFalse(gates.g8_merge_replay(malformed_merge_doc, k_chk)[0], (k_chk, malformed_merge_doc))
                self.assertFalse(gates.run_gates(malformed_merge_doc, k_chk)["all_pass"], (k_chk, malformed_merge_doc))

        # Causal premise with auxiliary identifier `serial=SKU42`, `conf=0.42`, or compound `permit=revoked_for_SKU42`
        # is preserved (`[1, 2, 3]`), and `: decision=approved_at_42 from=1` preserves `. approval=granted` (`[1, 2]`):
        for lead_causal_ln in (
            ". permit=revoked  serial=SKU42  from=src\n",
            ". permit=revoked  conf=0.42  from=src\n",
            ". permit=revoked_for_SKU42  from=src\n",
        ):
            for sku_causal_tail in (": shipment=blocked  weight=42  from=1,3", ": shipment=blocked  weight=42  from=1,2"):
                sku_causal_doc = (
                    lead_causal_ln
                    + ". shipment=planned  from=src\n"
                    + ". weight=42  from=src\n"
                    + sku_causal_tail
                )
                rep_sc, notes_sc = gates.repair_provenance(sku_causal_doc)
                self.assertTrue(notes_sc)
                self.assertEqual(gates.parsed_lines(rep_sc)[-1].from_refs, [1, 2, 3], rep_sc)
                self.assertTrue(gates.run_gates(rep_sc, "meta")["all_pass"], rep_sc)
        rep_dec42, notes_dec42 = gates.repair_provenance(
            ". approval=granted  from=src\n. reading=42  from=src\n: decision=approved_at_42  from=1"
        )
        self.assertTrue(notes_dec42)
        self.assertEqual(gates.parsed_lines(rep_dec42)[-1].from_refs, [1, 2], rep_dec42)
        self.assertTrue(gates.run_gates(rep_dec42, "meta")["all_pass"], rep_dec42)
        rep_conf_decoy, _ = gates.repair_provenance(". x=red  from=src\n. conf=0.42  from=src\n: x=42  from=2")
        self.assertEqual(gates.parsed_lines(rep_conf_decoy)[-1].from_refs, [1])

        # `open_obligations()` and `close()` agree across `_op_merge` and `__setstate__` on non-T-rail `obstruction`:
        s_ob_f = K.Session(kind="b1")
        s_ob_f.apply({
            "op": "merge",
            "doc_a": ": ?q  hint=h\n! obstruction q  from=1  note=held^F",
            "doc_b": ". peer=ok  from=sb",
        })
        self.assertEqual(s_ob_f.open_obligations()["open_void"], ["q"])
        s_ob_f_unp = pickle.loads(pickle.dumps(s_ob_f))
        self.assertEqual(s_ob_f_unp.open_obligations()["open_void"], ["q"])
        for sess_chk in (s_ob_f, s_ob_f_unp):
            with self.assertRaises(K.KernelError) as cm_obf:
                sess_chk.close()
            self.assertEqual(cm_obf.exception.code, K.E_OPEN_VOID)
        s_con_f = K.Session(kind="b1")
        s_con_f.apply({
            "op": "merge",
            "doc_a": ". q=1  from=sa\n. q!=1  from=sa\n! obstruction q  from=1,2  note=held^F",
            "doc_b": ". peer=ok  from=sb",
        })
        self.assertEqual(s_con_f.open_obligations()["open_con"], ["q"])
        self.assertEqual(pickle.loads(pickle.dumps(s_con_f)).open_obligations()["open_con"], ["q"])
        with self.assertRaises(K.KernelError) as cm_conf:
            s_con_f.close()
        self.assertEqual(cm_conf.exception.code, K.E_OPEN_CON)

        sm_obs_f = K.Session(kind="b1")
        m1_rf = sm_obs_f.apply({
            "op": "merge",
            "doc_a": ": ?q  hint=h\n! obstruction q^F  from=1  note=bad\n. a=1  from=sa",
            "doc_b": ". b=2  from=sb",
        })
        self.assertEqual(sm_obs_f.open_obligations(), {"open_con": [], "open_void": ["q"]})
        sm_obs_f.apply({"op": "resolve", "tag": "q", "to": "T", "evidence": [m1_rf], "why": "fix"})
        sm_obs_f.close()
        self.assertTrue(doc_passes(sm_obs_f)[0], sm_obs_f.render())

        # Round 47 regressions:
        # (a) Cf-normalized `?`-void parity across `Session.query`, `Session.merge`, `g6_problems`, and `G4`/`G6`:
        for cf_void_bad in ("n\u200bone", "del\u200bete", "\u200b"):
            self.assert_atomic_rejection(
                K.Session(), {"op": "query", "tag": cf_void_bad}, K.E_NULL_VALUE
            )
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f": ?{cf_void_bad}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
            self.assertFalse(gates.g6_retraction_form(f": ?{cf_void_bad}", "meta")[0], cf_void_bad)
        for raw_q_bad in (": ?", ": ?n\u200bil", ": ?undef\u200bined", ": ?none^C", ': "?none"', ': "?n\u200bone"', ": ?del\u200bete-all"):
            self.assertFalse(gates.g6_retraction_form(raw_q_bad, "meta")[0], raw_q_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{raw_q_bad}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
        self.assertFalse(gates.g4_void_cycle(": ?q\u200b  hint=h\n. a=1  from=sa", "meta")[0])
        self.assertTrue(
            gates.run_gates(": ?q\u200b  hint=h\n: resolve q  was=U  now=T  from=1  why=ok", "meta")["all_pass"]
        )
        self.assert_atomic_rejection(
            K.Session(), {"op": "query", "tag": "q\u200b"}, K.E_BAD_OP
        )
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": ": ?q\u200b  hint=h\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
            K.E_BAD_OP,
        )
        sm_clean_v = K.Session(kind="b1")
        m_clean_v = sm_clean_v.apply({"op": "merge", "doc_a": ": ?q  hint=h\n. a=1  from=sa", "doc_b": ". b=2  from=sb"})
        self.assertEqual(sm_clean_v.open_obligations(), {"open_con": [], "open_void": ["q"]})
        sm_clean_v.apply({"op": "resolve", "tag": "q", "to": "T", "evidence": [m_clean_v], "why": "settled"})
        sm_clean_v.close()
        self.assertTrue(doc_passes(sm_clean_v)[0], sm_clean_v.render())
        import wcy_parser as _wp_mod
        self.assertEqual(
            [ln.void_tags for ln in _wp_mod.flatten(_wp_mod.parse_wcy(sm_clean_v.render()))],
            [ln.void_tags for ln in gates.parsed_lines(sm_clean_v.render())],
        )
        self.assertFalse(gates.g5_resolve_integrity(". x=1  from=sa\n: resolve ?q\u200b  was=U  now=T  from=1  why=ok", "meta")[0])
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": ". x=1  from=sa\n: resolve ?q\u200b  was=U  now=T  from=1  why=ok", "doc_b": ". b=2  from=sb"},
            K.E_BAD_OP,
        )
        for cf_res_pair in (
            ": ?x  hint=hx\n: resolve ?q\u200b x  was=U  now=T  from=1  why=ok\n: resolve q  was=U  now=T  from=2  why=ok",
            ": ?x  hint=hx\n: ?q\u200b resolve x  was=U  now=T  from=1  why=ok\n: resolve q  was=U  now=T  from=2  why=ok",
        ):
            self.assertTrue(gates.run_gates(cf_res_pair, "meta")["all_pass"], cf_res_pair)

        # (b) `is_valid_closure_record` / `G3` / `G4` / `G5` / `state_before` / `replay_states` / `merge` reject
        #     non-asserting core rails (`now=T^U`, `q^F`, `was=U^U`, `resolve^U`) and non-resolved `now=U`:
        for bad_res_ln in (
            ": resolve q  was=U  now=T^U  from=1  why=ok",
            ": resolve q^F  was=U  now=T  from=1  why=bad",
            ": resolve q^U  was=U  now=T  from=1  why=bad",
            ": resolve^U q  was=U  now=T  from=1  why=bad",
            ": resolve q  was=U^U  now=T  from=1  why=bad",
            ": resolve q  was=U  now=U  from=1  why=pending",
        ):
            v_doc_bad = f": ?q  hint=h\n{bad_res_ln}"
            self.assertFalse(K.is_valid_closure_record(gates.parsed_lines(v_doc_bad)[-1]), bad_res_ln)
            self.assertFalse(gates.g4_void_cycle(v_doc_bad, "meta")[0], bad_res_ln)
            self.assertFalse(gates.g5_resolve_integrity(v_doc_bad, "meta")[0], bad_res_ln)
            self.assertEqual(gates.state_before(gates.parsed_lines(v_doc_bad + "\n. z=1  from=sa"), 3)[0].get("q"), "U")
            self.assertEqual(gates.replay_states(gates.parsed_lines(v_doc_bad))[-1]["after"].get("q"), "U")
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{v_doc_bad}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_BAD_OP,
            )
        con_now_u = ". x=v^C  from=lab\n: ?x  hint=h\n: resolve x  was=C  now=U  from=1  why=pending"
        self.assertFalse(gates.g3_con_discipline(con_now_u, "meta")[0])
        self.assertFalse(gates.g4_void_cycle(con_now_u, "meta")[0])
        self.assertFalse(gates.g5_resolve_integrity(con_now_u, "meta")[0])

        # (c) `repair_provenance` preserves causal citations across digit-bearing keys (`permit_42`) and hyphenated prose (`approved-at-42`):
        permit_42_doc = (
            ". permit_42=revoked  from=src\n"
            ". shipment=planned  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked_by_permit_42  weight=42  from=1,3"
        )
        rep_p42, notes_p42 = gates.repair_provenance(permit_42_doc)
        self.assertTrue(notes_p42)
        self.assertEqual(gates.parsed_lines(rep_p42)[-1].from_refs, [1, 2, 3])
        self.assertTrue(gates.run_gates(rep_p42, "meta")["all_pass"], rep_p42)

        hyphen_causal_doc = (
            ". approval=granted  from=src\n"
            ". reading=42  from=src\n"
            ": decision=approved-at-42  from=1"
        )
        rep_hc, notes_hc = gates.repair_provenance(hyphen_causal_doc)
        self.assertTrue(notes_hc)
        self.assertEqual(gates.parsed_lines(rep_hc)[-1].from_refs, [1, 2])
        self.assertTrue(gates.run_gates(rep_hc, "meta")["all_pass"], rep_hc)

        # (d) Unicode minus `U+2212` (`−42`, `1e−42`) preserves negative sign across `_scan_piece_atoms`, `_value_tokens`, and `_text_has_token_boundary`:
        uni_minus_doc = ". a=42  from=src\n. b=\u221242  from=src\n: c=42  from=2"
        self.assertEqual(gates._value_tokens(gates.parsed_lines(uni_minus_doc)[1]), {"-42"})
        self.assertFalse(gates._text_has_token_boundary("\u221242", "42"))
        self.assertFalse(gates._text_has_token_boundary("1e\u221242", "42"))
        self.assertTrue(gates._text_has_token_boundary("\u221242", "-42"))
        self.assertTrue(gates._text_has_token_boundary("\u221242", "\u221242"))
        vf_um = gates.value_findings(gates.parsed_lines(uni_minus_doc))
        self.assertEqual(len(vf_um), 1)
        self.assertFalse(vf_um[0]["ok"])
        self.assertEqual(vf_um[0]["unique"], {"42": 1})
        self.assertFalse(gates.g9_provenance(uni_minus_doc, "meta")[0])
        rep_um, notes_um = gates.repair_provenance(uni_minus_doc)
        self.assertTrue(notes_um)
        self.assertEqual(gates.parsed_lines(rep_um)[-1].from_refs, [1])
        self.assertTrue(gates.run_gates(rep_um, "meta")["all_pass"], rep_um)

        # Round 48 regressions:
        # (1) G6 `Cf` + rail-suffix order (`?none^\u200bC`, `. x=none^\u200bC`, `> delete^\u200bT`):
        for cf_rail_bad in (": ?none^\u200bC", ". x=none^\u200bC  from=sa", "> delete^\u200bT  p=1", ". x=1  from=none^\u200bC"):
            self.assertFalse(gates.g6_retraction_form(cf_rail_bad, "meta")[0], cf_rail_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{cf_rail_bad}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
        self.assert_atomic_rejection(
            K.Session(), {"op": "observe", "tag": "x", "value": "none^\u200bC", "source": "lab"}, K.E_NULL_VALUE
        )
        self.assert_atomic_rejection(
            K.Session(), {"op": "query", "tag": "none^\u200bC"}, K.E_NULL_VALUE
        )
        self.assert_atomic_rejection(
            K.Session(), {"op": "act", "verb": "delete^\u200bT"}, K.E_NULL_VALUE
        )

        # (2) `obstruction` carrying void slot (`! obstruction q ?q`) is non-closing (not all-`T`-rail):
        obs_with_void = ": ?q  hint=h\n! obstruction q ?q  from=1"
        self.assertFalse(K.is_valid_closure_record(gates.parsed_lines(obs_with_void)[-1]))
        self.assertFalse(gates.g4_void_cycle(obs_with_void, "meta")[0])
        sm_obs_void = K.Session(kind="b1")
        m_ov = sm_obs_void.apply({"op": "merge", "doc_a": f"{obs_with_void}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"})
        self.assertEqual(sm_obs_void.open_obligations(), {"open_con": [], "open_void": ["q"]})
        sm_obs_void.apply({"op": "resolve", "tag": "q", "to": "T", "evidence": [m_ov], "why": "ok"})
        sm_obs_void.close()
        self.assertTrue(doc_passes(sm_obs_void)[0], sm_obs_void.render())

        # (3) Ambiguous multi-dot `conf_range=10...42` / `1...5` rejected in `merge` and ignored as G9 `conf_range` ground:
        for bad_cr_dots in (": ?q  conf_range=10...42", ": ?q  conf_range=1...5", ": ?q  conf_range=0.2...8"):
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{bad_cr_dots}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_BAD_OP,
            )
        self.assertFalse(gates.g9_provenance(". m=.42  from=sa\n. x=ok  conf_range=10...42  from=sa\n: r=.42  from=2", "meta")[0])

        # (4) `repair_provenance` preserves `+`/punctuation-separated prose (`approved+42` -> `[1, 2]`)
        #     while pruning pure `serial=SKU42` decoys on causal lines (`[1, 3]`):
        for sep_ch in ("+", "-", "_", "~", "/"):
            plus_doc = f". approval=granted  from=src\n. reading=42  from=src\n: decision=approved{sep_ch}42  from=1"
            rep_pl, notes_pl = gates.repair_provenance(plus_doc)
            self.assertTrue(notes_pl, sep_ch)
            self.assertEqual(gates.parsed_lines(rep_pl)[-1].from_refs, [1, 2], sep_ch)
            self.assertTrue(gates.run_gates(rep_pl, "meta")["all_pass"], rep_pl)

        pure_sku_on_causal = (
            ". shipment=planned  from=src\n"
            ". serial=SKU42  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked  weight=42  from=2,3"
        )
        rep_psc, notes_psc = gates.repair_provenance(pure_sku_on_causal)
        self.assertTrue(notes_psc)
        self.assertEqual(gates.parsed_lines(rep_psc)[-1].from_refs, [1, 3])
        self.assertTrue(gates.run_gates(rep_psc, "meta")["all_pass"], rep_psc)
        for bad_sf_g6 in ("~ schema s  fields=none^C,a", "~ schema s  fields=a,none^\u200bC", "~ schema s  fields=delete_row^\u200bT,a"):
            self.assertFalse(gates.g6_retraction_form(f"{bad_sf_g6}\n. a=1  from=sa", "meta")[0], bad_sf_g6)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{bad_sf_g6}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
        for short_decoy_doc in (
            ". status=planned  from=src\n. s=SKU42  from=src\n. weight=42  from=src\n: status=blocked  weight=42  from=2,3",
            ". a_x=red  from=src\n. a=1420  from=src\n. m=42  from=src\n: a_x=42  from=2,3",
        ):
            rep_sd, notes_sd = gates.repair_provenance(short_decoy_doc)
            self.assertTrue(notes_sd)
            self.assertEqual(gates.parsed_lines(rep_sd)[-1].from_refs, [1, 3], rep_sd)
        self.assertFalse(gates.g9_provenance(". m=10  from=sa\n. x=ok  conf_range=10..2  from=sa\n: r=10  from=2", "meta")[0])

        # Round 49 regressions:
        # (1) Bare unquoted rail with empty body after `Cf` normalization (`"^\u200bF"`, `"^F"`) rejected by G6 / `Session`,
        #     and `Cf`-smuggled rail suffix `"a^\u200bF"` rejected with `E_BAD_OP`:
        for empty_rail_s in ("^\u200bF", "^F", "^\u200bC"):
            self.assert_atomic_rejection(
                K.Session(), {"op": "observe", "tag": "x", "value": empty_rail_s, "source": "lab"}, K.E_NULL_VALUE
            )
            self.assertFalse(gates.g6_retraction_form(f". x={empty_rail_s}  from=lab", "meta")[0], empty_rail_s)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f". x={empty_rail_s}  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
        self.assert_atomic_rejection(
            K.Session(), {"op": "observe", "tag": "x", "value": "a^\u200bF", "source": "lab"}, K.E_BAD_OP
        )

        # (2) Untargeted G4 tail marker carrying void slot (`! unresolved q ?q`) is rejected:
        for bad_tail_void in (
            ": ?q  hint=h\n! unresolved q ?q",
            ": ?q  hint=h\n! unresolved q ?q\u200b",
            ": ?q  hint=h\n! warning q ?other",
            ": ?q  hint=h\n! obstruction q ?other^T  from=1",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_tail_void, "meta")[0], bad_tail_void)

        # (3) Out-of-range `conf=42` and Decimal-inverted `conf_range=9007199254740993..9007199254740992` never ground G9:
        bad_conf42_doc = ". measured=42  from=sa\n. ctrl=ok  conf=42  from=sa\n: result=42  from=2"
        self.assertFalse(gates.g9_provenance(bad_conf42_doc, "meta")[0])
        rep_c42, _ = gates.repair_provenance(bad_conf42_doc)
        self.assertEqual(gates.parsed_lines(rep_c42)[-1].from_refs, [1])
        self.assertFalse(
            gates.g9_provenance(
                ". m=9007199254740993  from=sa\n. c=ok  conf_range=9007199254740993..9007199254740992  from=sa\n: r=9007199254740993  from=2",
                "meta",
            )[0]
        )

        # (4) Unicode / Korean causal prose (`승인_42`) preserves explicit causal citations (`[1, 2]`):
        for ko_causal_doc in (
            ". 승인=허가  from=src\n. 측정=42  from=src\n: 결정=승인_42  from=1",
            ". approval=granted  from=src\n. reading=42  from=src\n: decision=승인_42  from=1",
        ):
            rep_ko, notes_ko = gates.repair_provenance(ko_causal_doc)
            self.assertTrue(notes_ko)
            self.assertEqual(gates.parsed_lines(rep_ko)[-1].from_refs, [1, 2], rep_ko)
            self.assertTrue(gates.run_gates(rep_ko, "meta")["all_pass"], rep_ko)

        # (5) `observe` with `source=` only after `merge` omits numeric `#m1` anchor while `evidence=` grounds `#m1`:
        sm_obs_src = K.Session(kind="b1")
        m_os = sm_obs_src.apply({"op": "merge", "doc_a": ". x=1  from=sa", "doc_b": ". y=2  from=sb"})
        sm_obs_src.apply({"op": "observe", "tag": "x", "value": "1b", "source": "ward"})
        sm_obs_src.apply({"op": "observe", "tag": "y", "value": "2b", "evidence": [m_os]})
        sm_obs_src.close()
        self.assertTrue(doc_passes(sm_obs_src)[0], sm_obs_src.render())

        # Round 50 regressions:
        # (1) `Session.__setstate__` vs `apply()` exact `KernelError` code parity (`act` `verb="delete^T"` -> `E_NULL_VALUE`,
        #     `infer` bad `conf` / `resolve` nullish `why` / `obstruct` nullish `note` take precedence over `E_BAD_ANCHOR`):
        s_act_ss = K.Session()
        s_act_ss.apply({"op": "act", "verb": "run"})
        for bad_act_v in ("delete^T", "delete^\u200bT"):
            self.assert_atomic_rejection(K.Session(), {"op": "act", "verb": bad_act_v}, K.E_NULL_VALUE)
            st_act = s_act_ss.__getstate__()
            st_act["_ops"] = (K._Emitted(kind="act", anchor="#a1", fields={"verb": bad_act_v, "params": {}, "reason": None}),)
            u_act = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_act_ss:
                u_act.__setstate__(st_act)
            self.assertEqual(cm_act_ss.exception.code, K.E_NULL_VALUE, bad_act_v)

        s_prec = K.Session()
        s_prec.apply({"op": "observe", "tag": "x", "value": "v1", "source": "src"})
        s_prec.apply({"op": "observe", "tag": "x", "value": "v1", "rail_hint": "F", "source": "src2"})
        for forged_prec, exp_prec_code in (
            (K._Emitted(kind="infer", anchor="#i1", fields={"tag": "x", "value": "v2", "rail": "T", "evidence": ("lab",), "conf": 2.0, "source": None}), K.E_BAD_OP),
            (K._Emitted(kind="resolve", anchor="#r1", fields={"tag": "x", "was": "C", "now": "T", "evidence": ("lab",), "why": "none"}), K.E_NULL_VALUE),
            (K._Emitted(kind="obstruct", anchor="#b1", fields={"tag": "x", "evidence": ("lab",), "note": "none"}), K.E_NULL_VALUE),
        ):
            st_p = s_prec.__getstate__()
            st_p["_ops"] = list(st_p["_ops"]) + [forged_prec]
            u_p = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_prec:
                u_p.__setstate__(st_p)
            self.assertEqual(cm_prec.exception.code, exp_prec_code, forged_prec)

        # (2) Linear O(|s|) `_strip_unquoted_rail_tail` and `_drop_empty_from_span` on 5,000-unit adversarial strings:
        t_lin50 = time.perf_counter()
        adv_rails = ("^T" * 5000) + "x"
        self.assertEqual(K._strip_unquoted_rail_tail(adv_rails), adv_rails)
        self.assertTrue(gates.g6_retraction_form(f". x={adv_rails}  from=lab", "meta")[0])
        s_lin = K.Session()
        s_lin.apply({"op": "observe", "tag": "x", "value": adv_rails, "source": "lab"})
        rep_sp, _ = gates.repair_provenance(". x=ok  from=lab  " + (" " * 5000) + "from=99")
        self.assertIn("from=lab", rep_sp)
        self.assertNotIn("from=99", rep_sp)
        self.assertLess(time.perf_counter() - t_lin50, 1.0)

        # (3) `Cf`-split surface directive keywords (`~ sch\u200bema`, `! sch\u200bema_change_refused`, `: res\u200bolve`, `! unres\u200bolved`):
        for cf_sch_bad in ("~ sch\u200bema s  fields=a,none\n. a=1  from=sa", "! sch\u200bema_change_refused  field=delete\n. a=1  from=sa"):
            self.assertFalse(gates.g6_retraction_form(cf_sch_bad, "meta")[0], cf_sch_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": cf_sch_bad, "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
        self.assertFalse(gates.g5_resolve_integrity(": ?q  hint=h\n: res\u200bolve q  was=U  now=U  from=1  why=bad", "meta")[0])
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": ": ?q  hint=h\n: res\u200bolve q  was=U  now=U  from=1  why=bad\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
            K.E_BAD_OP,
        )
        self.assertFalse(gates.g4_void_cycle(": ?schema_change_refused  hint=h\n! sch\u200bema_change_refused schema_change_refused", "meta")[0])
        self.assertTrue(gates.g4_void_cycle(": ?q  hint=h\n! unres\u200bolved q", "meta")[0])
        self.assertTrue(gates.g4_void_cycle(": ?resolve  hint=h\n: resolve res\u200bolve  was=U  now=T  from=1  why=ok", "meta")[0])
        self.assertEqual(gates.parsed_lines(": target_tag res\u200bolve")[0].kind, "normal")
        self.assertIsNone(gates.parsed_lines(": target_tag res\u200bolve")[0].record)
        for bad_cf_tail in (": ?q  hint=h\n! unres\u200bolved^\u200bU q", ": ?q  hint=h\n! war\u200bning^\u200bF  target=q"):
            self.assertFalse(gates.g4_void_cycle(bad_cf_tail, "meta")[0], bad_cf_tail)
        for bad_cf_res in (
            ": ?q  hint=h\n: resolve q^\u200bF  was=U  now=T  from=1  why=ok",
            ": ?q  hint=h\n: res\u200bolve^\u200bU q  was=U  now=T  from=1  why=ok",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_cf_res, "meta")[0], bad_cf_res)
            self.assertFalse(gates.g5_resolve_integrity(bad_cf_res, "meta")[0], bad_cf_res)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{bad_cf_res}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_BAD_OP,
            )
        # Multi-suffix Cf canonicalization matches single-suffix parser behavior on directive keywords too (B11 parity):
        cf_stacked_res = ": ?q  hint=h\n: res\u200bolve^T^U q  was=U  now=T  from=1  why=ok"
        plain_stacked_res = ": ?q  hint=h\n: resolve^T^U q  was=U  now=T  from=1  why=ok"
        self.assertEqual(gates.run_gates(cf_stacked_res, "meta")["failed"], gates.run_gates(plain_stacked_res, "meta")["failed"])
        self.assertIn("G4", gates.run_gates(cf_stacked_res, "meta")["failed"])

        # (4) Invalid/dangling numeric `from=` ref (`from=3,99`) pruned even when ambiguous tag definitions remain:
        ambig_dangling = ". x=red  from=sa\n. x=blue  from=sb\n. y=ok  from=sc\n: x=green  from=3,99"
        rep_ad, notes_ad = gates.repair_provenance(ambig_dangling)
        self.assertTrue(notes_ad)
        self.assertEqual(gates.parsed_lines(rep_ad)[-1].from_refs, [3])

        # Round 51 regressions:
        # (1) `Cf` inside `fields=` / slot keys (`~ schema s fi\u200belds=x,none`, `fr\u200bom=none`, `co\u200bnf=none`):
        for cf_key_g6 in (
            "~ schema s  fi\u200belds=x,none\n. x=1  from=sa",
            "~ schema na\u200bme=none  fields=x\n. x=1  from=sa",
            "! schema_change_refused  fi\u200beld=delete\n. x=1  from=sa",
            ". x=1  fr\u200bom=none",
            ". x=1  fr\u200bom=a,none",
            ". x=1  fr\u200bom=delete",
            ". x=1  fr\u200bom=a,delete_row",
            ". x=1  fr\u200bom=\u200b",
            ". x=1  from!=a,none",
            ". x=1  from!=a,delete_row",
            ". x=1  co\u200bnf=none",
            ". x=1  co\u200bnf=\u200b",
            "~ schema co\u200bnf=0.5 none  fields=x\n. x=1  from=sa",
            ". x\u200b=\u200b  from=sa",
            ". x!\u200b=none  from=sa",
        ):
            self.assertFalse(gates.g6_retraction_form(cf_key_g6, "meta")[0], cf_key_g6)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": cf_key_g6, "doc_b": ". y=2  from=sb"},
                K.E_NULL_VALUE,
            )
        self.assertFalse(gates.g7_rail_sanity(". x=ok  from=lab\n. x!=bad  fr\u200bom=99", "meta")[0])
        doc_cf_conf = K.document_from_lines(gates.parsed_lines(". x=1  co\u200bnf=0.42  from=lab"), label="A")
        self.assertEqual(doc_cf_conf.tags(), ["x"])

        # (2) `Cf`-exposed rail on unquoted positional atoms (`. x^\u200bF` G7 prior mention & `. flag^\u200bF` G3 conflict):
        self.assertTrue(gates.g7_rail_sanity(". x=ok  from=lab\n. x^\u200bF", "meta")[0])
        self.assertFalse(gates.g3_con_discipline(". x=ok  from=lab\n. x^\u200bF", "meta")[0])
        self.assertFalse(gates.g3_con_discipline(". flag  from=lab\n. flag^\u200bF  from=lab", "meta")[0])
        self.assertFalse(gates.g3_con_discipline(". flag  from=lab\n. fl\u200bag^F  from=lab", "meta")[0])

        # (3) `Session` rejects non-G6 `Cf` format chars with `E_BAD_OP` across direct ops, `merge`, and `__setstate__`,
        #     preserving 100% `wcy_parser.parse_wcy` vs `gates.parsed_lines` agreement on all accepted sessions:
        self.assert_atomic_rejection(
            K.Session(), {"op": "observe", "tag": "x", "value": "ok\u200bval", "source": "lab"}, K.E_BAD_OP
        )
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": ". flag^\u200bF  from=sa", "doc_b": ". b=2  from=sb"},
            K.E_BAD_OP,
        )

        # (4) `gates._line_has_measurement_token` skips malformed `conf!=42` / `conf_range!=...` bookkeeping slots:
        bad_conf_ref_g9 = ". measured=42  from=lab\n. ctrl=ok  conf!=42  from=lab\n: result=42  from=2"
        self.assertFalse(gates.g9_provenance(bad_conf_ref_g9, "meta")[0])
        rep_crf, notes_crf = gates.repair_provenance(bad_conf_ref_g9)
        self.assertTrue(notes_crf)
        self.assertEqual(gates.parsed_lines(rep_crf)[-1].from_refs, [1])
        self.assertTrue(gates.run_gates(rep_crf, "meta")["all_pass"], rep_crf)

        # (5) `citing_vals_low` in `repair_provenance` skips trailing dual-annotation slots (`note=ignore_serial`):
        sku_trail_note = (
            ". shipment=planned  from=src\n"
            ". serial=SKU42  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked  weight=42  note=ignore_serial  from=2,3"
        )
        rep_stn, notes_stn = gates.repair_provenance(sku_trail_note)
        self.assertTrue(notes_stn)
        self.assertEqual(gates.parsed_lines(rep_stn)[-1].from_refs, [1, 3])
        self.assertTrue(gates.run_gates(rep_stn, "meta")["all_pass"], rep_stn)

        # (6) `Session.__setstate__` vs `apply()` exact `KernelError` code parity on multi-fault ops (`conf=2` vs `source="none"`):
        s_mf = K.Session()
        s_mf.apply({"op": "observe", "tag": "x", "value": "v1", "source": "src"})
        for op_dict_mf, forged_mf in (
            (
                {"op": "infer", "tag": "x", "value": "v2", "evidence": ["lab"], "conf": 2, "source": "none"},
                K._Emitted(kind="infer", anchor="#i1", fields={"tag": "x", "value": "v2", "rail": "T", "evidence": ("lab",), "conf": 2, "source": "none"}),
            ),
            (
                {"op": "infer", "tag": "x", "value": "v2", "evidence": ["#o99"], "rail_hint": "Z"},
                K._Emitted(kind="infer", anchor="#i1", fields={"tag": "x", "value": "v2", "rail": "Z", "evidence": ("#o99",), "conf": None, "source": None}),
            ),
            (
                {"op": "observe", "tag": "x", "value": "v2", "source": "none", "evidence": ["#o99"]},
                K._Emitted(kind="observe", anchor="#o2", fields={"tag": "x", "value": "v2", "rail": "T", "source": "none", "evidence": ("#o99",)}),
            ),
            (
                {"op": "observe", "tag": "delete", "value": None, "source": "lab"},
                K._Emitted(kind="observe", anchor="#o2", fields={"tag": "delete", "value": None, "rail": "T", "source": "lab", "evidence": ()}),
            ),
            (
                {"op": "resolve", "tag": "delete", "to": "T", "evidence": ["#o1"], "why": None},
                K._Emitted(kind="resolve", anchor="#r1", fields={"tag": "delete", "was": "C", "now": "T", "evidence": ("#o1",), "why": None}),
            ),
            (
                {"op": "infer", "tag": "x", "value": "v2", "evidence": ["#o99", None]},
                K._Emitted(kind="infer", anchor="#i1", fields={"tag": "x", "value": "v2", "rail": "T", "evidence": ("#o99", None), "conf": None, "source": None}),
            ),
        ):
            with self.assertRaises(K.KernelError) as cm_ap_mf:
                K.Session().apply(op_dict_mf)
            st_mf = s_mf.__getstate__()
            st_mf["_ops"] = list(st_mf["_ops"]) + [forged_mf]
            u_mf = K.Session.__new__(K.Session)
            with self.assertRaises(K.KernelError) as cm_ss_mf:
                u_mf.__setstate__(st_mf)
            self.assertEqual(cm_ss_mf.exception.code, cm_ap_mf.exception.code, (op_dict_mf, forged_mf))

        # Round 52 regressions:
        # (1) Positional-ordinal G6 check on `~ schema lvl=1 none` & `! schema_change_refused lvl=1 none`
        #     and `Cf`-carrying empty assignment `. x\u200b=` -> `E_NULL_VALUE` (while non-`Cf` bare `reason=` preserves the 13 `v1` IDs):
        for r52_g6_bad in (
            "! schema_change_refused  lvl=1  none\n. x=1  from=sa",
            "! lvl=1  schema_change_refused  none\n. x=1  from=sa",
            "~ schema  lvl=1  none  fields=x\n. x=1  from=sa",
            "~ lvl=1  schema  none  fields=x\n. x=1  from=sa",
            ". x\u200b=  from=lab",
            ". x\u200b=  y=ok  from=lab",
            ". x\u200b!=  from=lab",
        ):
            self.assertFalse(gates.g6_retraction_form(r52_g6_bad, "meta")[0], r52_g6_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": r52_g6_bad, "doc_b": ". z=2  from=sb"},
                K.E_NULL_VALUE,
            )

        # (2) Direct scalar `_v()` surface G6 precedence (`"_ del\u200beted _"` -> `__deleted__` -> `E_NULL_VALUE`):
        for bad_surf_g6 in ("_ del\u200beted _", "_ \u200bdeleted\u200b _", '"\t del\u200beted \t"'):
            self.assert_atomic_rejection(
                K.Session(), {"op": "observe", "tag": "x", "value": bad_surf_g6, "source": "lab"}, K.E_NULL_VALUE
            )
        self.assert_atomic_rejection(
            K.Session(), {"op": "act", "verb": "del\u200bete\trow"}, K.E_NULL_VALUE
        )

        # (3) `gates.g4_void_cycle` quoted warning with leading `Cf` (`! warning \u200b"x"`) never closes `?x`:
        for bad_g4_cf_q in (
            ': ?x  hint=h\n! warning \u200b"x"',
            ': ?x  hint=h\n! \u200b"x"',
            ': ?x  hint=h\n! warning target=\u200b"x"',
        ):
            self.assertFalse(gates.g4_void_cycle(bad_g4_cf_q, "meta")[0], bad_g4_cf_q)

        # (4) `repair_provenance` locates and rewrites `Cf`-split `fr\u200bom=` spans:
        cf_from_lex = ". x=red  from=sa\n. y=ok  from=sb\n: x=blue  fr\u200bom=2"
        rep_cfl, notes_cfl = gates.repair_provenance(cf_from_lex)
        self.assertTrue(notes_cfl)
        self.assertIn(": x=blue  from=1", rep_cfl)
        self.assertTrue(gates.run_gates(rep_cfl, "meta")["all_pass"], rep_cfl)

        cf_from_mix = ". x=ok  fr\u200bom=99,lab"
        rep_cfm, notes_cfm = gates.repair_provenance(cf_from_mix)
        self.assertTrue(notes_cfm)
        self.assertEqual(rep_cfm, ". x=ok  from=lab")
        self.assertTrue(gates.run_gates(rep_cfm, "meta")["all_pass"], rep_cfm)

        # Round 53 regressions:
        # (1) Whitespace-only RHS (`> inspect reason=\t from=lab`) and `Cf`-split `co\u200bnf=` -> `E_NULL_VALUE`:
        for r53_g6_bad in (
            "> inspect  reason=\t  from=lab\n. x=1  from=sa",
            "> inspect  reason=\t\n. x=1  from=sa",
            ". x=ok  co\u200bnf=",
            ". x=ok  co\u200bnf_range=",
            ". x=ok  fr\u200bom=",
            ". x=ok  from=\t",
        ):
            self.assertFalse(gates.g6_retraction_form(r53_g6_bad, "meta")[0], r53_g6_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": r53_g6_bad, "doc_b": ". z=2  from=sb"},
                K.E_NULL_VALUE,
            )

        # (2) Per-token `Cf` isolation (`> inspect reason= memo=a\u200bb` keeps `G6 == True`, raises `E_BAD_OP` in `merge`):
        cf_iso_doc = "> inspect  reason=  memo=a\u200bb\n. x=1  from=sa"
        self.assertTrue(gates.g6_retraction_form(cf_iso_doc, "meta")[0])
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": cf_iso_doc, "doc_b": ". z=2  from=sb"},
            K.E_BAD_OP,
        )

        # (3) Source-order preservation across `fr\u200bom=` and `from=` (`["A", "B"]`, duplicate preservation, and `conf=`):
        ln_ord = gates.parsed_lines(". x=ok  fr\u200bom=A  from=B  fr\u200bom=A")[0]
        self.assertEqual(ln_ord.from_labels, ["A", "B", "A"])
        self.assertEqual(gates.parsed_lines(". x=ok  conf=0.2  co\u200bnf=0.8")[0].conf, 0.8)
        self.assertEqual(gates.parsed_lines(". x=ok  co\u200bnf=0.8  conf=0.2")[0].conf, 0.2)

        # (4) `gates.g4_void_cycle` identifies `! field=legacy schema_change_refused` by first positional slot:
        for bad_g4_scr in (
            ": ?field  hint=h\n! field=legacy  schema_change_refused",
            ": ?x  hint=h\n! field=x  schema_change_refused",
            ": ?tag  hint=h\n! tag=legacy  schema_change_refused",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_g4_scr, "meta")[0], bad_g4_scr)

        # (5) `repair_provenance` preserves cited lexical source on 1-word positional `: revoked_42 from=1` -> `from=1,2`:
        rev42_doc = ". permit=revoked  from=src\n. reading=42  from=src\n: revoked_42  from=1"
        rep_r42, notes_r42 = gates.repair_provenance(rev42_doc)
        self.assertTrue(notes_r42)
        self.assertIn(": revoked_42  from=1,2", rep_r42)
        self.assertTrue(gates.run_gates(rep_r42, "meta")["all_pass"], rep_r42)

        # (6) `Cf` on `#`-prefixed `evidence` anchor (`#o1\u200b`) raises `E_BAD_OP` across `apply()` and `__setstate__()`:
        s_anc_cf = K.Session()
        a1_cf = s_anc_cf.apply({"op": "observe", "tag": "x", "value": "v1", "source": "lab"})
        self.assert_atomic_rejection(
            s_anc_cf,
            {"op": "infer", "tag": "x", "value": "v2", "evidence": [f"{a1_cf}\u200b"]},
            K.E_BAD_OP,
        )
        st_anc_cf = s_anc_cf.__getstate__()
        st_anc_cf["_ops"] = list(st_anc_cf["_ops"]) + [
            K._Emitted(kind="infer", anchor="#i1", fields={"tag": "x", "value": "v2", "rail": "T", "evidence": (f"{a1_cf}\u200b",), "conf": None, "source": None})
        ]
        u_anc_cf = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_anc_cf:
            u_anc_cf.__setstate__(st_anc_cf)
        self.assertEqual(cm_anc_cf.exception.code, K.E_BAD_OP)

        # (5) 1-char causal key `cause=x` on `. x=SKU42` preserved (`[1, 2, 3]`):
        one_char_cause = ". x=SKU42  from=src\n. status=planned  from=src\n. weight=42  from=src\n: status=blocked  cause=x  weight=42  from=1,3"
        rep_1c, notes_1c = gates.repair_provenance(one_char_cause)
        self.assertTrue(notes_1c)
        self.assertEqual(gates.parsed_lines(rep_1c)[-1].from_refs, [1, 2, 3])
        self.assertTrue(gates.run_gates(rep_1c, "meta")["all_pass"], rep_1c)

        # (6) Positional multi-word causal prose (`: approval_granted_at_42 from=1`) preserves `[1, 2]` while `: reading_42 from=2` stays `[1]`:
        pos_multi_causal = ". approval=granted  from=src\n. reading=42  from=src\n: approval_granted_at_42  from=1"
        rep_pmc, notes_pmc = gates.repair_provenance(pos_multi_causal)
        self.assertTrue(notes_pmc)
        self.assertEqual(gates.parsed_lines(rep_pmc)[-1].from_refs, [1, 2])
        self.assertTrue(gates.run_gates(rep_pmc, "meta")["all_pass"], rep_pmc)

        # Round 54 regressions:
        # (1) Left-to-right `tags` / `lvl` / `WCYRecord` canonicalization under `Cf`:
        ln_lv_1 = gates.parsed_lines(". x=ok  l\u200bvl=2  lvl=1")[0]
        self.assertEqual(ln_lv_1.tags, {"x": "ok", "lvl": "1"})
        self.assertEqual(ln_lv_1.lvl, 1)
        ln_lv_2 = gates.parsed_lines(". x=ok  lvl=1  l\u200bvl=2")[0]
        self.assertEqual(ln_lv_2.tags, {"x": "ok", "lvl": "2"})
        self.assertEqual(ln_lv_2.lvl, 2)
        ln_lv_bad = gates.parsed_lines(". x=ok  lvl=2  l\u200bvl=bad")[0]
        self.assertEqual(ln_lv_bad.tags, {"x": "ok", "lvl": "bad"})
        self.assertEqual(ln_lv_bad.lvl, 1)
        ln_rec_lr = gates.parsed_lines(": resolve  t\u200bag=x  tag=y  w\u200bas=C  was=U  now=T  from=1")[0]
        self.assertIsNotNone(ln_rec_lr.record)
        self.assertEqual((ln_rec_lr.record.target, ln_rec_lr.record.was), ("y", "U"))
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": ". x=ok  l\u200bvl=2  lvl=1  from=sa", "doc_b": ". y=1  from=sb"},
            K.E_BAD_OP,
        )

        # (2) Strip outer unquoted `^[TFUC]` rail suffix BEFORE testing quote boundaries:
        for cf_quoted_rail_doc in (
            '. x="none^T"^\u200bF  from=lab',
            '. x="^F"^\u200bT  from=lab',
            '. "none^T"^\u200bF  from=lab',
            '. "^F"^\u200bT  from=lab',
            '~ schema s  fields=a,"none^T"^\u200bF\n. a=1  from=lab',
            '. x=1  from="lab^T"^\u200bF',
        ):
            self.assertEqual(K.g6_problems(K._parse_flat_wcy(cf_quoted_rail_doc)), [], cf_quoted_rail_doc)
            self.assertTrue(gates.g6_retraction_form(cf_quoted_rail_doc, "meta")[0], cf_quoted_rail_doc)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": cf_quoted_rail_doc, "doc_b": ". z=2  from=sb"},
                K.E_BAD_OP,
            )
        sm_qr_ok = K.Session(kind="b1")
        self.assertEqual(
            sm_qr_ok.apply({
                "op": "merge",
                "doc_a": '. x="none^T"^F  from=lab\n. w="^F"^T  from=lab',
                "doc_b": ". y=1  from=ward",
            }),
            "#m1",
        )
        sm_qr_ok.close()
        for still_g6_bad in (
            ". x=none^\u200bF  from=lab",
            ". x=^\u200bF  from=lab",
            '. x="none"  from=lab',
            '. x="none"^\u200bF  from=lab',
            '. x="\u200b"  from=lab',
            '. x="\u200b"^\u200bF  from=lab',
        ):
            self.assertFalse(gates.g6_retraction_form(still_g6_bad, "meta")[0], still_g6_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": still_g6_bad, "doc_b": ". z=2  from=sb"},
                K.E_NULL_VALUE,
            )

        # (3) Raw comma-separated item G6 check on `from=` / `fr\u200bom=` and `fields=` / `fi\u200belds=`:
        for raw_comma_g6_bad in (
            ". x=1  from=,lab",
            ". x=1  from=lab,,ward",
            ". x=1  from=lab,\t,ward",
            ". x=1  from=lab,\u00a0,peer",
            ". x=1  from=lab,\t",
            ". x=1  fr\u200bom=lab,\u00a0,peer",
            ". x=1  fr\u200bom=lab,\t,ward",
            ". x=1  fr\u200bom=lab,,ward",
            ". x=1  fr\u200bom=lab,",
            ". x=1  from=1,,2",
            "~ schema s  fields=a,,b\n. a=1  from=lab",
            "~ schema s  fi\u200belds=a,\t,b\n. a=1  from=lab",
            "~ schema s  fi\u200belds=a,\u00a0,b\n. a=1  from=lab",
        ):
            self.assertFalse(gates.g6_retraction_form(raw_comma_g6_bad, "meta")[0], raw_comma_g6_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": raw_comma_g6_bad, "doc_b": ". z=2  from=sb"},
                K.E_NULL_VALUE,
            )
        for bare_trunc_from in (". x=1  from=", ". x=1  from=lab,"):
            self.assertTrue(gates.g6_retraction_form(bare_trunc_from, "meta")[0], bare_trunc_from)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bare_trunc_from, "doc_b": ". z=2  from=sb"},
                K.E_BAD_OP,
            )

        # (4) `_drop_empty_from_span` & `_rewrite_from_clause` preserve adjacent slot `\t` and G6 failures:
        for raw_rp_g6, exp_tail in (
            (". a=1\n> inspect  reason=\t  from=99  from=lab", "> inspect  reason=\t  from=lab"),
            (". a=1\n> inspect  reason=\t | from=99  from=lab", "> inspect  reason=\t  from=lab"),
            (". a=1\n> inspect  reason=\t|from=99  from=lab", "> inspect  reason=\t  from=lab"),
            (". a=1\n> inspect  from=99,\t,lab", "> inspect  from=\t,lab"),
            (". a=1\n> inspect  from=99,,lab", "> inspect  from=,lab"),
        ):
            self.assertFalse(gates.g6_retraction_form(raw_rp_g6, "meta")[0], raw_rp_g6)
            rep_rp_g6, notes_rp_g6 = gates.repair_provenance(raw_rp_g6)
            self.assertTrue(notes_rp_g6, raw_rp_g6)
            self.assertEqual(rep_rp_g6.splitlines()[-1], exp_tail)
            self.assertFalse(gates.g6_retraction_form(rep_rp_g6, "meta")[0], rep_rp_g6)
        rep_notab_graft, notes_ng = gates.repair_provenance(". a=1\n> inspect  reason=  from=99\t  from=lab")
        self.assertTrue(notes_ng)
        self.assertEqual(rep_notab_graft.splitlines()[-1], "> inspect  reason=  from=lab")
        self.assertTrue(gates.g6_retraction_form(rep_notab_graft, "meta")[0])

        # Round 55 regressions:
        # (1) Whole-list & mixed-quote comma items on `fields=` and `from=`:
        for r55_qlist_bad in (
            '~ schema s  fields="a,none"\n. a=1  from=lab',
            '~ schema s  fi\u200belds="a,none"\n. a=1  from=lab',
            '~ schema s  fields="a,none"^\u200bF\n. a=1  from=lab',
            '~ schema s  fields="a,none",b\n. a=1  from=lab',
            '~ schema s  fields="a","none"\n. a=1  from=lab',
            '. x=1  from="lab,none"',
            '. x=1  fr\u200bom="lab,none"',
            '. x=1  from="16,"',
        ):
            self.assertFalse(gates.g6_retraction_form(r55_qlist_bad, "meta")[0], r55_qlist_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": r55_qlist_bad, "doc_b": ". z=2  from=sb"},
                K.E_NULL_VALUE,
            )
        r55_qlist_rail_lit = '~ schema s  fields="a,^F"^\u200bT\n. a=1  from=lab'
        self.assertTrue(gates.g6_retraction_form(r55_qlist_rail_lit, "meta")[0])
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": r55_qlist_rail_lit, "doc_b": ". z=2  from=sb"},
            K.E_BAD_OP,
        )

        # (2) `repair_provenance` holds lines where dropping numeric refs would erase a G6 failure:
        for r55_rp_hold in (
            ". a=1\n> inspect  from=,99  from=lab",
            ". a=1\n> inspect  from=lab,,99",
        ):
            self.assertFalse(gates.g6_retraction_form(r55_rp_hold, "meta")[0], r55_rp_hold)
            rep_hold, notes_hold = gates.repair_provenance(r55_rp_hold)
            self.assertEqual(notes_hold, [], r55_rp_hold)
            self.assertEqual(rep_hold, r55_rp_hold)
            self.assertFalse(gates.g6_retraction_form(rep_hold, "meta")[0], rep_hold)

        # (3) Linear O(n) pipe/span stripping in `_rewrite_from_clause`:
        t0_lin = time.perf_counter()
        rep_pipes, notes_pipes = gates.repair_provenance(
            ". a=1\n> inspect " + ("|" * 20000) + " from=99  from=lab"
        )
        rep_many, notes_many = gates.repair_provenance(
            ". a=1\n> inspect" + ("  from=99" * 2000) + "  from=lab"
        )
        dt_lin = time.perf_counter() - t0_lin
        self.assertTrue(notes_pipes and notes_many)
        self.assertEqual(rep_pipes.splitlines()[-1], "> inspect  from=lab")
        self.assertEqual(rep_many.splitlines()[-1], "> inspect  from=lab")
        self.assertLess(dt_lin, 1.0)

        # Round 56 regressions:
        # (1) `fr\u200bom="lab,^F,peer"` / `from="lab,^F,peer"` keep inner `^F` opaque (`G6 == True`, `merge` `E_BAD_OP`):
        for r56_qfrom_rail in (
            '. x=ok  fr\u200bom="lab,^F,peer"',
            '. x=ok  from="lab,^F,peer"',
            '. x=ok  fr\u200bom="lab,none^T,peer"',
        ):
            self.assertEqual(K.g6_problems(K._parse_flat_wcy(r56_qfrom_rail)), [], r56_qfrom_rail)
            self.assertTrue(gates.g6_retraction_form(r56_qfrom_rail, "meta")[0], r56_qfrom_rail)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": r56_qfrom_rail, "doc_b": ". z=2  from=sb"},
                K.E_BAD_OP,
            )

        # (2) Every `lvl=`, `conf=`, `conf_range=`, `was=`, `now=`, `fields=`, `name=` slot validated in `merge`:
        for r56_dup_bad in (
            ". x=ok  lvl=0  lvl=1  from=lab",
            ". x=ok  lvl=bad  lvl=1  from=lab",
            ". x=ok  lvl=2  lvl=1  from=lab",
            ". x=ok  lvl=  from=lab",
            ". x=ok  conf=0.42  conf=0.8  from=lab",
            ": ?x  hint=h\n: resolve x  was=BAD  was=U  now=T  from=1  why=ok",
            "~ schema s  fields=bad!id  fields=a,b\n. a=1  from=lab",
        ):
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": r56_dup_bad, "doc_b": ". z=2  from=sb"},
                K.E_BAD_OP,
            )

        # (3) `gates._line_has_measurement_token` uses only effective (non-overwritten) `conf=` / `conf_range=`:
        overwritten_conf_doc = ". measured=0.42  from=src\n. ctrl=ok  conf=0.42  conf=0.8  from=src\n: result=0.42  from=2"
        vf_oc = gates.value_findings(gates.parsed_lines(overwritten_conf_doc))
        self.assertEqual(len(vf_oc), 1)
        self.assertFalse(vf_oc[0]["ok"])
        self.assertFalse(gates.g9_provenance(overwritten_conf_doc, "meta")[0])
        rep_oc, notes_oc = gates.repair_provenance(overwritten_conf_doc)
        self.assertTrue(notes_oc)
        self.assertEqual(rep_oc.splitlines()[-1], ": result=0.42  from=1")

        # (4) `_line_has_decoy_substr` splits punctuation/parentheses so `revoked(SKU42)` preserves `from=1`:
        paren_causal_doc = (
            ". permit=revoked(SKU42)  from=src\n"
            ". shipment=planned  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked  weight=42  from=1,3"
        )
        rep_pc, notes_pc = gates.repair_provenance(paren_causal_doc)
        self.assertTrue(notes_pc)
        self.assertEqual(gates.parsed_lines(rep_pc)[-1].from_refs, [1, 2, 3])
        self.assertTrue(gates.run_gates(rep_pc, "meta")["all_pass"], rep_pc)

        # Round 57 regressions:
        # (1) `repair_provenance` holds last invalid numeric ref when dropping it would erase an unresolved G9 finding:
        for r57_amb_hold in (
            ". x=red  from=sa\n. x=blue  from=sb\n: x=green  from=99,lab",
            ". m=42  from=sa\n. n=42  from=sb\n: r=42  from=99,lab",
        ):
            self.assertFalse(gates.g9_provenance(r57_amb_hold, "meta")[0], r57_amb_hold)
            rep_ah, notes_ah = gates.repair_provenance(r57_amb_hold)
            self.assertEqual(notes_ah, [], r57_amb_hold)
            self.assertEqual(rep_ah, r57_amb_hold)
            self.assertFalse(gates.g9_provenance(rep_ah, "meta")[0], rep_ah)

        # (2) Raw `G5`, `G7`, and `G9` reject explicit bare `from=` / trailing-comma `from=1,`:
        self.assertFalse(gates.g7_rail_sanity(". x!=a  from=lab\n. x!=b  from=", "meta")[0])
        self.assertFalse(gates.g7_rail_sanity(". x!=a  from=lab\n. x!=b  from=1,", "meta")[0])
        self.assertTrue(gates.g7_rail_sanity(". x!=a  from=lab\n. x!=b", "meta")[0])
        self.assertFalse(gates.g9_provenance(". x=1  from=", "meta")[0])
        self.assertFalse(gates.g5_resolve_integrity(": ?x  hint=h\n: resolve x  was=U  now=T  from=1,  why=ok", "meta")[0])

        # (3) Single-slot G6 empty-value diagnostic counted once (`. x=""` -> len == 1):
        self.assertEqual(len(K.g6_problems(K._parse_flat_wcy('. x=""'))), 1)
        self.assertEqual(len(K.g6_problems(K._parse_flat_wcy(". x=^\u200bF"))), 1)
        self.assertEqual(len(K.g6_problems(K._parse_flat_wcy("> inspect  reason=\t"))), 1)
        self.assertIn("1 deletion expression(s)", gates.g6_retraction_form('. x=""', "meta")[1])

        # (4) `_verify_rendered_text` rejects smuggled extra slots, `from=`, numeric citation swaps, and altered slot values across all op kinds:
        s_vr = K.Session()
        a_vr_1 = s_vr.apply({"op": "observe", "tag": "x", "value": "ok", "source": "lab"})
        em_obs_ref = K._Emitted(kind="observe", anchor="#o2", fields={"tag": "y", "value": "v2", "rail": "T", "evidence": (a_vr_1,), "source": None}, lvl=1)
        em_act_vr = K._Emitted(kind="act", anchor="#a1", fields={"verb": "inspect", "params": None, "reason": None}, lvl=1)
        em_res = K._Emitted(kind="resolve", anchor="#r1", fields={"tag": "q", "was": "U", "now": "T", "evidence": ("lab",), "why": "ok"}, lvl=1)
        em_obs = K._Emitted(kind="obstruct", anchor="#x1", fields={"tag": "q", "evidence": ("lab",), "note": None}, lvl=1)
        em_qry = K._Emitted(kind="query", anchor="#q1", fields={"tag": "q", "hint": None, "conf_range": None}, lvl=1)
        em_sch = K._Emitted(kind="schema_extend", anchor="#s1", fields={"name": "s", "fields": ("x",), "refused": "r"}, lvl=1)
        for bad_rt, exp_em in (
            (": resolve q  was=U  now=T  from=lab  why=ok  extra=ok", em_res),
            (": resolve q  was=U  now=T  from=lab  why=wrong", em_res),
            ("! obstruction q  from=lab  extra=ok", em_obs),
            ("! obstruction q  from=other", em_obs),
            (": ?q  extra=ok", em_qry),
            (": ?q  from=lab", em_qry),
            (": ?q  from=1", em_qry),
            ("> inspect  from=lab", em_act_vr),
            ("> inspect  from=1", em_act_vr),
            ("> wrong_verb", em_act_vr),
            (". y=v2  from=99", em_obs_ref),
            (". y=v2", em_obs_ref),
            (". y=wrong  from=1", em_obs_ref),
            ("~ schema s  fields=x  lvl=1  from=lab\n! schema_change_refused  field=r", em_sch),
            ("~ schema s  fields=x  lvl=1\n! schema_change_refused  field=r  from=lab", em_sch),
        ):
            with self.assertRaises(K.KernelError) as cm_vr:
                s_vr._verify_rendered_text(bad_rt, expected_op=exp_em)
            self.assertEqual(cm_vr.exception.code, K.E_BAD_OP, bad_rt)
        s_vr._verify_rendered_text(". y=v2  from=1", expected_op=em_obs_ref)

        # Round 58 regressions:
        # (a) `>` act verb parity when 1st positional starts with `?` (`> ?lookup-name undefined` passes; deletion/nullish `?` verbs fail once):
        for act_q_ok in ("> ?lookup-name undefined", '> "?lookup" undefined'):
            self.assertEqual(K.g6_problems(K._parse_flat_wcy(act_q_ok)), [], act_q_ok)
            self.assertTrue(gates.g6_retraction_form(act_q_ok, "meta")[0], act_q_ok)
            s_aq = K.Session(kind="b1")
            s_aq.apply({"op": "merge", "doc_a": f"{act_q_ok}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"})
            s_aq.close()
        for act_q_bad in ('> "?none" undefined', "> ?none inspect", "> ?q none", "> ? undefined", "> ?delete-row undefined", '> "?delete row" undefined'):
            self.assertEqual(len(K.g6_problems(K._parse_flat_wcy(act_q_bad))), 1, act_q_bad)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": f"{act_q_bad}\n. a=1  from=sa", "doc_b": ". b=2  from=sb"},
                K.E_NULL_VALUE,
            )
        self.assertEqual(len(K.g6_problems(K._parse_flat_wcy("> ?none undefined"))), 2)

        # (b) Strict at-most-1 G6 diagnostic per raw slot / comma item:
        for one_diag_wcy in (
            "~ schema name=none fields=x",
            "~ schema delete_row fields=x",
            '~ schema name="" fields=x',
            "~ schema s fields=none",
            '~ schema s fields=""',
            "! obstruction tag=delete_row  from=lab",
            ": resolve tag=delete_row  was=U  now=T  from=1  why=ok",
            ": resolve delete_row  was=U  now=T  from=1  why=ok",
            ". delete_row=none",
            ". x=1  co\u200bnf=\t",
            ". x=1  from!=none",
        ):
            self.assertEqual(len(K.g6_problems(K._parse_flat_wcy(one_diag_wcy))), 1, one_diag_wcy)
            self.assertIn("1 deletion expression(s)", gates.g6_retraction_form(one_diag_wcy, "meta")[1], one_diag_wcy)
        self.assertEqual(len(K.g6_problems(K._parse_flat_wcy("~ schema s fields=none,delete_row"))), 2)
        self.assertEqual(len(K.g6_problems(K._parse_flat_wcy(". x=1  from=none,delete_row"))), 2)

        # (c) `is_valid_closure_record`, `G3`, `G4`, `G5`, `state_before`, and `replay_states` reject missing-`from=` and contradictory closure records:
        ungrounded_res_seq = ": ?q  hint=h\n: resolve q  was=U  now=T  why=ok\n: resolve q  was=U  now=T  from=1  why=ok"
        pl_urs = gates.parsed_lines(ungrounded_res_seq)
        self.assertFalse(K.is_valid_closure_record(pl_urs[1]))
        self.assertTrue(K.is_valid_closure_record(pl_urs[2]))
        self.assertEqual(gates.state_before(pl_urs, 3)[0].get("q"), "U")
        self.assertFalse(gates.g4_void_cycle(": ?q  hint=h\n: resolve q  was=U  now=T  why=ok", "meta")[0])
        self.assertFalse(gates.g5_resolve_integrity(ungrounded_res_seq, "meta")[0])
        for bad_closure_ln in (
            ": resolve x  was=BAD  was=U  now=T  from=1  why=ok",
            ": resolve x  was=C  was=U  now=T  from=1  why=ok",
            ": resolve x  was=U  now=BAD  now=T  from=1  why=ok",
            ": resolve x  tag=y  was=U  now=T  from=1  why=ok",
            ": resolve x  lvl=1  lvl=2  was=U  now=T  from=1  why=ok",
            ": resolve x  lvl=0  was=U  now=T  from=1  why=ok",
            "! obstruction x  tag=y  from=1",
            "! obstruction x  lvl=1  lvl=2  from=1",
        ):
            doc_bc = f": ?x  hint=h\n{bad_closure_ln}"
            self.assertFalse(K.is_valid_closure_record(gates.parsed_lines(doc_bc)[-1]), bad_closure_ln)
            self.assertFalse(gates.g4_void_cycle(doc_bc, "meta")[0], bad_closure_ln)
            if bad_closure_ln.startswith(": resolve"):
                self.assertFalse(gates.g5_resolve_integrity(doc_bc, "meta")[0], bad_closure_ln)
            self.assertEqual(gates.state_before(gates.parsed_lines(doc_bc + "\n. z=1  from=sa"), 3)[0].get("x"), "U", bad_closure_ln)

        # Round 59 regressions:
        # (1) `Session.merge` and `__setstate__` reject `resolve` carrying `?`-prefixed positional slot (`?next-step` / `?follow-up`) with `E_BAD_OP` before state mutation, matching `G5`:
        for bad_qpos_res in (
            ". x=ok  from=sa\n: resolve x  was=U  now=T  from=1  why=ok  ?next-step",
            ". x=ok  from=sa\n: resolve x  was=U  now=T  from=1  why=ok  ?follow-up",
        ):
            self.assertFalse(gates.g5_resolve_integrity(bad_qpos_res, "meta")[0], bad_qpos_res)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bad_qpos_res, "doc_b": ". peer=ok  from=sb"},
                K.E_BAD_OP,
            )

        # (2) Self/forward/dangling/cross-source numeric `from=` and invalid `from=` labels do not close `G3`/`G4` or mutate `state_before`/`replay_states`:
        for bad_cite_res in (
            ": ?q  hint=h\n: resolve q  was=U  now=T  from=2  why=ok",
            ": ?q  hint=h\n: resolve q  was=U  now=T  from=99  why=ok",
            ": ?q  hint=h\n: resolve q  was=U  now=T  from=1.5  why=ok",
        ):
            pl_bcr = gates.parsed_lines(bad_cite_res)
            self.assertFalse(K.is_valid_closure_record(pl_bcr[-1]), bad_cite_res)
            self.assertFalse(gates.g4_void_cycle(bad_cite_res, "meta")[0], bad_cite_res)
            self.assertFalse(gates.g5_resolve_integrity(bad_cite_res, "meta")[0], bad_cite_res)
            self.assertEqual(gates.replay_states(pl_bcr)[-1]["after"].get("q"), "U", bad_cite_res)
            self.assertEqual(gates.state_before(gates.parsed_lines(bad_cite_res + "\n. z=1  from=sa"), 3)[0].get("q"), "U", bad_cite_res)
        con_dangling_doc = ". x=v^C  from=lab\n: ?x  hint=h\n: resolve x  was=C  now=T  from=99  why=ok"
        self.assertFalse(gates.g3_con_discipline(con_dangling_doc, "meta")[0])
        self.assertFalse(gates.g4_void_cycle(con_dangling_doc, "meta")[0])
        self.assertEqual(gates.replay_states(gates.parsed_lines(con_dangling_doc))[-1]["after"].get("x"), "C")
        cross_src_res_doc = (
            "# --- source A ---\n. x=v^C  from=sa\n"
            "# --- source B ---\n: ?x  hint=h\n: resolve x  was=C  now=T  from=1  why=ok\n"
            "# --- merged ---\n. x=v^C"
        )
        pl_csr = gates.parsed_lines(cross_src_res_doc)
        self.assertFalse(K.is_valid_closure_record(pl_csr[2]))
        self.assertFalse(gates.g3_con_discipline(cross_src_res_doc, "b1")[0])
        self.assertFalse(gates.g4_void_cycle(cross_src_res_doc, "b1")[0])

        # (3) `value_findings` skips inferred range when neither endpoint appears in prior in-scope evidence, and checks when an endpoint appears:
        self.assertEqual(gates.value_findings(gates.parsed_lines(". control=ok  from=sa\n: bounds=10..20  from=1")), [])
        self.assertFalse(gates.value_findings(gates.parsed_lines(". lo=10  from=sa\n. control=ok  from=sa\n: bounds=10..20  from=2"))[0]["ok"])

        # (4) O(1) per-op `_verify_rendered_text` on non-citing `act` ops (no O(n^2) `_ops` scan):
        t0_act_n = time.perf_counter()
        s_act_n = K.Session()
        for idx_an in range(800):
            s_act_n.apply({"op": "act", "verb": f"step_{idx_an}"})
        s_act_n.close()
        self.assertLess(time.perf_counter() - t0_act_n, 2.5)

        # Round 60 regressions:
        # (1) `was=` that never held across the 4 prior readings neither closes `G3`/`G4` nor mutates `state_before`/`replay_states`:
        bad_was_con_doc = ". x=v^C  from=lab\n: ?x  hint=h\n: resolve x  was=U  now=T  from=2  why=ok"
        pl_bwc = gates.parsed_lines(bad_was_con_doc)
        self.assertFalse(K.is_valid_closure_record(pl_bwc[-1]))
        self.assertFalse(gates.g3_con_discipline(bad_was_con_doc, "meta")[0])
        self.assertFalse(gates.g4_void_cycle(bad_was_con_doc, "meta")[0])
        self.assertFalse(gates.g5_resolve_integrity(bad_was_con_doc, "meta")[0])
        self.assertEqual(gates.replay_states(pl_bwc)[-1]["after"].get("x"), "C")
        self.assertEqual(gates.state_before(gates.parsed_lines(bad_was_con_doc + "\n. z=1  from=sa"), 4)[0].get("x"), "C")

        # (2) `G4` tail-`!` fallback requires a `T`-rail non-empty, non-nullish `hint=` on the void line:
        for bad_tail_hint_doc in (
            ': ?q  hint=""\n! unresolved q',
            ': ?q  hint="\u200b"\n! unresolved q',
            ": ?q  hint=none\n! unresolved q",
            ": ?q  hint=h^U\n! unresolved q",
        ):
            self.assertFalse(gates.g4_void_cycle(bad_tail_hint_doc, "meta")[0], bad_tail_hint_doc)
        self.assertTrue(gates.g4_void_cycle(": ?q  hint=h\n! unresolved q", "meta")[0])

        # (3) `SPEC.md` §14.3 entry-point contract: raw `G5` allows commentary keys (`aux=`, `note=`) on `resolve` while `Session.merge` enforces the stricter IR key whitelist (`E_BAD_OP`):
        for extra_k_res in (
            ": ?x  hint=h\n: resolve x  was=U  now=T  from=1  why=ok  aux=new",
            ": ?x  hint=h\n: resolve x  was=U  now=T  from=1  why=ok  note=extra",
        ):
            self.assertTrue(gates.g5_resolve_integrity(extra_k_res, "meta")[0], extra_k_res)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": extra_k_res, "doc_b": ". peer=ok  from=sb"},
                K.E_BAD_OP,
            )

        # (4) `value_findings` / `g9_provenance` report full `candidates` alongside auto-repairable `unique`:
        amb_42_doc = ". a=42  from=sa\n. b=42  from=sb\n. ctrl=ok  from=sc\n: result=42  from=3"
        vf_a42 = gates.value_findings(gates.parsed_lines(amb_42_doc))
        self.assertEqual(len(vf_a42), 1)
        self.assertFalse(vf_a42[0]["ok"])
        self.assertEqual(vf_a42[0]["candidates"], [1, 2])
        self.assertEqual(vf_a42[0]["unique"], {})
        g9_ok_a42, g9_msg_a42 = gates.g9_provenance(amb_42_doc, "meta")
        self.assertFalse(g9_ok_a42)
        self.assertIn("candidates: [1, 2], unique: []", g9_msg_a42)

        # (5) `repair_provenance` preserves 1-character alphabetic category citations (including multi-word/multi-slot and decoy-neighbor cases) without keeping scientific `e`/`E` decoys:
        for grp_b_doc in (
            ". group=B  from=sa\n. reading=42  from=sb\n: result=B_42  from=1",
            ". group=B_SKU42  from=sa\n. reading=42  from=sb\n: result=approved_B_42  from=1",
            ". group=B_SKU42  from=sa\n. reading=42  from=sb\n: status=ok  result=B_42  from=1",
        ):
            rep_gb, notes_gb = gates.repair_provenance(grp_b_doc)
            self.assertTrue(notes_gb, grp_b_doc)
            self.assertEqual(gates.parsed_lines(rep_gb)[-1].from_refs, [1, 2], grp_b_doc)
            self.assertTrue(gates.run_gates(rep_gb, "meta")["all_pass"], rep_gb)
        for sci_decoy_doc, exp_sci_refs in (
            (". measured=1.e-42  from=sa\n. group=e  from=sb\n: result=1.e-42  from=2", [1]),
            (". noise=1.e-10  from=sa\n. reading=42  from=sb\n: result=e_42  from=1", [2]),
            (". noise=1.E+10  from=sa\n. reading=42  from=sb\n: result=e_42  from=1", [2]),
            (". noise=1.e-1420  from=sa\n. reading=42  from=sb\n: result=e_42  from=1", [2]),
        ):
            rep_sde, _ = gates.repair_provenance(sci_decoy_doc)
            self.assertEqual(gates.parsed_lines(rep_sde)[-1].from_refs, exp_sci_refs, sci_decoy_doc)
        self.assertFalse(gates.g4_void_cycle(': ?q  hint=ok  hint=""\n! unresolved q', "meta")[0])

        # (6) In-memory `embed_json` / `project_json` preserves structured `AtomRecord.path`, empty containers, and `null` unresolved sidecars (§11.2):
        from wcy_merge import embed_json, project_json
        for jb_obj in ({}, [], {"a": []}, {"a": {}}, {"a.b": "v"}, {"a": {"b": "v"}}):
            proj_jb, sc_jb = project_json(embed_json(jb_obj))
            self.assertEqual(proj_jb, jb_obj)
            self.assertEqual(sc_jb.unresolved, [])
        for null_jb, exp_unres_tag in (({"a": None}, "a"), ({"a": "v", "b": None}, "b")):
            proj_nj, sc_nj = project_json(embed_json(null_jb))
            self.assertEqual(proj_nj, null_jb)
            self.assertEqual(sc_nj.unresolved, [{"path": exp_unres_tag, "tag": exp_unres_tag, "state": "UNK"}])

        # Round 61 regressions:
        # (1) Post-merge `Session.close()` / `_verify_surface_gates` / `__setstate__` preserve independent merge source boundaries when computing `valid_closure_line_nums`:
        s_m_lvl = K.Session(kind="b1")
        m_lvl = s_m_lvl.apply(
            {
                "op": "merge",
                "doc_a": ". x=a  lvl=2",
                "doc_b": ": resolve x  was=U  now=F  from=lab  why=ok  lvl=2\n. x=v^C  from=lab",
            }
        )
        s_m_lvl.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [m_lvl], "why": "ok", "lvl": 1})
        obs_m_lvl2 = s_m_lvl.apply({"op": "observe", "tag": "x", "value": "b", "source": "lab", "lvl": 2})
        s_m_lvl.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [obs_m_lvl2], "why": "ok", "lvl": 2})
        s_m_lvl_rt = pickle.loads(pickle.dumps(s_m_lvl))
        s_m_lvl.close()
        s_m_lvl_rt.close()
        out_m_lvl = s_m_lvl.render()
        self.assertEqual(s_m_lvl_rt.render(), out_m_lvl)
        self.assertTrue(gates.run_gates(out_m_lvl, "b1")["all_pass"], out_m_lvl)

        s_m_ch = K.Session(kind="b1")
        m_ch = s_m_ch.apply(
            {
                "op": "merge",
                "doc_a": ". x=a",
                "doc_b": ": ?x  hint=h\n: resolve x  was=U  now=F  from=1  why=ok\n. x=a  from=sb",
            }
        )
        r1_ch = s_m_ch.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [m_ch], "why": "ok1"})
        s_m_ch.apply({"op": "resolve", "tag": "x", "to": "T", "evidence": [m_ch, r1_ch], "why": "ok2"})
        s_m_ch_rt = pickle.loads(pickle.dumps(s_m_ch))
        s_m_ch.close()
        s_m_ch_rt.close()
        out_m_ch = s_m_ch.render()
        self.assertEqual(s_m_ch_rt.render(), out_m_ch)
        self.assertTrue(gates.run_gates(out_m_ch, "b1")["all_pass"], out_m_ch)

        # (2) `is_valid_closure_record(..., check_prior_state=True)` requires verified document context with preserved merge-section boundaries (`gates.parsed_lines`, `doc_text=...`, or `lines=...` with `iso_bounds=...`):
        raw_bwc = K.flatten(K.parse_wcy(bad_was_con_doc))
        self.assertRaises(ValueError, K.is_valid_closure_record, raw_bwc[-1])
        self.assertRaises(ValueError, K.is_valid_closure_record, raw_bwc[-1], lines=raw_bwc)
        self.assertFalse(K.is_valid_closure_record(raw_bwc[-1], lines=raw_bwc, iso_bounds={}))
        self.assertFalse(K.is_valid_closure_record(raw_bwc[-1], lines=gates.parsed_lines(bad_was_con_doc)))
        self.assertFalse(K.is_valid_closure_record(raw_bwc[-1], doc_text=bad_was_con_doc))
        self.assertTrue(K.is_valid_closure_record(raw_bwc[-1], check_prior_state=False))
        ok_was_doc = ": ?x  hint=h\n: resolve x  was=U  now=T  from=1  why=ok"
        raw_ok_was = K.flatten(K.parse_wcy(ok_was_doc))
        self.assertRaises(ValueError, K.is_valid_closure_record, raw_ok_was[-1])
        self.assertRaises(ValueError, K.is_valid_closure_record, raw_ok_was[-1], lines=raw_ok_was)
        self.assertTrue(K.is_valid_closure_record(raw_ok_was[-1], lines=raw_ok_was, iso_bounds={}))
        self.assertTrue(K.is_valid_closure_record(raw_ok_was[-1], lines=gates.parsed_lines(ok_was_doc)))
        self.assertTrue(K.is_valid_closure_record(raw_ok_was[-1], doc_text=ok_was_doc))
        self.assertRaises(ValueError, K.is_valid_closure_record, raw_bwc[-1], lines=raw_ok_was, iso_bounds={})

        # (3) `has_valid_void_hint` & `G4` reject bare/whitespace/`Cf`/`!=`/non-`T` `hint=` tokens alongside valid `hint=ok`:
        for bad_raw_hint_doc in (
            ": ?q  hint=ok  hint=\n! unresolved q",
            ": ?q  hint=\n! unresolved q",
            ": ?q  hi\u200bnt=\n! unresolved q",
            ": ?q  hint=ok  hi\u200bnt=\n! unresolved q",
            ": ?q  hint=ok  hint=\t\n! unresolved q",
            ": ?q  hint=ok  hint!=bad\n! unresolved q",
            ': ?q  hint="ok"^F\n! unresolved q',
        ):
            self.assertFalse(K.has_valid_void_hint(gates.parsed_lines(bad_raw_hint_doc)[0]), bad_raw_hint_doc)
            self.assertFalse(gates.g4_void_cycle(bad_raw_hint_doc, "meta")[0], bad_raw_hint_doc)
        for ok_raw_hint_doc in (
            ": ?q  hint=ok\n! unresolved q",
            ": ?q  hi\u200bnt=ok\n! unresolved q",
            ': ?q  hint="^F"\n! unresolved q',
        ):
            self.assertTrue(K.has_valid_void_hint(K.flatten(K.parse_wcy(ok_raw_hint_doc))[0]), ok_raw_hint_doc)
            self.assertTrue(gates.g4_void_cycle(ok_raw_hint_doc, "meta")[0], ok_raw_hint_doc)

        # Round 62 regressions:
        # (1) Merge `g5_borrow_con` rejects cross-source `was=C` on `doc_text=`, `gates.parsed_lines(...)`, and `lines=... + iso_bounds=...`, and refuses unstamped `lines=flatten(parse_wcy(...))` without `iso_bounds`:
        g5_borrow_con = (
            "# --- source A ---\n. x=a  from=sa\n. x!=b  from=sa\n"
            "# --- source B ---\n: resolve x  was=C  now=T  from=sb  why=borrowed\n"
            "# --- merged ---\n. x=a^C"
        )
        raw_gbc = K.flatten(K.parse_wcy(g5_borrow_con))
        pl_gbc = gates.parsed_lines(g5_borrow_con)
        self.assertFalse(K.is_valid_closure_record(pl_gbc[2]))
        self.assertFalse(K.is_valid_closure_record(raw_gbc[2], lines=pl_gbc))
        self.assertFalse(K.is_valid_closure_record(raw_gbc[2], doc_text=g5_borrow_con))
        self.assertFalse(
            K.is_valid_closure_record(raw_gbc[2], lines=raw_gbc, iso_bounds=K.merge_source_bounds_by_line(g5_borrow_con))
        )
        self.assertRaises(ValueError, K.is_valid_closure_record, raw_gbc[2], lines=raw_gbc)

        # (2) `repair_provenance` never invalidates a valid downstream closure or flips passing `G3`/`G4`/`G5`/`G7` to FAIL:
        rp_g4_guard_doc = (
            ": resolve x  was=U  now=T  from=2,lab  why=ok\n"
            ": ?x  hint=h\n"
            ": resolve x  was=U  now=F  from=lab  why=ok"
        )
        self.assertTrue(gates.g4_void_cycle(rp_g4_guard_doc, "meta")[0])
        rep_g4g, notes_g4g = gates.repair_provenance(rp_g4_guard_doc)
        self.assertEqual(rep_g4g, rp_g4_guard_doc)
        self.assertEqual(notes_g4g, [])
        self.assertTrue(gates.g4_void_cycle(rep_g4g, "meta")[0])

        rp_g3_guard_doc = (
            ": resolve x  was=U  now=T  from=2,lab  why=ok\n"
            ". x=b^F  from=lab"
        )
        self.assertTrue(gates.g3_con_discipline(rp_g3_guard_doc, "meta")[0])
        rep_g3g, notes_g3g = gates.repair_provenance(rp_g3_guard_doc)
        self.assertEqual(rep_g3g, rp_g3_guard_doc)
        self.assertEqual(notes_g3g, [])
        self.assertTrue(gates.g3_con_discipline(rep_g3g, "meta")[0])

        # (3) `dataclasses.replace` and `copy.replace` on open and closed `Session` preserve `_ops`, `_closed`, and `render()` (and reject `init=False` / invalid `kind` overrides):
        import dataclasses as _dc_mod
        s_dc_open = K.Session(doc_id="orig")
        s_dc_open.apply({"op": "observe", "tag": "x", "value": 1, "source": "lab"})
        s_dc_open_cp = _dc_mod.replace(s_dc_open, doc_id="open_copy")
        self.assertEqual(s_dc_open_cp.doc_id, "open_copy")
        self.assertEqual(s_dc_open_cp.ops, s_dc_open.ops)
        self.assertFalse(s_dc_open_cp._closed)
        self.assertEqual(s_dc_open_cp.render(), ". x=1  from=lab")
        s_dc_open.close()
        s_dc_closed_cp = _dc_mod.replace(s_dc_open, doc_id="closed_copy")
        self.assertEqual(s_dc_closed_cp.doc_id, "closed_copy")
        self.assertEqual(s_dc_closed_cp.ops, s_dc_open.ops)
        self.assertTrue(s_dc_closed_cp._closed)
        self.assertEqual(s_dc_closed_cp.render(), ". x=1  from=lab")
        if hasattr(copy, "replace"):
            s_cr_cp = copy.replace(s_dc_open, doc_id="copy_replace")
            self.assertEqual(s_cr_cp.doc_id, "copy_replace")
            self.assertTrue(s_cr_cp._closed)
            self.assertEqual(s_cr_cp.render(), ". x=1  from=lab")
        self.assertRaises(TypeError, _dc_mod.replace, s_dc_open, _ops=[])
        self.assertRaises(TypeError, _dc_mod.replace, s_dc_open, _closed=False)
        self.assertRaises(TypeError, K.Session, _replace_state="forged")
        with self.assertRaises(K.KernelError) as cm_dc_k:
            _dc_mod.replace(s_dc_open, kind="b1")
        self.assertEqual(cm_dc_k.exception.code, K.E_BAD_OP)

        # (4) `gates.state_before` and `gates.replay_states` require `iso_bounds` on cross-document spliced/unstamped lists and recompute fresh when `iso_bounds={}` is supplied:
        l_sp1 = gates.parsed_lines(": ?q  hint=h")[0]
        l_sp2 = gates.parsed_lines(": ?q  hint=h\n: resolve q  was=U  now=T  from=1  why=ok")[1]
        spliced_q = [l_sp1, l_sp2]
        self.assertRaises(ValueError, gates.state_before, spliced_q, 3)
        self.assertRaises(ValueError, gates.replay_states, spliced_q)
        self.assertEqual(gates.state_before(spliced_q, 3, iso_bounds={})[0].get("q"), "T")
        self.assertEqual(gates.replay_states(spliced_q, iso_bounds={})[-1]["after"].get("q"), "T")

        # (5) `_is_companion_resolve_for_citing_line` requires a valid `T`-rail `hint=` on `?tag` and a valid companion `resolve` record:
        for bad_comp_hint_doc in (
            ": ?z  hint!=http2\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1",
            ": ?z  hint=http2^F\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1",
            ": ?z  hint=http2  hint=\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1",
            ": ?z  hint=http2\n: resolve z  was=C  now=T  from=1  why=http2\n: z=http2  from=1",
        ):
            self.assertFalse(gates.value_findings(gates.parsed_lines(bad_comp_hint_doc))[0]["ok"], bad_comp_hint_doc)
            self.assertFalse(gates.g9_provenance(bad_comp_hint_doc, "meta")[0], bad_comp_hint_doc)

        # Round 63 regressions:
        # (1) Deterministic `_doc_sig` & `_resolve_verified_iso_bounds` across `state_before`, `replay_states`, `value_findings`, and `provenance_findings`:
        iso_gbc = K.merge_source_bounds_by_line(g5_borrow_con)
        self.assertRaises(ValueError, gates.state_before, raw_gbc, 3)
        self.assertRaises(ValueError, gates.replay_states, raw_gbc)
        self.assertRaises(ValueError, gates.value_findings, raw_gbc)
        self.assertRaises(ValueError, gates.provenance_findings, raw_gbc)
        self.assertEqual(gates.state_before(pl_gbc, 3)[0].get("x"), None)
        self.assertEqual(gates.state_before(raw_gbc, 3, iso_bounds=iso_gbc)[0].get("x"), None)
        self.assertEqual(gates.replay_states(pl_gbc)[2]["after"].get("x"), "C")
        self.assertEqual(gates.replay_states(raw_gbc, iso_bounds=iso_gbc)[2]["after"].get("x"), "C")
        pl_gbc_a = gates.parsed_lines(g5_borrow_con)
        pl_gbc_b = gates.parsed_lines(g5_borrow_con)
        pl_gbc_a[-1] = pl_gbc_b[-1]
        self.assertEqual(gates.state_before(pl_gbc_a, 3)[0].get("x"), None)
        self.assertEqual(gates.replay_states(pl_gbc_a)[2]["after"].get("x"), "C")

        # (2) `value_findings` & `repair_provenance` propagate `iso_bounds` into `_lines_containing` companion `resolve` checks on 3-section merge traces:
        merge_comp_doc = (
            "# --- source A ---\n. z=ready  from=sa\n"
            "# --- source B ---\n: ?z  hint=http2\n: resolve z  was=U  now=T  from=2  why=http2\n"
            "# --- merged ---\n. z=http2  from=1,2"
        )
        raw_mcd = K.flatten(K.parse_wcy(merge_comp_doc))
        iso_mcd = K.merge_source_bounds_by_line(merge_comp_doc)
        self.assertEqual(gates.value_findings(gates.parsed_lines(merge_comp_doc)), [])
        self.assertEqual(gates.value_findings(raw_mcd, iso_bounds=iso_mcd), [])
        merge_comp_fix_doc = (
            "# --- source A ---\n. z=ready  from=sa\n"
            "# --- source B ---\n: ?z  hint=http2\n: resolve z  was=U  now=T  from=2  why=http2\n"
            "# --- merged ---\n. z=http2  from=1,2\n"
            "# --- resolution ---\n: z=http2  from=1,2"
        )
        rep_mcf, notes_mcf = gates.repair_provenance(merge_comp_fix_doc)
        self.assertTrue(notes_mcf)
        self.assertEqual(gates.parsed_lines(rep_mcf)[-1].from_refs, [1, 4])

        # (3) `is_valid_closure_record` verifies exhaustive `_line_full_sig` against `doc_text`, `lines`, and stamped `parsed_lines` (rejecting mutated `record.target` / `slots` / `lvl`):
        for mut_doc, bad_tgt in (
            (". x=v  from=lab\n: resolve q  was=U  now=T  from=lab  why=ok", "x"),
            (". y=known  from=lab\n: ?x  hint=h\n: resolve x  was=U  now=T  from=2  why=ok", "y"),
        ):
            pl_mut = gates.parsed_lines(mut_doc)
            pl_mut[-1].record.target = bad_tgt
            self.assertRaises(ValueError, K.is_valid_closure_record, pl_mut[-1])
            self.assertRaises(ValueError, K.is_valid_closure_record, pl_mut[-1], doc_text=mut_doc)
            self.assertFalse(K.is_valid_closure_record(pl_mut[-1], check_prior_state=False))
            raw_mut = K.flatten(K.parse_wcy(mut_doc))
            raw_mut[-1].record.target = bad_tgt
            self.assertRaises(ValueError, K.is_valid_closure_record, raw_mut[-1], doc_text=mut_doc)
            self.assertFalse(K.is_valid_closure_record(raw_mut[-1], lines=raw_mut, iso_bounds={}))
        raw_fref_mut = K.flatten(K.parse_wcy(". x=v^C  from=sa\n: resolve x  was=C  now=F  from=99  why=ok"))
        raw_fref_mut[1].from_refs = [1]
        self.assertFalse(K.is_valid_closure_record(raw_fref_mut[1], lines=raw_fref_mut, iso_bounds={}))
        self.assertEqual(gates.replay_states(raw_fref_mut, iso_bounds={})[-1]["after"].get("x"), "C")
        raw_empty_mut = K.flatten(K.parse_wcy(": ?x  hint=h\n: resolve x  was=U  now=T  from=1  why=ok"))
        raw_empty_mut[1].raw = ""
        self.assertFalse(K.is_valid_closure_record(raw_empty_mut[1], check_prior_state=False))
        self.assertFalse(K.is_valid_closure_record(raw_empty_mut[1], lines=raw_empty_mut, iso_bounds={}))

        # Round 64 regressions:
        # (1) Chained unquoted rail suffixes with intervening horizontal tab or U+00A0 (`. x=none^T\t^F`, `. x="none"\t^F`, `. x=none^T\u00a0^F`):
        for bad_rail_ws in (". x=none^T\t^F", '. x="none"\t^F', ". x=none^T\u00a0^F", "> delete^T\t^F"):
            self.assertTrue(K.g6_problems(K.flatten(K.parse_wcy(bad_rail_ws))), bad_rail_ws)
            self.assertFalse(gates.g6_retraction_form(bad_rail_ws, "meta")[0], bad_rail_ws)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bad_rail_ws + "  from=sa", "doc_b": ". y=1  from=sb"},
                K.E_NULL_VALUE,
            )
        for bad_val_ws in ("none^T\t^F", '"none"\t^F', "none^T\u00a0^F"):
            self.assert_atomic_rejection(
                K.Session(),
                {"op": "observe", "tag": "x", "value": bad_val_ws, "source": "lab"},
                K.E_NULL_VALUE,
            )
        self.assertEqual(K.g6_problems(K.flatten(K.parse_wcy('. x="none^T"\t^F'))), [])

        # (2) `resolve_verified_iso_bounds` & `is_valid_closure_record` reject explicit `iso_bounds={}` overriding stamped `parsed_lines` merge boundaries:
        self.assertRaises(ValueError, gates.state_before, pl_gbc, 3, iso_bounds={})
        self.assertRaises(ValueError, gates.replay_states, pl_gbc, iso_bounds={})
        self.assertRaises(ValueError, gates.value_findings, pl_gbc, iso_bounds={})
        self.assertRaises(ValueError, gates.provenance_findings, pl_gbc, iso_bounds={})
        self.assertRaises(ValueError, K.is_valid_closure_record, pl_gbc[2], lines=pl_gbc, iso_bounds={})
        pl_gbc_part = gates.parsed_lines(g5_borrow_con)
        delattr(pl_gbc_part[0], "_parsed_doc_stamp")
        self.assertRaises(ValueError, gates.state_before, pl_gbc_part, 3, iso_bounds={})

        # (3) Closure-sealed `_parsed_doc_stamp` & `_cf_norm_stamp` resist `_doc_valid_closures`, `_doc_line_nums`, `_cf_normalized`, and `_parsed_doc_stamp` tampering while preserving `copy.copy` / `copy.deepcopy` and pickling safely:
        pl_gbc_dc = copy.deepcopy(pl_gbc)
        self.assertEqual(gates.state_before(pl_gbc_dc, 3)[0].get("x"), None)
        self.assertEqual(gates.replay_states(pl_gbc_dc)[2]["after"].get("x"), "C")
        self.assertRaises(ValueError, gates.state_before, pl_gbc_dc, 3, iso_bounds={})
        pl_gbc_dc[2].record.target = "y"
        self.assertRaises(ValueError, K.is_valid_closure_record, pl_gbc_dc[2])
        self.assertFalse(K.is_valid_closure_record(pl_gbc[2]))
        pl_gbc_unpickled = pickle.loads(pickle.dumps(pl_gbc))
        self.assertRaises(ValueError, gates.state_before, pl_gbc_unpickled, 3)
        self.assertEqual(gates.state_before(pl_gbc_unpickled, 3, iso_bounds=iso_gbc)[0].get("x"), None)
        pl_bwc_tamp = gates.parsed_lines(
            ". z=0  from=sz\n. x=1  from=sa\n. x!=1  from=2\n: resolve x  was=U  now=T  from=1  why=bad"
        )
        setattr(pl_bwc_tamp[0], "_doc_valid_closures", frozenset({4}))
        setattr(pl_bwc_tamp[3], "_doc_valid_closures", frozenset({4}))
        self.assertFalse(K.is_valid_closure_record(pl_bwc_tamp[3]))
        self.assertEqual(gates.replay_states(pl_bwc_tamp)[-1]["after"].get("x"), "C")
        self.assertEqual(gates.state_before(pl_bwc_tamp, 4)[0].get("x"), "C")
        setattr(pl_bwc_tamp[3], "_parsed_doc_stamp", (object(), 3))
        self.assertRaises(ValueError, K.is_valid_closure_record, pl_bwc_tamp[3])
        self.assertRaises(ValueError, gates.replay_states, pl_bwc_tamp)
        self.assertRaises(ValueError, gates.replay_states, pl_bwc_tamp, iso_bounds={})
        raw_cf_tamp = K.flatten(K.parse_wcy(": ?n\u200bone  hint=h"))
        setattr(raw_cf_tamp[0], "_cf_normalized", True)
        self.assertTrue(K.g6_problems(raw_cf_tamp))

        # (4) `_is_companion_resolve_for_citing_line` requires exact whole comma-separated `hint=` option equality:
        for bad_sub_hint_doc in (
            ": ?z  hint=no_http2,manual\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1",
            ": ?z  hint=http2  hint=manual\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1",
        ):
            vf_bsh = gates.value_findings(gates.parsed_lines(bad_sub_hint_doc))
            self.assertEqual(len(vf_bsh), 1, bad_sub_hint_doc)
            self.assertFalse(vf_bsh[0]["ok"], bad_sub_hint_doc)
            self.assertEqual(vf_bsh[0]["candidates"], [2], bad_sub_hint_doc)
            self.assertFalse(gates.g9_provenance(bad_sub_hint_doc, "meta")[0], bad_sub_hint_doc)
        for ok_sub_hint_doc in (
            ": ?z  hint=http2,manual\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1",
            ': ?z  hint="http2",manual\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1',
            ': ?z  hint="http2,manual"\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1',
        ):
            self.assertEqual(gates.value_findings(gates.parsed_lines(ok_sub_hint_doc)), [], ok_sub_hint_doc)
            self.assertTrue(gates.g9_provenance(ok_sub_hint_doc, "meta")[0], ok_sub_hint_doc)

        # Round 65 regressions:
        # (1) `gates.state_before` accepts no `_preverified_vc` bypass and always enforces `_resolve_verified_iso_bounds`:
        self.assertRaises(TypeError, gates.state_before, pl_gbc, 3, iso_bounds={}, _preverified_vc=frozenset())

        # (2) `stamp_parsed_lines` parses directly from `text: str` (rejecting extra `out` argument so mismatched text/lines cannot be stamped):
        self.assertRaises(TypeError, K.stamp_parsed_lines, ". y=1  from=sa", raw_gbc)
        self.assertEqual(gates.state_before(K.stamp_parsed_lines(g5_borrow_con), 3)[0].get("x"), None)

        # (3) Quoted literal `^T/^F` inside `hint="..."` (`hint="http2^T"`, `hint="http2^F"`, `hint="http2^T,manual"`, `hint="http2^T",manual`) is NOT re-stripped:
        for q_rail_hint_doc in (
            ': ?z  hint="http2^T"\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1',
            ': ?z  hint="http2^F"\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1',
            ': ?z  hint="http2^T,manual"\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1',
            ': ?z  hint="http2^T",manual\n: resolve z  was=U  now=T  from=1  why=http2\n: z=http2  from=1',
        ):
            vf_qrh = gates.value_findings(gates.parsed_lines(q_rail_hint_doc))
            self.assertEqual(len(vf_qrh), 1, q_rail_hint_doc)
            self.assertFalse(vf_qrh[0]["ok"], q_rail_hint_doc)
            self.assertEqual(vf_qrh[0]["candidates"], [2], q_rail_hint_doc)
            self.assertFalse(gates.g9_provenance(q_rail_hint_doc, "meta")[0], q_rail_hint_doc)

        # (4) Quoted literal `^T/^F` on `~ schema` `fields=` / `name=` / `resolve` `tag=` / `obstruction` `tag=` raises `E_BAD_OP` (not false `E_NULL_VALUE`):
        for bad_q_schema_src in (
            '~ schema s  fields="a,none^T"\n. a=1  from=sa',
            '~ schema "none^T"  fields=a\n. a=1  from=sa',
            '~ schema s  name="delete^T"  fields=a\n. a=1  from=sa',
            '. a=1  from=sa\n! obstruction a  tag="delete^T"  from=1  note=stuck',
            ': ?a  hint=h\n: resolve a  was=U  now=T  tag="delete^T"  from=1  why=ok',
        ):
            self.assertEqual(K.g6_problems(K.flatten(K.parse_wcy(bad_q_schema_src))), [], bad_q_schema_src)
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bad_q_schema_src, "doc_b": ". b=1  from=sb"},
                K.E_BAD_OP,
            )
        self.assert_atomic_rejection(
            K.Session(kind="b1"),
            {"op": "merge", "doc_a": '~ schema s  fields="a,none"\n. a=1  from=sa', "doc_b": ". b=1  from=sb"},
            K.E_NULL_VALUE,
        )

        # Round 66 regressions:
        # (1) Truncated/gapped `lines` slices (`p[1:]`) fail `is_valid_closure_record`, and conflicting single-line `iso_bounds={}` on stamped `parsed_lines` raises `ValueError`:
        p_inc = K.flatten(K.parse_wcy(". x=v^C  from=lab\n: resolve x  was=U  now=T  from=lab  why=ok"))
        self.assertFalse(K.is_valid_closure_record(p_inc[1], lines=p_inc[1:], iso_bounds={}))
        self.assertEqual(K.valid_closure_line_nums(p_inc[1:], iso_bounds={}), set())
        pl_inc = gates.parsed_lines(". x=v^C  from=lab\n: resolve x  was=U  now=T  from=lab  why=ok")
        self.assertFalse(K.is_valid_closure_record(pl_inc[1], lines=pl_inc[1:], iso_bounds={}))
        self.assertRaises(ValueError, K.is_valid_closure_record, p_inc[1], lines=p_inc[1:], iso_bounds={2: (2, 2)})
        self.assertRaises(ValueError, K.is_valid_closure_record, pl_gbc[2], iso_bounds={})
        self.assertFalse(K.is_valid_closure_record(pl_gbc[2], iso_bounds=iso_gbc))
        m_gap_doc = (
            "# --- source A ---\n. a=1  from=sa\n"
            "# --- source B ---\n. x=v^C  from=lab\n: resolve x  was=U  now=T  from=lab  why=ok\n"
            "# --- merged ---\n. a=1^T\n. x=v^C"
        )
        p_mg = K.flatten(K.parse_wcy(m_gap_doc))
        sliced_mg = [p_mg[0], p_mg[2], p_mg[3], p_mg[4]]
        self.assertFalse(
            K.is_valid_closure_record(p_mg[2], lines=sliced_mg, iso_bounds={1: (1, 1), 3: (3, 3)})
        )

        # (2) Mutated prior evidence line (`p[0].slots[0].rail = "C"` on `. x=v`) cannot forge `was=C` or corrupt `state_before`/`replay_states`:
        for raw_prior_doc in (
            ". x=v  from=lab\n: resolve x  was=C  now=T  from=lab  why=ok",
            ". x\u200b=v  from=lab\n: resolve x  was=C  now=T  from=lab  why=ok",
        ):
            p_mut_pr = K.flatten(K.parse_wcy(raw_prior_doc))
            p_mut_pr[0].slots[0].rail = "C"
            self.assertFalse(K.is_valid_closure_record(p_mut_pr[1], lines=p_mut_pr, iso_bounds={}))
            self.assertFalse(K.is_valid_closure_record(p_mut_pr[1], doc_text=raw_prior_doc))
            self.assertEqual(gates.state_before(p_mut_pr, 2, iso_bounds={})[0].get("x"), "T")
            self.assertEqual(gates.replay_states(p_mut_pr, iso_bounds={})[-1]["after"].get("x"), "T")

        # (3) `repair_provenance` abstains when merge section roles (`source A` + `source B` +/- `merged`) are declared but `extract_merge_sections` fails:
        for bad_3sec_rp_doc in (
            "# --- source A ---\n. x=red\n# --- source B ---\n. y=ok\n: x=blue  from=2\n# --- merged ---\n",
            "# --- source A ---\n. x=red\n# --- source B ---\n. y=ok\n: x=blue  from=2",
        ):
            rep_b3s, notes_b3s = gates.repair_provenance(bad_3sec_rp_doc)
            self.assertEqual(rep_b3s, bad_3sec_rp_doc)
            self.assertEqual(notes_b3s, [])

        # (4) `_check_merge_source_lines` enforces asserting `=` & `T` rail on `~ schema` / `~ schema+` / `lvl=` and validates `! schema_change_refused`:
        for bad_merge_schema_rail in (
            "~ schema s  fields=legacy^F\n. a=1  from=sa",
            "~ schema s  fields!=legacy\n. a=1  from=sa",
            "~ schema s  fields!=legacy^T\n. a=1  from=sa",
            "~ schema^F s  fields=a\n. a=1  from=sa",
            '~ schema s  "none^T"  fields=a\n. a=1  from=sa',
            "~ schema s  name!=s^T  fields=a\n. a=1  from=sa",
            ". a=1  lvl!=1^T  from=sa",
            ". a=1  lvl!=2^T  from=sa",
            '! schema_change_refused  field="none^T"\n. a=1  from=sa',
            '! schema_change_refused  "none^T"\n. a=1  from=sa',
            '! schema_change_refused  tag="none^T"\n. a=1  from=sa',
            '! schema_change_refused  f1  "none^T"\n. a=1  from=sa',
            "! schema_change_refused  f1  bad^F\n. a=1  from=sa",
            "! schema_change_refused  f1  extra!=bad^T\n. a=1  from=sa",
            "! schema_change_refused  field!=x\n. a=1  from=sa",
            "! schema_change_refused  field=x^F\n. a=1  from=sa",
            "! schema_change_refused\n. a=1  from=sa",
            ". a=1  from=sa\n! obstruction a  tag!=a^T  from=1  note=stuck",
        ):
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bad_merge_schema_rail, "doc_b": ". b=1  from=sb"},
                K.E_BAD_OP,
            )

        # (5) `Cf` inside `conf=` RHS (`conf=0.42  co\u200bnf=0.\u200b8` and `conf=0.42  conf=0.\u200b8`) updates effective conf to `0.8`:
        for cf_conf_doc in (
            ". measured=0.42  from=src\n. ctrl=ok  conf=0.42  co\u200bnf=0.\u200b8  from=src\n: result=0.42  from=2",
            ". measured=0.42  from=src\n. ctrl=ok  conf=0.42  conf=0.\u200b8  from=src\n: result=0.42  from=2",
        ):
            self.assertEqual(gates.parsed_lines(cf_conf_doc)[1].conf, 0.8)
            self.assertFalse(gates.g9_provenance(cf_conf_doc, "meta")[0], cf_conf_doc)

        # (6) Two-pointer `(si, si_hi)` / `(ri, ri_hi)` O(|val_s|) span bounds on overlapping multi-sci tokens:
        t0_sci = time.perf_counter()
        u_sci = "1e1/"
        self.assertFalse(gates._text_has_token_boundary(u_sci * 6000 + "x", u_sci * 3000))
        self.assertLess(time.perf_counter() - t0_sci, 1.0)

        # `_text_has_token_boundary` checks the matched interval's own start offset when `at_start=True`:
        self.assertFalse(gates._text_has_token_boundary("10/10..20", "10..20", at_start=True))
        self.assertFalse(gates._text_has_token_boundary("10..20/30..40", "30..40", at_start=True))
        self.assertFalse(gates._text_has_token_boundary("10...10..20", "10..20", at_start=True))
        self.assertTrue(gates._text_has_token_boundary("10..20/30..40", "10..20", at_start=True))
        self.assertTrue(gates._text_has_token_boundary("+10..20", "10..20", at_start=True))
        self.assertTrue(gates._text_has_token_boundary("10/10..20", "10..20", at_start=False))

        # Control character `"\n"` raises `E_BAD_OP` (control check precedes whitespace `E_NULL_VALUE`):
        self.assert_atomic_rejection(
            K.Session(), {"op": "observe", "tag": "x", "value": "\n", "source": "lab"}, K.E_BAD_OP
        )
        self.assert_atomic_rejection(
            K.Session(), {"op": "observe", "tag": "x", "value": "   ", "source": "lab"}, K.E_NULL_VALUE
        )

        # Round 67 regressions:
        # (1) Merge traces with preamble WCY lines before `source A` or interlude sections between `source A` and `source B`
        #     certify valid closures identically across `gates.parsed_lines`, `doc_text=`, and `flatten(parse_wcy)` + `iso_bounds`, in O(n) time:
        for pre_m_doc, res_idx_m, res_ln_m, chk_upto_m, chk_tag_m in (
            (
                ". pre=ok\n# --- source A ---\n: ?q  hint=h\n: resolve q  was=U  now=T  from=lab  why=ok\n. q=v\n"
                "# --- source B ---\n. b=ok\n# --- merged ---\n. q=v^T\n. b=ok",
                2,
                3,
                4,
                "q",
            ),
            (
                "> start\n# --- source A ---\n. x=ok\n# --- source B ---\n: resolve x  was=U  now=T  from=lab  why=ok\n"
                "# --- merged ---\n. x=ok^T",
                2,
                3,
                None,
                "x",
            ),
            (
                "# --- source A ---\n. x=ok\n# --- commentary ---\n> note\n"
                "# --- source B ---\n: resolve x  was=U  now=T  from=lab  why=ok\n# --- merged ---\n. x=ok^T",
                2,
                3,
                None,
                "x",
            ),
        ):
            pl_pm = gates.parsed_lines(pre_m_doc)
            raw_pm = K.flatten(K.parse_wcy(pre_m_doc))
            iso_pm = K.merge_source_bounds_by_line(pre_m_doc)
            self.assertTrue(K.is_valid_closure_record(pl_pm[res_idx_m]))
            self.assertTrue(K.is_valid_closure_record(raw_pm[res_idx_m], doc_text=pre_m_doc))
            self.assertTrue(K.is_valid_closure_record(raw_pm[res_idx_m], lines=raw_pm, iso_bounds=iso_pm))
            self.assertIn(res_ln_m, K.valid_closure_line_nums(raw_pm, iso_bounds=iso_pm))
            self.assertEqual(
                gates.replay_states(pl_pm)[res_idx_m]["after"].get(chk_tag_m),
                gates.replay_states(raw_pm, iso_bounds=iso_pm)[res_idx_m]["after"].get(chk_tag_m),
            )
            if chk_upto_m is not None:
                self.assertEqual(gates.state_before(pl_pm, chk_upto_m)[0].get(chk_tag_m), "T")
                self.assertEqual(gates.state_before(raw_pm, chk_upto_m, iso_bounds=iso_pm)[0].get(chk_tag_m), "T")
        s_lin = K.Session()
        t0_lin = time.perf_counter()
        for idx_act in range(600):
            s_lin.apply({"op": "act", "verb": "step", "params": {"i": idx_act}})
        s_lin.close()
        self.assertLess(time.perf_counter() - t0_lin, 3.0)

        # (2) 3-section merge traces with unphased non-WCY lines in `source A` / `source B` / `merged` / preamble / interlude
        #     report G1 AND G8 failure and `(text, [])` in `repair_provenance` without leaking `ValueError`:
        for unph_m_doc in (
            "# --- source A ---\n. a=ok\n# --- source B ---\nunphased_b\n# --- merged ---\nunphased_m",
            "# --- source A ---\nunphased_a\n# --- source B ---\n. b=ok\n# --- merged ---\n. b=ok",
            "# --- source A ---\n. a=ok\n# --- source B ---\n. b=ok\nunphased_b2\n# --- merged ---\n. a=ok^T",
            "# --- source A ---\n. x=ok\n. y=ok\n: x=ok  from=2\n# --- source B ---\n. z=ok\n# --- merged ---\n. x=ok^T\n. y=ok^T\n. z=ok^T\nunphased",
            "# --- source A ---\n. x=ok\n. y=aux\n: x=ok  from=2\n# --- source B ---\n. z=ok\n# --- merged ---\n. x=ok^T\n. y=aux^T\n. z=ok^T\nunphased",
            "unphased_pre\n# --- source A ---\n. x=ok\n. y=aux\n: x=ok  from=2\n# --- source B ---\n. z=ok\n# --- merged ---\n. x=ok^T\n. y=aux^T\n. z=ok^T",
            "# --- source A ---\n. x=ok\n. y=aux\n: x=ok  from=2\n# --- notes ---\nunphased_mid\n# --- source B ---\n. z=ok\n# --- merged ---\n. x=ok^T\n. y=aux^T\n. z=ok^T",
        ):
            g1_ok_u, g1_msg_u = gates.g1_parse(unph_m_doc, "b1")
            self.assertFalse(g1_ok_u, g1_msg_u)
            g8_ok_u, g8_msg_u = gates.g8_merge_replay(unph_m_doc, "b1")
            self.assertFalse(g8_ok_u, g8_msg_u)
            self.assertFalse(gates.run_gates(unph_m_doc, "b1")["all_pass"])
            rp_u, rp_notes_u = gates.repair_provenance(unph_m_doc)
            self.assertEqual(rp_u, unph_m_doc)
            self.assertEqual(rp_notes_u, [])

        # (3) `provenance_findings`, `value_findings`, `con_first_seen_candidates`, `has_valid_void_hint`, `void_hint_options`,
        #     and `g6_problems` enforce raw-consistency on unstamped `WCYLine` inputs:
        g9_mut_doc = ". x=42\n. y=ok\n: x=42  from=2"
        p_fref = K.flatten(K.parse_wcy(g9_mut_doc))
        p_fref[2].from_refs = [1]
        self.assertFalse(gates.provenance_findings(p_fref, iso_bounds={})[0]["ok"])
        self.assertEqual(gates.provenance_findings(p_fref, iso_bounds={})[0]["cited"], [2])
        self.assertFalse(gates.value_findings(p_fref, iso_bounds={})[0]["ok"])
        self.assertEqual(gates.value_findings(p_fref, iso_bounds={})[0]["cited"], [2])

        p_fref_hide = K.flatten(K.parse_wcy(g9_mut_doc))
        p_fref_hide[2].from_refs = []
        self.assertFalse(gates.provenance_findings(p_fref_hide, iso_bounds={})[0]["ok"])
        self.assertFalse(gates.value_findings(p_fref_hide, iso_bounds={})[0]["ok"])

        p_slot_m = K.flatten(K.parse_wcy(g9_mut_doc))
        p_slot_m[1].slots = list(p_slot_m[0].slots)
        self.assertEqual(gates.provenance_findings(p_slot_m, iso_bounds={})[0]["candidates"], [1])
        self.assertFalse(gates.provenance_findings(p_slot_m, iso_bounds={})[0]["ok"])
        self.assertEqual(gates.value_findings(p_slot_m, iso_bounds={})[0]["candidates"], [1])
        self.assertFalse(gates.value_findings(p_slot_m, iso_bounds={})[0]["ok"])

        p_raw_blank = K.flatten(K.parse_wcy(g9_mut_doc))
        p_raw_blank[2].raw = ""
        self.assertRaises(ValueError, gates.provenance_findings, p_raw_blank, iso_bounds={})
        self.assertRaises(ValueError, gates.value_findings, p_raw_blank, iso_bounds={})
        self.assertRaises(ValueError, gates.state_before, p_raw_blank, 3, iso_bounds={})
        self.assertRaises(ValueError, gates.replay_states, p_raw_blank, iso_bounds={})

        c_ln_m = K.flatten(K.parse_wcy(". x=v"))[0]
        c_ln_m.slots[0].rail = "C"
        self.assertEqual(gates.con_first_seen_candidates(c_ln_m), [])
        v_ln_m = K.flatten(K.parse_wcy(": ?q"))[0]
        v_ln_m.slots.append(K.flatten(K.parse_wcy(": ?q  hint=ok"))[0].slots[1])
        self.assertFalse(K.has_valid_void_hint(v_ln_m))
        self.assertEqual(K.void_hint_options(v_ln_m), [])
        g6_m1 = K.flatten(K.parse_wcy('. x="ok"'))
        g6_m1[0].slots[0].value = "none"
        self.assertTrue(K.g6_problems(g6_m1))
        g6_m2 = K.flatten(K.parse_wcy(': ?none'))
        g6_m2[0].slots = []
        self.assertTrue(K.g6_problems(g6_m2))

        # Round 68 regressions:
        # (1) `g6_problems` preserves exact per-slot & per-comma-item violation counts without string-level collapsing:
        for g6_cnt_doc, exp_g6_cnt in (
            (". x=none  x=none", 2),
            ("~ schema s  fields=none,none", 2),
            (". x=1  from=none,none", 2),
            ("~ schema name=none  fields=x", 1),
            ("! obstruction tag=delete_row  from=lab", 1),
        ):
            probs_cnt = K.g6_problems(K.flatten(K.parse_wcy(g6_cnt_doc)))
            self.assertEqual(len(probs_cnt), exp_g6_cnt, (g6_cnt_doc, probs_cnt))
            g6_gate_ok, g6_gate_msg = gates.g6_retraction_form(g6_cnt_doc, "meta")
            self.assertFalse(g6_gate_ok)
            self.assertIn(f"{exp_g6_cnt} deletion expression(s)", g6_gate_msg)

        # (2) Strict O(n + sum(|from_refs|)) `_was_holds` on BOTH 600 distinct-tag pairs AND 600 single-tag interleaved steps,
        #     plus randomized differential equivalence against sequential `Atom` replay:
        multi_tag_doc = "\n".join(
            f". t_{k}=v  from=lab\n: resolve t_{k}  was=U  now=T  from={2 * k - 1}  why=ok"
            for k in range(1, 601)
        )
        p_mt600 = K.flatten(K.parse_wcy(multi_tag_doc))
        t0_mt600 = time.perf_counter()
        vc_mt600 = K.valid_closure_line_nums(p_mt600, iso_bounds={})
        dt_mt600 = time.perf_counter() - t0_mt600
        self.assertEqual(len(vc_mt600), 600)
        self.assertLess(dt_mt600, 2.0, f"multi-tag valid_closure_line_nums took {dt_mt600:.4f}s")

        single_tag_lines: list[str] = [". x=v0  from=lab", ": resolve x  was=U  now=T  from=1  why=ok"]
        for k_st in range(1, 300):
            obs_ln = 2 * k_st + 1
            single_tag_lines.append(". x!=v1  from=1")
            single_tag_lines.append(f": resolve x  was=C  now=T  from={obs_ln}  why=ok")
        single_tag_doc = "\n".join(single_tag_lines)
        p_st600 = K.flatten(K.parse_wcy(single_tag_doc))
        t0_st600 = time.perf_counter()
        vc_st600 = K.valid_closure_line_nums(p_st600, iso_bounds={})
        dt_st600 = time.perf_counter() - t0_st600
        self.assertEqual(len(vc_st600), 300)
        self.assertLess(dt_st600, 2.0, f"single-tag valid_closure_line_nums took {dt_st600:.4f}s")

        rng_vc = random.Random(20261204)
        from wcy_merge import UNK as _M_UNK, atom_for_rail as _m_afr, merge as _m_join
        for _trial_vc in range(30):
            t_lns: list[str] = []
            for idx_r in range(1, 35):
                tg_r = rng_vc.choice(("a", "b", "c"))
                lv_r = rng_vc.choice((1, 2))
                if idx_r == 1 or rng_vc.random() < 0.62:
                    op_r = rng_vc.choice(("=v", "!=v", "=v^C"))
                    t_lns.append(f". {tg_r}{op_r}  lvl={lv_r}  from=lab")
                else:
                    k_ref = rng_vc.randint(1, min(3, idx_r - 1))
                    refs_r = sorted(rng_vc.sample(range(1, idx_r), k_ref))
                    was_r = rng_vc.choice(("U", "C"))
                    now_r = rng_vc.choice(("T", "F"))
                    t_lns.append(
                        f": resolve {tg_r}  was={was_r}  now={now_r}  lvl={lv_r}  from={','.join(map(str, refs_r))}  why=ok"
                    )
            r_doc = "\n".join(t_lns)
            p_rd = K.flatten(K.parse_wcy(r_doc))
            got_vc = K.valid_closure_line_nums(p_rd, iso_bounds={})
            brute_vc: set[int] = set()
            for ln_b in p_rd:
                if ln_b.kind != "resolve":
                    continue
                tgt_b = ln_b.record.target
                was_b = (ln_b.record.was or "").upper()
                excl_b = {r for r in ln_b.from_refs if 1 <= r < ln_b.line_num}
                ok_b = False
                for ex_set in (set(), excl_b):
                    jm_b: dict[str, Any] = {}
                    pm_b: dict[tuple[str, int], Any] = {}
                    for pr_b in p_rd:
                        if pr_b.line_num >= ln_b.line_num or pr_b.line_num in ex_set:
                            continue
                        if pr_b.kind == "resolve" and pr_b.line_num in brute_vc:
                            at_b = _m_afr((pr_b.record.now or "").upper())
                            jm_b[pr_b.record.target] = at_b
                            pm_b[(pr_b.record.target, pr_b.lvl)] = at_b
                        elif pr_b.kind == "normal":
                            for t_sl, r_sl in K._gate_rail_slots(pr_b):
                                inc_b = _m_afr(r_sl)
                                jm_b[t_sl] = _m_join(jm_b.get(t_sl, _M_UNK), inc_b)
                                pm_b[(t_sl, pr_b.lvl)] = _m_join(pm_b.get((t_sl, pr_b.lvl), _M_UNK), inc_b)
                    if was_b in (jm_b.get(tgt_b, _M_UNK).rail, pm_b.get((tgt_b, ln_b.lvl), _M_UNK).rail):
                        ok_b = True
                        break
                if ok_b:
                    brute_vc.add(ln_b.line_num)
            self.assertEqual(got_vc, brute_vc, r_doc)

        # (3) `strip_dual_annotation_slots(lines)` preserves valid closures across `state_before`, `replay_states`, `value_findings`,
        #     `provenance_findings`, and `is_valid_closure_record` while rejecting tampered primary-slot stripping:
        dual_strip_doc = ". aux=ok  note=m\n: ?q  hint=h\n: resolve q  was=U  now=T  from=2  why=ok\n. q=42\n: q=42  from=4"
        s_unstamped = K.strip_dual_annotation_slots(K.flatten(K.parse_wcy(dual_strip_doc)))
        s_stamped = K.strip_dual_annotation_slots(gates.parsed_lines(dual_strip_doc))
        for s_seq, kw_iso in ((s_unstamped, {"iso_bounds": {}}), (s_stamped, {}), (s_stamped, {"iso_bounds": {}})):
            self.assertEqual(gates.state_before(s_seq, 4, **kw_iso)[0].get("q"), "T")
            self.assertEqual(gates.replay_states(s_seq, **kw_iso)[2]["after"].get("q"), "T")
            self.assertTrue(K.is_valid_closure_record(s_seq[2], lines=s_seq, **kw_iso))
            self.assertEqual(K.valid_closure_line_nums(s_seq, **kw_iso), {3})
            self.assertTrue(gates.provenance_findings(s_seq, **kw_iso)[0]["ok"])
            self.assertTrue(gates.value_findings(s_seq, **kw_iso)[0]["ok"])
        for bad_dual_g6 in (
            ". aux=ok  note=none",
            ". aux=ok  why=none",
            ". aux=ok  was=none",
            ". aux=ok  now=none",
            ". aux=ok  tag=none",
        ):
            exp_bd_g6 = K.g6_problems(gates.parsed_lines(bad_dual_g6))
            self.assertTrue(exp_bd_g6, bad_dual_g6)
            orig_bd_pl = gates.parsed_lines(bad_dual_g6)
            strip_bd_pl = K.strip_dual_annotation_slots(orig_bd_pl)
            self.assertEqual(K.g6_problems(strip_bd_pl), exp_bd_g6)
            orig_bd_pl[0].slots.clear()
            orig_bd_pl[0].tags.clear()
            self.assertEqual(K.g6_problems(strip_bd_pl), exp_bd_g6)
            det_canon = K.canonical_evidence_line(strip_bd_pl[0], strict_raw=True)
            det_canon.slots.clear()
            self.assertEqual(K.g6_problems(strip_bd_pl), exp_bd_g6)
            self.assertEqual(K.g6_problems(K.strip_dual_annotation_slots(K.flatten(K.parse_wcy(bad_dual_g6)))), exp_bd_g6)
        tamp_prim = K.flatten(K.parse_wcy(". x=v^C  note=m\n: resolve x  was=U  now=T  from=lab  why=ok"))
        tamp_prim[0].slots = []
        tamp_prim[0].tags = {}
        self.assertFalse(K.is_valid_closure_record(tamp_prim[1], lines=tamp_prim, iso_bounds={}))
        self.assertEqual(gates.state_before(tamp_prim, 2, iso_bounds={})[0].get("x"), "C")

        # (4) Exact `type(v)` identity rejects `bool`-as-`int` (`from_refs=[True]`, `upto=True`, `exclude={True}`, `lvl=True`) and subclasses:
        for bool_doc in (". x=red\n: x=blue  from=1", ". x=42\n: x=42  from=1\n: resolve x  was=C  now=T  from=1  why=ok"):
            for p_b in (K.flatten(K.parse_wcy(bool_doc)), gates.parsed_lines(bool_doc)):
                p_b[1].from_refs = [True]  # type: ignore[list-item]
                self.assertRaises(ValueError, gates.provenance_findings, p_b, iso_bounds={})
                self.assertRaises(ValueError, gates.value_findings, p_b, iso_bounds={})
                self.assertRaises(ValueError, gates.state_before, p_b, 2, iso_bounds={})
                self.assertRaises(ValueError, gates.replay_states, p_b, iso_bounds={})
                self.assertRaises(ValueError, K.valid_closure_line_nums, p_b, iso_bounds={})
                self.assertRaises(ValueError, K.is_valid_closure_record, p_b[-1], lines=p_b, iso_bounds={})
        p_clean_b = K.flatten(K.parse_wcy(". x=red\n: x=blue  from=1"))
        self.assertRaises(ValueError, gates.state_before, p_clean_b, True, iso_bounds={})
        self.assertRaises(ValueError, gates.state_before, p_clean_b, 2, exclude={True}, iso_bounds={})
        self.assertRaises(ValueError, K.is_valid_closure_record, p_clean_b[0], check_prior_state=False, sec_lo=True)
        self.assertRaises(ValueError, K.is_valid_closure_record, p_clean_b[0], check_prior_state=False, valid_line_nums={True})
        p_lvl_bool = K.flatten(K.parse_wcy(". x=red\n: x=blue  from=1"))
        p_lvl_bool[0].lvl = True  # type: ignore[assignment]
        self.assertRaises(ValueError, gates.provenance_findings, p_lvl_bool, iso_bounds={})

        # Round 69 regressions:
        # (1) `g6_problems` multiset-subtracts `canon_in.from_labels` on mutated `WCYLine`s so appending a valid label never double-counts `from=none`:
        p_fl_ok = K.flatten(K.parse_wcy(". x=ok  from=none"))
        p_fl_ok[0].from_labels.append("lab")
        self.assertEqual(len(K.g6_problems(p_fl_ok)), 1)
        p_fl_dup = K.flatten(K.parse_wcy(". x=ok  from=none"))
        p_fl_dup[0].from_labels.append("none")
        self.assertEqual(len(K.g6_problems(p_fl_dup)), 2)

        # (2) `gates._lines_containing` preserves verified `parsed_lines` document stamp context when `citing_line` is supplied with `iso_bounds=None`:
        pl_lc_ctx = gates.parsed_lines(". m=42\n: r=42  from=1")
        self.assertEqual(gates._lines_containing(pl_lc_ctx, "42", 2, citing_line=pl_lc_ctx[1]), [1])

        # (3) `gates._repair_provenance_once` evaluates `after_hits` against the rewritten `target` citations in a single pass:
        tr_rep_single = ": ?z  hint=http2\n: resolve z  was=U  now=T  from=1  why=http2\n. z=other  from=src\n: z=http2  from=1"
        rep_once_txt, rep_once_notes = gates._repair_provenance_once(tr_rep_single)
        self.assertTrue(rep_once_notes)
        self.assertEqual(gates.parsed_lines(rep_once_txt)[-1].from_refs, [2, 3])

        # (4) `is_valid_closure_record` validates `iso_bounds` exact `int` types identically on single-line stamped calls and `lines=` calls:
        m_iso_bool_doc = (
            "# --- source A ---\n. a=ok\n"
            "# --- source B ---\n: resolve x  was=U  now=T  from=lab  why=ok\n"
            "# --- merged ---\n. a=ok\n. x=v^T"
        )
        pl_mib = gates.parsed_lines(m_iso_bool_doc)
        self.assertRaises(ValueError, K.is_valid_closure_record, pl_mib[1], iso_bounds={True: (True, True), 2: (2, 2)})  # type: ignore[dict-item]
        self.assertRaises(ValueError, K.is_valid_closure_record, pl_mib[1], lines=pl_mib, iso_bounds={True: (True, True), 2: (2, 2)})  # type: ignore[dict-item]

        # (5) `normalize_cf_void_lines` normalizes indented `children` recursively and shares normalized child instances with flattened lists:
        nested_cf_raw = K.parse_wcy(". parent=ok\n  : ?q\u200b")
        nested_cf_flat = K.flatten(nested_cf_raw)
        norm_flat_cf = K.normalize_cf_void_lines(nested_cf_flat)
        self.assertEqual(norm_flat_cf[1].void_tags, ["q"])
        self.assertIs(norm_flat_cf[0].children[0], norm_flat_cf[1])
        self.assertEqual(norm_flat_cf[0].children[0].void_tags, ["q"])
        norm_tree_cf = K.normalize_cf_void_lines(K.parse_wcy(". parent=ok\n  : ?q\u200b"))
        self.assertEqual(norm_tree_cf[0].children[0].void_tags, ["q"])

        # #186-1 regressions: tree & flat stamped `.children` preservation, stripping, idempotency, Cf-normalization, stamp isolation, and cycle guard:
        tree_186 = K.parse_wcy(". parent=ok\n  . child=ok  note=m\n  . badchild=ok  note=none")
        canon_t_186 = K.canonical_evidence_line(tree_186[0], strict_raw=True)
        self.assertEqual(len(canon_t_186.children), 2)
        self.assertEqual(canon_t_186.children[0].tags.get("note"), "m")
        self.assertEqual(canon_t_186.children[1].tags.get("note"), "none")
        st_tree_186 = K.strip_dual_annotation_slots(tree_186)
        self.assertEqual(len(st_tree_186), 1)
        self.assertEqual(len(st_tree_186[0].children), 2)
        self.assertNotIn("note", st_tree_186[0].children[0].tags)
        self.assertNotIn("note", st_tree_186[0].children[1].tags)
        st_tree_186_idem = K.strip_dual_annotation_slots(st_tree_186)
        self.assertEqual(len(st_tree_186_idem[0].children), 2)
        self.assertNotIn("note", st_tree_186_idem[0].children[0].tags)
        self.assertNotIn("note", st_tree_186_idem[0].children[1].tags)
        # Parent whose children had dual annotations stripped must NOT be falsely marked _raw_intact:
        self.assertEqual(
            K.canonical_evidence_line(st_tree_186[0], strict_raw=True).children[1].tags.get("note"),
            "none",
        )
        self.assertEqual(len(K.g6_problems(K.flatten(st_tree_186))), 1)

        grand_tree_186 = K.parse_wcy(". p=ok\n  . c=ok  no\u200bte=m\n    : ?q\u200b")
        st_grand_186 = K.strip_dual_annotation_slots(grand_tree_186)
        self.assertEqual(len(st_grand_186[0].children), 1)
        self.assertNotIn("note", st_grand_186[0].children[0].tags)
        self.assertEqual(len(st_grand_186[0].children[0].children), 1)
        self.assertEqual(st_grand_186[0].children[0].children[0].void_tags, ["q"])

        bad_child_raw = K.parse_wcy(". p=ok\n  . c=ok")
        bad_child_raw[0].children[0].raw = ""
        self.assertRaises(ValueError, K.canonical_evidence_line, bad_child_raw[0], True)
        self.assertRaises(ValueError, K.strip_dual_annotation_slots, bad_child_raw)

        cyc_line = K.parse_wcy(". self=ok")[0]
        cyc_line.children.append(cyc_line)
        self.assertRaises(ValueError, K.canonical_evidence_line, cyc_line, True)
        self.assertRaises(ValueError, K.strip_dual_annotation_slots, [cyc_line])

        pl_186 = gates.parsed_lines(". parent=ok\n  . child=ok  note=m\n  . badchild=ok  note=none")
        st_flat_186 = K.strip_dual_annotation_slots(pl_186)
        self.assertIs(st_flat_186[0].children[0], st_flat_186[1])
        self.assertIs(st_flat_186[0].children[1], st_flat_186[2])
        self.assertNotIn("note", st_flat_186[1].tags)
        self.assertNotIn("note", st_flat_186[2].tags)
        self.assertNotIn("note", st_flat_186[0].children[0].tags)
        self.assertNotIn("note", st_flat_186[0].children[1].tags)
        self.assertEqual(K.g6_problems(st_flat_186), K.g6_problems(pl_186))
        self.assertEqual(len(K.g6_problems(st_flat_186)), 1)
        self.assertEqual(len(K.g6_problems(st_flat_186[0].children)), 1)
        st_flat_186_idem = K.strip_dual_annotation_slots(st_flat_186)
        self.assertIs(st_flat_186_idem[0].children[0], st_flat_186_idem[1])
        self.assertIs(st_flat_186_idem[0].children[1], st_flat_186_idem[2])
        self.assertEqual(K.g6_problems(st_flat_186_idem), K.g6_problems(pl_186))
        pl_186[2].slots.clear()
        self.assertEqual(len(K.g6_problems(st_flat_186)), 1)
        self.assertEqual(K.canonical_evidence_line(st_flat_186[0], strict_raw=True).children[1].tags.get("note"), "none")

        # #186-2 regressions: `g6_problems` raw-mismatch slot multiset matching & record target checks:
        p_ins_186 = K.parse_wcy(". a=none  b=ok")
        p_ins_186[0].slots.insert(0, K.WCYSlot(key="z", value="ok", is_void=False, position=0, rail="T"))
        self.assertEqual(len(K.g6_problems(p_ins_186)), 1)

        p_ow_186 = K.parse_wcy(". a=none  b=ok")
        p_ow_186[0].slots[0] = K.WCYSlot(key="c", value="null", is_void=False, position=0, rail="T")
        probs_ow = K.g6_problems(p_ow_186)
        self.assertEqual(len(probs_ow), 2)
        self.assertTrue(any("a='none'" in m for m in probs_ow))
        self.assertTrue(any("c='null'" in m for m in probs_ow))

        p_dup_186 = K.parse_wcy(". a=none  b=ok")
        p_dup_186[0].slots.append(K.WCYSlot(key="a", value="none", is_void=False, position=2, rail="T"))
        self.assertEqual(len(K.g6_problems(p_dup_186)), 2)

        p_cf_ins = K.parse_wcy(". a=no\u200bne  b=ok")
        p_cf_ins[0].slots.insert(0, K.WCYSlot(key="z", value="ok", is_void=False, position=0, rail="T"))
        self.assertEqual(len(K.g6_problems(p_cf_ins)), 1)

        p_cf_void_ins = K.parse_wcy(": ?no\u200bne")
        p_cf_void_ins[0].slots.insert(0, K.WCYSlot(key="z", value="ok", is_void=False, position=0, rail="T"))
        self.assertEqual(len(K.g6_problems(p_cf_void_ins)), 1)

        p_cf_empty_add = K.parse_wcy(". a=ok")
        p_cf_empty_add[0].slots.append(K.WCYSlot(key="b", value="\u200b", is_void=False, position=1, rail="T"))
        self.assertEqual(len(K.g6_problems(p_cf_empty_add)), 1)

        p_phase_186 = K.parse_wcy(". none")
        p_phase_186[0].phase = ">"
        self.assertEqual(len(K.g6_problems(p_phase_186)), 1)

        p_rec_ow = K.parse_wcy(": resolve delete  was=U  now=T  from=1  why=ok")
        p_rec_ow[0].slots = [p_rec_ow[0].slots[0]]
        p_rec_ow[0].record = K.WCYRecord(kind="resolve", target="remove", was="U", now="T", why="ok", note=None)
        self.assertEqual(len(K.g6_problems(p_rec_ow)), 2)

        p_rec_same = K.parse_wcy(": resolve delete  was=U  now=T  from=1  why=ok")
        p_rec_same[0].slots = []
        self.assertEqual(len(K.g6_problems(p_rec_same)), 1)

        p_rec_mut_cf = K.parse_wcy(": resolve x  was=U  now=T  from=1  why=ok")
        p_rec_mut_cf[0].slots = []
        p_rec_mut_cf[0].record = K.WCYRecord(kind="resolve", target="de\u200blete", was="U", now="T", why="ok", note=None)
        self.assertEqual(len(K.g6_problems(p_rec_mut_cf)), 1)

        # Round-69 verifier follow-up regressions (record.target with slots kept, type validation, descendant stamp tampering, ^Cf & quoted first pos):
        p_rec_keep_res = K.parse_wcy(": resolve ok_tgt  was=U  now=T  from=ok")
        p_rec_keep_res[0].record = K.WCYRecord(kind="resolve", target="delete", was="U", now="T", why=None, note=None)
        self.assertEqual(len(K.g6_problems(p_rec_keep_res)), 1)

        p_rec_keep_tag = K.parse_wcy(": resolve tag=ok_tgt  was=U  now=T  from=ok")
        p_rec_keep_tag[0].record = K.WCYRecord(kind="resolve", target="delete", was="U", now="T", why=None, note=None)
        self.assertEqual(len(K.g6_problems(p_rec_keep_tag)), 1)

        p_rec_keep_obs = K.parse_wcy("! obstruction ok_tgt")
        p_rec_keep_obs[0].record = K.WCYRecord(kind="obstruction", target="delete", was=None, now=None, why=None, note=None)
        self.assertEqual(len(K.g6_problems(p_rec_keep_obs)), 1)

        p_rec_keep_diff = K.parse_wcy(": resolve delete  was=U  now=T  from=ok")
        p_rec_keep_diff[0].record = K.WCYRecord(kind="resolve", target="remove", was="U", now="T", why=None, note=None)
        self.assertEqual(len(K.g6_problems(p_rec_keep_diff)), 2)

        p_rec_consistent = K.parse_wcy(": resolve ok_tgt  was=U  now=T  from=ok")
        p_rec_consistent[0].slots[1] = K.WCYSlot(key=None, value="delete", is_void=False, position=1, rail="T")
        p_rec_consistent[0].record = K.WCYRecord(kind="resolve", target="delete", was="U", now="T", why=None, note=None)
        self.assertEqual(len(K.g6_problems(p_rec_consistent)), 1)

        p_bad_rec = K.parse_wcy(". x=1")
        p_bad_rec[0].record = "not_a_record"  # type: ignore[assignment]
        self.assertRaises(ValueError, K.g6_problems, p_bad_rec)
        p_bad_ch = gates.parsed_lines(". x=1\n")
        p_bad_ch[0].children = ["not_a_wcyline"]  # type: ignore[list-item]
        self.assertRaises(ValueError, K.canonical_evidence_line, p_bad_ch[0], True)

        pl_ch_stamp = gates.parsed_lines(". obs^C\n  . sub=1  note=foo\n: resolve obs  was=C  now=T  from=1  why=ok")
        pl_ch_stamp[1]._parsed_doc_stamp = "bogus"
        self.assertRaises(ValueError, K.canonical_evidence_line, pl_ch_stamp[0], True)
        self.assertRaises(ValueError, K.g6_problems, [pl_ch_stamp[0], pl_ch_stamp[2]])

        p_cf_rail_shift = K.parse_wcy(". a=none^\u200bF")
        p_cf_rail_shift[0].slots.insert(0, K.WCYSlot(key="z", value="ok", is_void=False, position=0, rail="T"))
        self.assertEqual(len(K.g6_problems(p_cf_rail_shift)), 1)

        p_quoted_schema = K.parse_wcy('~ "schema" none')
        p_quoted_schema[0].slots.append(K.WCYSlot(key="z", value="ok", is_void=False, position=2, rail="T"))
        self.assertEqual(K.g6_problems(p_quoted_schema), [])

        causal_ungrounded_meas_doc = (
            ". permit=revoked  from=src\n"
            ". shipment=planned  from=src\n"
            ". weight=42  from=src\n"
            ": shipment=blocked  weight=42  from=1,2"
        )
        rep_cum, notes_cum = gates.repair_provenance(causal_ungrounded_meas_doc)
        self.assertTrue(notes_cum)
        self.assertEqual(gates.parsed_lines(rep_cum)[-1].from_refs, [1, 2, 3])
        self.assertTrue(gates.run_gates(rep_cum, "meta")["all_pass"], rep_cum)

        # Identifier numeric suffix (`SKU42`) is rejected on left boundary while unit suffix (`32GB`) passes:
        sku_decoy_doc = ". measured=42  from=src\n. serial=SKU42  from=src\n: result=42  from=2"
        self.assertFalse(gates.g9_provenance(sku_decoy_doc, "meta")[0])
        vf_sku = gates.value_findings(gates.parsed_lines(sku_decoy_doc))
        self.assertEqual(len(vf_sku), 1)
        self.assertFalse(vf_sku[0]["ok"])
        self.assertEqual(vf_sku[0]["unique"], {"42": 1})
        rep_sku, notes_sku = gates.repair_provenance(sku_decoy_doc)
        self.assertTrue(notes_sku)
        self.assertEqual(rep_sku.splitlines()[-1], ": result=42  from=1")
        self.assertTrue(gates.run_gates(rep_sku, "meta")["all_pass"], rep_sku)
        self.assertTrue(gates.run_gates(". mem=32GB  from=src\n: result=32  from=1", "meta")["all_pass"])
        rep_off1, _ = gates.repair_provenance(". measured=42  from=src\n. ctrl=ok  from=src\n: result=42  from=2")
        self.assertEqual(rep_off1.splitlines()[-1], ": result=42  from=1")

        # G8 docstring accurately specifies per-tag coarsest-level `state(tag)` agreement:
        if gates.__doc__ is not None:
            self.assertNotIn("atom-for-atom", gates.__doc__)
            self.assertIn("per-tag coarsest-level state(tag)", " ".join(gates.__doc__.split()))

        # Hostile metaclass raising on `__name__` and hostile `__class__` property still produce typed `KernelError(E_BAD_OP)` with `op_index`:
        class HostileNameMeta(type):
            @property
            def __name__(cls):
                raise ValueError("hostile __name__")

        class HostileNameStr(str, metaclass=HostileNameMeta):
            pass

        class HostileClassObj:
            @property
            def __class__(self):
                raise ValueError("hostile __class__")

        s_hn = K.Session()
        s_hn.apply({"op": "observe", "tag": "x", "value": "ok", "source": "lab"})
        bad_hn = HostileNameStr("payload")
        bad_hc = HostileClassObj()
        for bad_top_obj in (bad_hn, bad_hc):
            with self.assertRaises(K.KernelError) as cm_hn_top:
                s_hn.apply(bad_top_obj)
            self.assertEqual(cm_hn_top.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_hn_top.exception.op_index, 1)
        for bad_hn_op in (
            {"op": "observe", "tag": "y", "value": bad_hn, "source": "lab"},
            {"op": "observe", "tag": "y", "value": "ok", "source": bad_hn},
            {"op": "observe", "tag": "y", "value": bad_hc, "source": "lab"},
            {"op": "observe", "tag": "y", "value": "ok", "source": bad_hc},
        ):
            self.assert_atomic_rejection(s_hn, bad_hn_op, K.E_BAD_OP)
        for bad_frz_obj in (bad_hn, bad_hc):
            with self.assertRaises(K.KernelError) as cm_hn_frz:
                K._freeze_value([bad_frz_obj], op_index=3)
            self.assertEqual(cm_hn_frz.exception.code, K.E_BAD_OP)
            self.assertEqual(cm_hn_frz.exception.op_index, 3)

        # Fullwidth/non-ASCII digits rejected in restored op anchors (`#o1２`) and merge `lvl=`/`conf=`/`conf_range=`:
        s_fw = K.Session()
        s_fw.apply({"op": "observe", "tag": "x", "value": "1", "source": "lab"})
        st_fw = s_fw.__getstate__()
        st_fw["_ops"] = (K._Emitted(kind="observe", anchor="#o1２", fields={"tag": "x", "value": "1", "rail": "T", "source": "lab", "evidence": ()}),)
        s_fw_r = K.Session.__new__(K.Session)
        with self.assertRaises(K.KernelError) as cm_fw:
            s_fw_r.__setstate__(st_fw)
        self.assertEqual(cm_fw.exception.code, K.E_BAD_ANCHOR)
        for bad_fw_m in (". x=1  lvl=1２  from=sa", ". x=1  conf=0.５  from=sa", ": ?x  conf_range=0.１..0.9"):
            self.assert_atomic_rejection(
                K.Session(kind="b1"),
                {"op": "merge", "doc_a": bad_fw_m, "doc_b": ". y=1  from=sb"},
                K.E_BAD_OP,
            )

        # 3. `~ schema name=<name>` and `~ schema+ name=<name>` inherit `schema_name` across `merge` and `__setstate__`:
        for hdr_kw in ("~ schema name=lab_v2  fields=x  lvl=1", "~ schema+ name=lab_v2  fields=x  lvl=1"):
            s_kw = K.Session()
            s_kw.apply({"op": "merge", "doc_a": f"{hdr_kw}\n. x=1  from=src_a", "doc_b": ". y=1  from=src_b"})
            self.assertEqual(s_kw.schema_name, "lab_v2")
            st_no_sn = s_kw.__getstate__()
            del st_no_sn["schema_name"]
            s_kw_rest = K.Session.__new__(K.Session)
            s_kw_rest.__setstate__(st_no_sn)
            self.assertEqual(s_kw_rest.schema_name, "lab_v2")
            s_kw.apply({"op": "schema_extend", "fields": ["x", "z"]})
            s_kw.close()
            self.assertIn("~ schema lab_v2  fields=x,z  lvl=1", s_kw.render())
            self.assertTrue(doc_passes(s_kw)[0])
        s_conf_nm = K.Session()
        self.assert_atomic_rejection(
            s_conf_nm,
            {"op": "merge", "doc_a": "~ schema a_nm  name=b_nm  fields=x  lvl=1\n. x=1", "doc_b": ". y=1"},
            K.E_BAD_OP,
        )

        # 4. `gates._value_tokens` docstring accurately reflects `>= 2`-char length/stopword filtering and line-level `value_findings` semantics:
        if gates._value_tokens.__doc__ is not None:
            norm_vt_doc = " ".join(gates._value_tokens.__doc__.split())
            self.assertIn("checked at line level by `value_findings`", norm_vt_doc)
            self.assertIn('len(tk.lstrip("-")) >= 2', norm_vt_doc)
        self.assertEqual(gates._value_tokens(gates.parsed_lines(": r=10..-5  from=1")[0]), {"10"})
        line_lvl_rng_doc = ". a=10  from=src\n. b=77  from=src\n: r=10..20  aux=77  from=2"
        self.assertTrue(gates.g9_provenance(line_lvl_rng_doc, "meta")[0])

    def test_property_accepted_sessions_pass_all_gates(self):
        tags_pool = ["alpha", "beta", "gamma", "delta", "why", "was", "note"]
        bad_vals = ["none", "NULL", "   ", "\u200b", "a^F", "a^T", 'unclosed"q', 10**5000, ["list"]]
        total_accepted_ops = 0
        accepted_by_kind: dict[str, int] = {k: 0 for k in K.OPS}
        for seed in range(300):
            rng = random.Random(10_000 + seed)
            s = K.Session()
            anchors: list[str] = []
            if seed % 4 == 0:
                doc_a_p = (
                    "~ schema prop_doc  fields=alpha,zeta  lvl=1\n"
                    f". alpha=va_{seed}  from=src_a\n: ?q_pre  hint=h\n: resolve q_pre  was=U  now=T  from=2  why=ok\n. zeta=vz_{seed}  from=src_a"
                    if seed % 8 == 0
                    else f". alpha=va_{seed}  from=src_a\n. zeta=vz_{seed}  from=src_a"
                )
                m1 = s.apply({
                    "op": "merge",
                    "doc_a": doc_a_p,
                    "doc_b": ". alpha=vb  from=src_b\n. zeta!=vz_neg  from=src_b",
                })
                anchors.append(m1)
                anchors.append(s.apply({"op": "observe", "tag": "aux", "value": 0, "source": "ward"}))
            n_steps = rng.randint(4, 10)
            cur_fields: list[str] = list(s._schema_fields)
            for step_i in range(n_steps):
                # Distinct non-digit step tokens keep semantic value_findings (§14.4) orthogonal to kernel checks
                step_vals = [0, False, True, f"val_{chr(97 + step_i)}", f'"lit_{chr(97 + step_i)}^C"']
                # Interleave adversarial invalid ops and verify atomic KernelError-only rejection
                if rng.random() < 0.35:
                    adv = rng.choice([
                        {"op": "observe", "tag": rng.choice(["alpha", "?bad", "from"]), "value": rng.choice(bad_vals), "source": "lab"},
                        {"op": "schema_extend", "name": rng.choice(["?ghost", "doc^C", "#x", "delete"]), "fields": cur_fields + ["z"]},
                        {"op": "act", "verb": rng.choice(["delete", '"none"', "step^F"]), "params": {"p": 0}},
                        {"op": "observe", "tag": "alpha", "value": "1", "source": rng.choice(["-1", "1.5", "none", "²"])},
                        {"op": "query", "tag": "alpha", "conf_range": [0.9, 0.1]},
                    ])
                    snap = snapshot_session_state(s)
                    with self.assertRaises(K.KernelError):
                        s.apply(adv)
                    self.assertEqual(snapshot_session_state(s), snap)
                choice = rng.choice(["observe", "infer", "act", "query", "retract", "schema_extend"])
                t = rng.choice(tags_pool)
                lvl = rng.choice([1, 1, 2])
                try:
                    if choice == "schema_extend":
                        extra = rng.choice(tags_pool)
                        cur_fields = list(dict.fromkeys(cur_fields + [extra]))
                        a_id = s.apply({
                            "op": "schema_extend",
                            "name": "prop_doc",
                            "fields": cur_fields,
                            "refused": "old_col" if rng.random() < 0.3 else None,
                        })
                    elif choice == "infer" and anchors:
                        a_id = s.apply({
                            "op": "infer",
                            "tag": t,
                            "value": f"inf_{chr(97 + step_i)}",
                            "rail_hint": rng.choice([None, "T", "F", "C"]),
                            "evidence": [rng.choice(anchors)],
                            "conf": rng.choice([None, 0, 0.0, 0.75, 1.0]),
                            "lvl": lvl,
                        })
                    elif choice == "act":
                        # Exercise both colliding tag keys (alpha/beta) and distinct param keys on both meta and b1
                        a_id = s.apply({
                            "op": "act",
                            "verb": rng.choice(["step", "check_panel", "alpha"]),
                            "params": None if rng.random() < 0.3 else {rng.choice(["p0", "alpha", "beta"]): 0, "p1": False},
                            "reason": rng.choice([None, f"chk_{chr(97 + step_i)}", 0, False]),
                        })
                    elif choice == "query":
                        a_id = s.apply({
                            "op": "query",
                            "tag": t,
                            "hint": rng.choice([None, f"h_{step_i}", False, 0]),
                            "conf_range": rng.choice([None, [0, 1], [0.2, 0.8]]),
                        })
                    elif choice == "retract":
                        a_id = s.apply({
                            "op": "retract",
                            "tag": t,
                            "value": f"stale_{step_i}",
                            "source": "lab",
                            "lvl": lvl,
                        })
                    else:
                        a_id = s.apply({
                            "op": "observe",
                            "tag": t,
                            "value": rng.choice(step_vals),
                            "rail_hint": rng.choice([None, "T", "F", "C"]),
                            "source": "sensor",
                            "lvl": lvl,
                        })
                    anchors.append(a_id)
                except K.KernelError:
                    pass
            if not anchors:
                anchors.append(s.apply({"op": "observe", "tag": "alpha", "value": "init_val", "source": "sensor"}))
            # Discharge all open conflict and void obligations via open_obligations()
            obs = s.open_obligations()
            for idx_c, ctag in enumerate(list(obs["open_con"])):
                ev = [rng.choice(anchors)]
                if s.state(ctag) in ("C", "U"):
                    anchors.append(s.apply({"op": "resolve", "tag": ctag, "to": rng.choice(["T", "F"]), "evidence": ev, "why": f"settled_{chr(97 + idx_c)}", "lvl": rng.choice([1, 2])}))
                else:
                    anchors.append(s.apply({"op": "obstruct", "tag": ctag, "evidence": ev, "note": f"def_{idx_c}"}))
            obs = s.open_obligations()
            for idx_v, vtag in enumerate(list(obs["open_void"])):
                ev = [rng.choice(anchors)]
                if rng.random() < 0.5 and s.state(vtag) in ("C", "U"):
                    anchors.append(s.apply({"op": "resolve", "tag": vtag, "to": rng.choice(["T", "F"]), "evidence": ev, "why": f"ans_{idx_v}"}))
                else:
                    anchors.append(s.apply({"op": "obstruct", "tag": vtag, "evidence": ev, "note": f"off_{idx_v}"}))
            self.assertGreaterEqual(len(s.ops), 1)
            total_accepted_ops += len(s.ops)
            for e_op in s.ops:
                accepted_by_kind[e_op.kind] += 1
            s.close()
            ok, failed = doc_passes(s)
            self.assertTrue(ok, f"seed={seed} failed={failed}\n{s.render()}")
            # Peer-merge round-trip on non-merge sessions: every closed non-merge render merges cleanly with a peer document
            if s.kind == "meta" and seed % 5 == 0:
                sm_rt = K.Session(kind="b1")
                mrt = sm_rt.apply({"op": "merge", "doc_a": s.render(), "doc_b": ". peer_ok=true  from=peer"})
                for ctag_m in list(sm_rt.open_obligations()["open_con"]):
                    if sm_rt.state(ctag_m) in ("C", "U"):
                        sm_rt.apply({"op": "resolve", "tag": ctag_m, "to": "T", "evidence": [mrt], "why": "merged_ok"})
                    else:
                        sm_rt.apply({"op": "obstruct", "tag": ctag_m, "evidence": [mrt], "note": "merged_obs"})
                for vtag_m in list(sm_rt.open_obligations()["open_void"]):
                    sm_rt.apply({"op": "obstruct", "tag": vtag_m, "evidence": [mrt], "note": "merged_void"})
                sm_rt.close()
                ok_rt, failed_rt = doc_passes(sm_rt)
                self.assertTrue(ok_rt, f"peer-merge seed={seed} failed={failed_rt}\n{sm_rt.render()}")
        self.assertGreaterEqual(total_accepted_ops, 1200)
        for k_op, cnt_op in accepted_by_kind.items():
            self.assertGreaterEqual(cnt_op, 20, f"op kind {k_op} under-sampled ({cnt_op})")


if __name__ == "__main__":
    unittest.main(verbosity=2)
