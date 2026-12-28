"""CPU-only C2 dispatch protection; existing C1b dispatch remains unchanged."""
import unittest
from types import SimpleNamespace
from examples.psm_wma_robocasa_corrected_phase5 import _rank_planner, parser

class C2OptIn(unittest.TestCase):
    def test_parser_is_explicit(self):
        p=parser()
        defaults={action.dest:action.default for action in p._actions}
        self.assertIsNone(defaults["c2_spec"])
        self.assertIsNone(defaults["c2_plan"])
        self.assertFalse(defaults["c2_build_plan"])
        self.assertIsNone(defaults["c1b_workspace"])

    def test_separate_rank_dispatch(self):
        cat=SimpleNamespace(c2_planner=lambda rank:("C2",rank),c1_planner=lambda rank:("C1",rank))
        recipe=SimpleNamespace()
        args=SimpleNamespace(c2_spec="spec",c1b_run=None)
        self.assertEqual(_rank_planner(cat,args,recipe,rank=2),("C2",2))
        with self.assertRaises(ValueError):_rank_planner(cat,args,None,rank=2)
        args.c1b_run="formal"
        with self.assertRaises(ValueError):_rank_planner(cat,args,recipe,rank=2)
        args.c2_spec=None
        self.assertEqual(_rank_planner(cat,args,None,rank=1),("C1",1))
        with self.assertRaises(ValueError):_rank_planner(cat,args,recipe,rank=1)
if __name__=="__main__":unittest.main()
