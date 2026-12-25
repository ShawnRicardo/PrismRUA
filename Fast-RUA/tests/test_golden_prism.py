import unittest
from dataclasses import replace

from fast_rua.trainer.advantages_prism import (
    PrismOptions,
    compile_stages,
    episode_scores,
    fill_token_advantages,
    goal_dependencies,
    group_advantages,
)


GOALS = [["in", "soup", "basket"], ["in", "sauce", "basket"]]


def turn(i, truth=(False, False), acquired=(False, False), **extra):
    return {"start": 2 * i, "end": 2 * i + 1, "goal_truth": list(truth), "acquired": list(acquired),
            "moved": [False, False], "steps": 1, "code_error": False, "physical_anomaly": False, **extra}


def trajectory(turns, **extra):
    return {"goals": GOALS, "turns": turns, "success": False, "called_finish": False, "truncated": False} | extra


def golden_group():
    query = [["find", "tomato sauce"]]
    sample = trajectory([
        turn(0) | {"steps": 0, "query_sig": [["look", "agentview"]]},
        turn(1, acquired=(True, False)),
        turn(2, acquired=(True, False)) | {"physical_anomaly": True},
        turn(3, truth=(True, False)),
        turn(4, truth=(True, False)) | {"steps": 0, "query_sig": query},
        turn(5, truth=(True, False)) | {"steps": 0, "query_sig": query},
        turn(6, truth=(True, False)) | {"steps": 0, "code_error": True},
        *(turn(i, truth=(True, False)) | {"physical_anomaly": True} for i in range(7, 10)),
    ])
    other = []
    for i in range(7):
        turns = [turn(0, acquired=(True, False)), turn(1, truth=(i < 5, False))]
        if i < 2:
            turns.append(turn(2, truth=(True, False), acquired=(False, True)))
        other.append(trajectory(turns))
    return [sample, *other]


class PrismTests(unittest.TestCase):
    def test_golden(self):
        directions, stage_signal, quality_signal = group_advantages(golden_group(), PrismOptions())
        self.assertTrue(stage_signal)
        self.assertFalse(quality_signal)
        expected = [0, 0, -0.05, 0.25, -1/12, -1/3, -0.15, -0.40, -0.40, -0.40]
        for (_, _, value), target in zip(directions[0], expected, strict=True):
            self.assertAlmostEqual(value, target)

    def test_official_success_overrides_missing_proxy(self):
        row = trajectory([turn(0, truth=(True, False))], success=True)
        row["goals"] = GOALS[:1]
        for key in ("goal_truth", "acquired", "moved"):
            row["turns"][0][key] = row["turns"][0][key][:1]
        self.assertEqual(compile_stages(row), ([True, True, True], [2]))

    def test_ordering(self):
        self.assertEqual(goal_dependencies([["close", "drawer"], ["in", "bowl", "drawer_inside"]]), [{1}, set()])
        self.assertEqual(goal_dependencies(GOALS), [set(), set()])

    def test_episode_margin_and_gate(self):
        fast = trajectory([turn(0)], success=True, called_finish=True)
        slow = trajectory(
            [turn(i) | {"code_error": i < 2, "physical_anomaly": i == 2} for i in range(5)], success=True
        )
        fail = trajectory([turn(0)])
        self.assertEqual(episode_scores([fast, slow, fail, fail], PrismOptions()), [1, 0.82, 0, 0])
        self.assertEqual(episode_scores([slow, fail, fail], PrismOptions()), [1, 0, 0])

    def test_truncation_is_failure_and_still_penalized(self):
        group = golden_group()
        group[0].update(success=True, truncated=True)
        dirs = group_advantages(group, PrismOptions())[0]
        self.assertEqual(dirs[0][6][-1], -0.15)
        self.assertAlmostEqual(dirs[0][-1][-1], -0.4)

    def test_stage_limits_repeat_and_loop(self):
        def ro(i, name, arg, count=1):
            return turn(i, steps=0, query_sig=[[name,arg]]*count)
        for sequence, expected in [
            ([ro(0,"find","a"), ro(1,"find","b"), ro(2,"find","c")], [-.125,-.125,-.5]),
            ([ro(0,"look","a",6),ro(1,"measure","b",7)], [-.125,-.5]),
            ([ro(0,"to_world","'agentview', (120,150)"),ro(1,"to_world","'agentview', (121,150)")],[-.125,-.5])]:
            pair=[trajectory(sequence),trajectory(sequence+[turn(3, acquired=(True,False))])]
            dirs=group_advantages(pair,PrismOptions())[0]
            self.assertEqual([v for _,_,v in dirs[0]],expected)
            self.assertEqual([v for _,_,v in dirs[1][:-1]],[.5 if v==-.125 else 0 for v in expected])
        a=trajectory([ro(0,"look","a"),turn(1,acquired=(True,False)),ro(2,"look","a")])
        b=trajectory([turn(0,acquired=(True,False)),turn(1,truth=(True,False))])
        self.assertEqual(group_advantages([a,b],PrismOptions())[0][0][2][-1],-.125)

    def test_token_center(self):
        import torch
        from fast_rua.trainer.trainer_prism import center_positive
        a=[torch.tensor([1.,1.,0.,-.15]),torch.tensor([-.5]),torch.tensor([-.7])]
        masks=[torch.tensor([1,1,0,1]),torch.tensor([1]),torch.tensor([1])]
        center_positive(a,masks,[0,1],[[("code_error",[(3,4)],-.15)],[]])
        torch.testing.assert_close(a[0],torch.tensor([.5,.5,0.,-.15]))
        torch.testing.assert_close(a[1],torch.tensor([-1.]))
        center_positive(a,masks,[2],[[]])
        torch.testing.assert_close(a[2],torch.tensor([-.7]))

    def test_error_span_mask_and_readonly_protection(self):
        import torch

        good = trajectory([turn(0, truth=(True, True))], success=True)
        good["turns"][0] |= {"start": 0, "end": 3, "error_start": 2, "code_error": True}
        read = trajectory([turn(0) | {"steps": 0, "query_sig": [["look", "agentview"]]}])
        directions, _, _ = group_advantages([good, read], PrismOptions())
        output = torch.zeros(4)
        fill_token_advantages(output, torch.tensor([1, 1, 1, 0]), good["turns"], directions[0])
        torch.testing.assert_close(output, torch.tensor([0., 0., -0.15, 0.]))
        self.assertAlmostEqual(directions[1][0][-1], -.125 - .2 * .91 / 2)
        with self.assertRaises(ValueError):
            fill_token_advantages(output, torch.ones(4, dtype=torch.int), good["turns"], directions[0])


if __name__ == "__main__":
    unittest.main()
