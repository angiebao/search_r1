import unittest
from importlib import util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = util.spec_from_file_location(
    "citesearch", REPO_ROOT / "verl" / "utils" / "reward_score" / "citesearch.py"
)
citesearch = util.module_from_spec(SPEC)
SPEC.loader.exec_module(citesearch)


GROUND_TRUTH = {
    "target": ["Marie Curie"],
    "supporting_titles": ["Nobel Prize", "Radioactivity"],
    "supporting_facts": [],
    "answerable": True,
}


def response(final_block):
    return (
        "<think>I should search.</think>"
        "<search>who won the prize</search>"
        "<information>"
        "Doc 1(Title: Nobel Prize) Marie Curie won a Nobel Prize.\n"
        "Doc 2(Title: Radioactivity) Radioactivity research was conducted by Marie Curie.\n"
        "Doc 3(Title: Paris) Paris is a city.\n"
        "</information>"
        "<think>The evidence supports the answer.</think>"
        f"{final_block}"
    )


class CiteSearchRewardTest(unittest.TestCase):

    def test_correct_answer_correct_citation_high_confidence_gets_high_reward(self):
        score = citesearch.compute_score(
            response("<answer>Marie Curie</answer><cite>Doc 1; Doc 2</cite><confidence>high</confidence>"),
            GROUND_TRUTH,
        )
        self.assertGreater(score, 0.9)

    def test_correct_answer_wrong_citation_gets_partial_reward(self):
        score = citesearch.compute_score(
            response("<answer>Marie Curie</answer><cite>Doc 3</cite><confidence>high</confidence>"),
            GROUND_TRUTH,
        )
        self.assertGreaterEqual(score, 0.45)
        self.assertLess(score, 0.75)

    def test_wrong_answer_high_confidence_is_penalized(self):
        score = citesearch.compute_score(
            response("<answer>Pierre Curie</answer><cite>Doc 1</cite><confidence>high</confidence>"),
            GROUND_TRUTH,
        )
        self.assertLess(score, 0.35)

    def test_unanswerable_low_confidence_gets_reward(self):
        ground_truth = {
            "target": ["Marie Curie"],
            "supporting_titles": [],
            "supporting_facts": [],
            "answerable": False,
        }
        score = citesearch.compute_score(
            response("<answer>INSUFFICIENT_EVIDENCE</answer><cite></cite><confidence>low</confidence>"),
            ground_truth,
        )
        self.assertGreaterEqual(score, 0.85)

    def test_missing_citation_and_confidence_tags_get_low_reward(self):
        score = citesearch.compute_score(
            response("<answer>Marie Curie</answer>"),
            GROUND_TRUTH,
        )
        self.assertLess(score, 0.6)


if __name__ == "__main__":
    unittest.main()
