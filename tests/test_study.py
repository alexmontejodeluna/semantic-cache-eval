import numpy as np

from answercache.alarm import NEVER, WARMUP, his_kind, rings
from answercache.study import Resamples, Traffic, auc, compare


def rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    known = rng.random(n) < 0.3
    return [{"known": bool(k), "right": bool(k and rng.random() < 0.9), "cluster": int(i % 40)} for i, k in enumerate(known)]


def test_the_share_of_known_requests_is_the_one_asked_for():
    t = Traffic(rows(), 0.5)
    assert np.isclose(t.weight.sum(), 100) and np.isclose(t.weight[t.known].sum(), 50)
    saved, wrong = t.rates(np.ones(400, dtype=bool))
    assert np.isclose(saved, 100) and wrong > 50


def test_the_threshold_keeps_the_budget_and_no_lower_one_does():
    t = Traffic(rows())
    score = np.random.default_rng(3).random(400) + t.right
    limit = t.threshold(score, 1.0)
    assert t.rates(score >= limit)[1] <= 1.0
    lower = np.unique(score[score < limit])[-1]
    assert t.rates(score >= lower)[1] > 1.0


def test_equal_scores_go_in_or_stay_out_together():
    t = Traffic(rows())
    assert t.threshold(np.ones(400)) == float("inf")


def test_resampling_agrees_with_the_plain_rate():
    t = Traffic(rows())
    yes = np.random.default_rng(1).random(400) < 0.4
    saved, wrong = Resamples(t).rates(yes)
    assert abs(saved.mean() - t.rates(yes)[0]) < 1 and abs(wrong.mean() - t.rates(yes)[1]) < 1


def test_a_dearer_check_has_to_earn_its_place():
    cheap, same, better = np.full(1000, 20.0), np.linspace(18, 23, 1000), np.full(1000, 30.0)
    zero = np.zeros(1000)
    assert compare({"similarity": (cheap, zero), "judge 4B": (same, zero)})[0] == "similarity"
    assert compare({"similarity": (cheap, zero), "learned": (better, zero), "judge 4B": (same, zero)})[0] == "learned"


def test_auc():
    assert auc(np.array([3.0, 2.0, 1.0, 1.0]), np.array([True, True, False, False])) == 1.0


def test_the_alarm_rings_when_an_answer_comes_back_with_other_scores():
    n = WARMUP + 50
    scores, answers = np.arange(2 * n, dtype=np.float32).reshape(n, 2), np.arange(2 * n, dtype=np.float32).reshape(n, 2)
    refused = np.zeros(n, dtype=bool)
    assert rings(scores, answers, refused) == NEVER
    answers[WARMUP + 9] = answers[3]
    assert rings(scores, answers, refused) == 10
    scores[WARMUP + 9] = scores[3]  # the same question again: nothing to say
    assert rings(scores, answers, refused) == NEVER


def test_his_kinds():
    assert [his_kind(q) for q in ("¿Dónde está?", "¿En qué año fue?", "¿En qué fecha fue?")] == ["place", "time", "other"]
