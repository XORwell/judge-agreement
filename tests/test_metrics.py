"""Fixtures with hand-computed expected values, so the tests check the maths
and not just that the code runs."""

import math

import pytest

from judge_agreement.metrics import (bootstrap_ci, cohen_kappa, fleiss_kappa,
                                     interpret, krippendorff_alpha,
                                     percent_agreement, scott_pi,
                                     weighted_kappa)


def two_by_two(both_yes, a_only, b_only, both_no):
    """Build two aligned rating lists from a 2x2 contingency table."""
    a = ["yes"] * (both_yes + a_only) + ["no"] * (b_only + both_no)
    b = ["yes"] * both_yes + ["no"] * a_only + ["yes"] * b_only + ["no"] * both_no
    return a, b


def test_cohen_kappa_textbook_table():
    # 20 both yes, 5 only A, 10 only B, 15 both no; n = 50
    # po = 35/50 = 0.70, pe = (25/50)(30/50) + (25/50)(20/50) = 0.50
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    a, b = two_by_two(20, 5, 10, 15)
    assert percent_agreement(a, b) == pytest.approx(0.70)
    assert cohen_kappa(a, b) == pytest.approx(0.40)


def test_percent_agreement_flatters_a_coin_flip():
    # Judge says pass every time, humans pass half the time: 50 percent
    # agreement, zero information.
    a = ["pass", "fail"] * 25
    b = ["pass"] * 50
    assert percent_agreement(a, b) == pytest.approx(0.5)
    assert cohen_kappa(a, b) == pytest.approx(0.0)


def test_perfect_and_degenerate():
    a = ["x", "y", "z", "x"]
    assert cohen_kappa(a, list(a)) == pytest.approx(1.0)
    assert percent_agreement(a, list(a)) == pytest.approx(1.0)
    # both raters used one label only: chance agreement is 1, kappa undefined,
    # reported as 1.0 for identical input
    assert cohen_kappa(["x"] * 5, ["x"] * 5) == pytest.approx(1.0)


def test_kappa_can_go_negative():
    a, b = two_by_two(0, 10, 10, 0)
    assert cohen_kappa(a, b) < 0


def test_weighted_kappa_quadratic_hand_computed():
    # categories 1..3, pairs (1,1) (2,2) (3,3) (1,2)
    # observed disagreement 0.0625, expected 0.3125, kappa = 1 - 0.2 = 0.8
    a = [1, 2, 3, 1]
    b = [1, 2, 3, 2]
    assert weighted_kappa(a, b, "quadratic") == pytest.approx(0.8)


def test_weighted_kappa_rewards_near_misses():
    near = ([1, 2, 3, 4, 5], [1, 2, 3, 4, 4])
    far = ([1, 2, 3, 4, 5], [1, 2, 3, 4, 1])
    assert weighted_kappa(*near) > weighted_kappa(*far)
    # nominal kappa cannot tell the two apart: one mismatch either way
    assert cohen_kappa(*near) == pytest.approx(cohen_kappa(*far))


def test_weighted_kappa_identical_is_one():
    a = [1, 1, 2, 3, 5]
    assert weighted_kappa(a, list(a), "linear") == pytest.approx(1.0)
    assert weighted_kappa(a, list(a), "quadratic") == pytest.approx(1.0)


def test_scott_pi_differs_from_cohen_on_skewed_marginals():
    # A passes 25 of 50, the judge passes 45 of 50
    a = ["pass"] * 25 + ["fail"] * 25
    b = ["pass"] * 45 + ["fail"] * 5
    assert scott_pi(a, b) != pytest.approx(cohen_kappa(a, b))


def test_krippendorff_alpha_hand_computed():
    # A = [a, a, b, b], B = [a, b, b, b]; one of four units disagrees.
    # n_pairable = 8, Do = 2/8 = 0.25, De = 30/56, alpha = 1 - 0.25/(30/56) = 8/15
    ratings = {"human": ["a", "a", "b", "b"], "judge": ["a", "b", "b", "b"]}
    assert krippendorff_alpha(ratings) == pytest.approx(8 / 15)


def test_krippendorff_alpha_is_near_zero_on_random_data():
    """The invariant that catches a wrong normalisation of observed disagreement:
    three labels drawn at random must land near zero, not near minus one."""
    import random
    rng = random.Random(1)
    a = [rng.choice("abc") for _ in range(400)]
    b = [rng.choice("abc") for _ in range(400)]
    assert abs(krippendorff_alpha({"a": a, "b": b})) < 0.1


def test_krippendorff_alpha_minus_one_on_systematic_disagreement():
    ratings = {"a": ["x", "y"] * 20, "b": ["y", "x"] * 20}
    assert krippendorff_alpha(ratings) == pytest.approx(-1.0, abs=0.05)


def test_krippendorff_alpha_tolerates_missing_ratings():
    # the judge rated everything, the human sampled four items
    ratings = {"human": ["a", None, "b", None, "b", "a"],
               "judge": ["a", "b", "b", "a", "b", "a"]}
    alpha = krippendorff_alpha(ratings)
    assert 0.0 <= alpha <= 1.0


def test_krippendorff_levels_order_matters_for_ordinal():
    ratings = {"human": [1, 2, 3, 4, 5], "judge": [1, 2, 3, 4, 1]}
    nominal = krippendorff_alpha(ratings, "nominal")
    interval = krippendorff_alpha(ratings, "interval")
    assert interval < nominal  # a four-step miss costs more than one label miss


def test_fleiss_kappa_hand_computed():
    # item 1: three x; item 2: two x, one y
    # p_bar = 2/3, pe = 0.8333^2 + 0.1667^2 = 0.72222, kappa = -0.2
    ratings = {"r1": ["x", "x"], "r2": ["x", "x"], "r3": ["x", "y"]}
    assert fleiss_kappa(ratings) == pytest.approx(-0.2)


def test_fleiss_kappa_perfect():
    ratings = {"r1": ["x", "y"], "r2": ["x", "y"], "r3": ["x", "y"]}
    assert fleiss_kappa(ratings) == pytest.approx(1.0)


def test_bootstrap_interval_brackets_the_estimate_and_is_reproducible():
    a, b = two_by_two(20, 5, 10, 15)
    point = cohen_kappa(a, b)
    lo, hi = bootstrap_ci(cohen_kappa, a, b, n=500, seed=7)
    assert lo <= point <= hi
    assert (lo, hi) == bootstrap_ci(cohen_kappa, a, b, n=500, seed=7)
    assert hi - lo > 0.05  # 50 items cannot pin kappa down


def test_bootstrap_interval_narrows_with_more_items():
    small_a, small_b = two_by_two(20, 5, 10, 15)
    big_a, big_b = two_by_two(200, 50, 100, 150)
    s_lo, s_hi = bootstrap_ci(cohen_kappa, small_a, small_b, n=400, seed=3)
    b_lo, b_hi = bootstrap_ci(cohen_kappa, big_a, big_b, n=400, seed=3)
    assert (b_hi - b_lo) < (s_hi - s_lo)


def test_interpret_labels():
    assert interpret(-0.1) == "worse than chance"
    assert interpret(0.13) == "slight"
    assert interpret(0.35) == "fair"
    assert interpret(0.55) == "moderate"
    assert interpret(0.65) == "substantial"
    assert interpret(0.95) == "almost perfect"


def test_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        krippendorff_alpha({"a": ["x"], "b": ["x", "y"]})


def test_no_overlap_is_an_error():
    with pytest.raises(ValueError):
        cohen_kappa([None, None], ["a", "b"])


def test_math_is_finite_on_random_input():
    import random
    rng = random.Random(1)
    a = [rng.choice("abc") for _ in range(200)]
    b = [rng.choice("abc") for _ in range(200)]
    for v in (cohen_kappa(a, b), scott_pi(a, b),
              krippendorff_alpha({"a": a, "b": b})):
        assert math.isfinite(v)
        assert -1.0 <= v <= 1.0
