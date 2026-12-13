from toolcall.analyze import ci


def test_ci_of_a_constant_difference_has_no_width():
    assert ci([0.5] * 20) == (0.5, 0.5, 0.5)


def test_ci_brackets_the_mean():
    diffs = [1, 0, 0, 1, -1, 0, 1, 1, 0, 0] * 5
    mean, lo, hi = ci(diffs)
    assert mean == sum(diffs) / len(diffs)
    assert lo < mean < hi
    assert -1 <= lo and hi <= 1


def test_ci_is_repeatable_and_seeded():
    diffs = [1, 0, -1, 0, 1, 1, 0, -1, 0, 1]
    assert ci(diffs) == ci(diffs)
    assert ci(diffs, seed=1) != ci(diffs, seed=2)


def test_ci_narrows_with_more_data():
    few = [1, 0] * 10
    many = [1, 0] * 200
    _, lo1, hi1 = ci(few)
    _, lo2, hi2 = ci(many)
    assert hi2 - lo2 < hi1 - lo1
