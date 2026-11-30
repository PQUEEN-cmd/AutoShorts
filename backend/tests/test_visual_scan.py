from autoshorts.visual_scan import proposals, sampling_rate


def pick(samples, **kwargs):
    return proposals(samples, 100, min_s=10, max_s=30, limit=2, **kwargs)


def test_static_and_constant_motion_rejected():
    assert not pick([(i, 0.0) for i in range(30)])
    assert not pick([(i, 0.25) for i in range(30)])


def test_outlier_preserves_context_and_bounds():
    samples = [(i, 0.02) for i in range(100)]
    samples[50] = (50, 0.45)
    result = pick(samples)
    assert len(result) == 1
    assert result[0].start_s < 50 < result[0].end_s
    assert 10 <= result[0].end_s - result[0].start_s <= 30


def test_duplicate_speech_candidate_excluded():
    samples = [(i, 0.02) for i in range(100)]
    samples[50] = (50, 0.45)
    assert not pick(samples, occupied=[(40, 60)])


def test_word_boundary():
    samples = [(i, 0.02) for i in range(100)]
    samples[50] = (50, 0.45)
    result = pick(samples, words=[{"s": 40.0, "e": 42.0}])
    assert result[0].start_s <= 40


def test_profile_rates():
    assert sampling_rate("eco") < sampling_rate("balanced") < sampling_rate("maximum")
