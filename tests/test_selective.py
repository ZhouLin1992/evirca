import numpy as np

from evirca.selective import aurc, conformal_rank_sets, conformal_sets, sgr_threshold


def test_aurc_prefers_informative_confidence():
    rng = np.random.default_rng(0)
    correct = rng.random(400) < 0.8
    informative = correct + 0.3 * rng.random(400)
    assert aurc(informative, correct) < aurc(rng.random(400), correct)


def test_sgr_respects_target_risk():
    rng = np.random.default_rng(1)
    conf = rng.random(2000)
    correct = rng.random(2000) < conf
    th = sgr_threshold(conf, correct, target_risk=0.2, delta=0.1)
    acc = conf >= th
    assert acc.any()
    assert (~correct[acc]).mean() <= 0.2


def test_conformal_sets_cover_the_root():
    rng = np.random.default_rng(2)
    services = [f"s{i}" for i in range(8)]
    roots, scores = [], []
    for _ in range(300):
        r = services[rng.integers(8)]
        sc = {s: rng.normal() for s in services}
        sc[r] += 2.0
        roots.append(r)
        scores.append(sc)
    for fn in (conformal_sets, conformal_rank_sets):
        sets = fn(scores[:200], roots[:200], scores[200:], alpha=0.1)
        cover = np.mean([r in s for r, s in zip(roots[200:], sets)])
        assert cover >= 0.8
