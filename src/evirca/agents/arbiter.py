"""Arbiter: fuses graph-level hypothesis scores with request-level origin votes and attaches verification."""
from __future__ import annotations

import collections
import math

from ..config import ArbiterConfig
from .verifier import VerifierAgent, request_origin_votes


class Arbiter:
    name = "arbiter"

    def __init__(self, config: ArbiterConfig | None = None):
        self.cfg = config or ArbiterConfig()

    def decide(self, hyps, ev=None, graph=None, verifier_state=None):
        """Rank candidate services. Returns ``(ranking, final_scores, witness_paths)``; hypothesis records are
        annotated with request-level votes and, for the top-K services, verification outcomes."""
        cfg = self.cfg
        if cfg.use_instance and ev is not None and graph is not None:
            votes, paths = request_origin_votes(ev, graph, tol=cfg.origin_tol)
        else:
            votes, paths = collections.Counter(), {}
        tot = sum(votes.values()) or 1.0
        final = {}
        for s in hyps:
            n = votes.get(s, 0.0)
            inst = cfg.c_inst * (n / tot) * math.log(1.0 / cfg.eps0) * (1.0 - math.exp(-n / cfg.n0))
            hyps[s]["instance_votes"] = n
            hyps[s]["instance_share"] = n / tot
            final[s] = hyps[s]["score"] + inst
        ranking = sorted(final, key=lambda s: -final[s])
        if cfg.use_verifier and verifier_state is not None:
            for s in ranking[:cfg.top_k]:
                hyps[s]["verification"] = VerifierAgent.tests(verifier_state, s, hyps[s])
        return ranking, final, paths
