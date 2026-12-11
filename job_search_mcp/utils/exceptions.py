"""Exceptions raised across the server."""


class FitEvaluationUnavailable(Exception):
    """No usable fit judgement was produced.

    Raised instead of returning an invented score: a fabricated 5/10 is
    indistinguishable from a real one once it is stored on a role.
    """
