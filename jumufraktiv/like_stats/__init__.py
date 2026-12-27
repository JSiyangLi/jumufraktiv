"""Likelihood statistics for the MGF-marginalisable family.

Each module here exports exactly three functions for one likelihood:

``readyX(data, **kwargs)``
    Statistics ``{'a', 'b', 'log_c'}`` aggregated over the whole sample.
``eachX(data, **kwargs)``
    The same statistics per observation, used by the vectorised posterior
    predictive.
``cX()``
    The symbolic normalising constant.

These modules are pure functions of the data. They know nothing about priors
or derivatives, and must not import from the inference layer.

This file makes ``jumufraktiv.like_stats`` an ordinary package so
``setuptools`` discovers it cleanly. It is intentionally empty of imports so
that importing one likelihood does not import all fourteen.
"""
