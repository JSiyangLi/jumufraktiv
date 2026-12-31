"""Reference data for the registry's priors, one module per prior.

A module here defines ``REFERENCE``, a :class:`PriorReference`. The tests that run
over the whole registry assemble their tables from :data:`PRIOR_REFERENCES`, so a new
prior adds a module and edits no table.
"""

import importlib
import pkgutil

from prior_references._reference import PriorReference as PriorReference

_MODULES = [
    importlib.import_module(f"{__name__}.{module.name}")
    for module in pkgutil.iter_modules(__path__)
    if not module.name.startswith("_")
]

#: The reference of every prior, by its registered name.
PRIOR_REFERENCES = {module.REFERENCE.name: module.REFERENCE for module in _MODULES}


def names_where(**wanted):
    """The sorted names of the priors whose reference has these values.

    ``names_where(incomplete_mgf=True)`` lists the priors with an incomplete MGF.
    """
    return sorted(
        name
        for name, reference in PRIOR_REFERENCES.items()
        if all(getattr(reference, field) == value for field, value in wanted.items())
    )
