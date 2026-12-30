"""
==============================
Location level of a simulation
==============================

An artifact holds national or subnational data. Its ``population.location_level``
key says which. The ``population.subnational`` configuration key says what a
simulation runs for:

- On a national artifact the key must be ``None``. The results are national,
  and simulants have no ``subnational`` column. YAML reads ``None`` as the
  string ``'None'``, so the string means the same as Python ``None``.
- On a subnational artifact the key must be ``'All'`` or the name of one
  subnational of the artifact. With ``'All'`` the simulants are spread over every
  subnational, and the results are national. With a name every simulant is in
  that subnational, and the results are for that subnational.

"""

from pathlib import Path

import pandas as pd
from vivarium.artifact import ArtifactException
from vivarium.engine.framework.engine import Builder

from vivarium_gates_nutrition_optimization_child.constants import data_keys, metadata

ALL_SUBNATIONALS = "All"
# YAML reads ``None`` as this string, not as Python ``None``.
NO_SUBNATIONAL = "None"


def load_subnational_locations(builder: Builder) -> list[str]:
    """Return the GBD names of the subnationals of a subnational artifact."""
    return list(builder.data.load(data_keys.SUBNATIONAL_LOCATIONS))


def read_subnational_rows(builder: Builder, path: Path, location: str) -> pd.DataFrame:
    """Return the rows of a file with one row per subnational, for one country.

    The file has a ``national_location`` column and a ``location`` column of
    subnational names.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file does not have rows for exactly the subnationals of the artifact.
    """
    if not path.exists():
        raise FileNotFoundError(f"There is no subnational input data at {path}.")
    rows = pd.read_csv(path)
    rows = rows[rows["national_location"] == location]
    subnationals = set(load_subnational_locations(builder))
    in_file = set(rows["location"])
    if in_file != subnationals:
        raise ValueError(
            f"{path} does not match the subnationals of the artifact for {location}. "
            f"Missing from the file: {sorted(subnationals - in_file)}. "
            f"Missing from artifact: {sorted(in_file - subnationals)}."
        )
    return rows


def get_subnational(builder: Builder) -> str | None:
    """Return the ``population.subnational`` configuration value after checking it.

    Returns
    -------
        None for a national artifact, ``'All'``, or the name of one subnational of
        the artifact.

    Raises
    ------
    ValueError
        If the value does not fit the location level of the artifact, or if it
        names a subnational that the artifact does not hold.
    """
    subnational = builder.configuration.population.subnational
    if subnational == NO_SUBNATIONAL:
        subnational = None
    if _load_location_level(builder) == metadata.LOCATION_LEVELS.NATIONAL:
        if subnational is not None:
            raise ValueError(
                "The artifact holds national data, so population.subnational must be "
                f"None. It is {subnational!r}."
            )
        return None

    if subnational is None:
        raise ValueError(
            "The artifact holds subnational data, so population.subnational must be "
            f"'{ALL_SUBNATIONALS}' or the name of one of its subnationals. It is None."
        )
    if subnational != ALL_SUBNATIONALS:
        subnationals = load_subnational_locations(builder)
        if subnational not in subnationals:
            raise ValueError(
                f"population.subnational is {subnational!r}, which is not a subnational "
                f"of the artifact. Its subnationals are {subnationals}."
            )
    return subnational


def _load_location_level(builder: Builder) -> str:
    """Return the location level of the artifact: one of ``metadata.LOCATION_LEVELS``.

    Raises
    ------
    ArtifactException
        If the artifact does not record its location level.
    """
    try:
        return builder.data.load(data_keys.LOCATION_LEVEL)
    except ArtifactException as error:
        raise ArtifactException(
            f"{error} Rebuild the artifact with make_artifacts, which records the "
            "location level."
        ) from error
