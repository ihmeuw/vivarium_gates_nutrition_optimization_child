"""Modularized functions for building project data artifacts.

This module is an abstraction around the load portion of our artifact building ETL pipeline.
The intent is to be declarative so it's easy to see what is put into the artifact and how.
Some degree of verbosity/boilerplate is fine in the interest of transparency.

.. admonition::

   Logging in this module should be done at the ``debug`` level.

"""

from pathlib import Path

import pandas as pd
from loguru import logger
from vivarium.artifact import Artifact, EntityKey

from vivarium_gates_nutrition_optimization_child.constants import data_keys, metadata
from vivarium_gates_nutrition_optimization_child.data import loader
from vivarium_gates_nutrition_optimization_child.data.utilities import (
    rename_subnational_level,
)


def open_artifact(output_path: Path, location: str, location_level: str) -> Artifact:
    """Creates or opens an artifact at the output path.

    Parameters
    ----------
    output_path
        Fully resolved path to the artifact file.
    location
        Proper GBD location name represented by the artifact.
    location_level
        The location level of the artifact data. One of ``metadata.LOCATION_LEVELS``.

    Returns
    -------
        A new artifact.

    Raises
    ------
    ValueError
        If ``location_level`` is not a known level, if the artifact at
        ``output_path`` already holds data at another level, if a subnational
        location has no subnationals, or if a subnational artifact holds other
        subnationals.

    """
    if location_level not in metadata.LOCATION_LEVELS:
        raise ValueError(
            f"Location level must be one of {list(metadata.LOCATION_LEVELS)}. "
            f"You specified {location_level}."
        )

    if not output_path.exists():
        logger.debug(f"Creating artifact at {str(output_path)}.")
    else:
        logger.debug(f"Opening artifact at {str(output_path)} for appending.")

    artifact = Artifact(output_path)

    locations_key = data_keys.METADATA_LOCATIONS
    if locations_key not in artifact:
        artifact.write(locations_key, [location])

    location_level_key = data_keys.LOCATION_LEVEL
    if location_level_key not in artifact:
        artifact.write(location_level_key, location_level)
    elif artifact.load(location_level_key) != location_level:
        raise ValueError(
            f"The artifact at {output_path} holds {artifact.load(location_level_key)} data. "
            f"It cannot take {location_level} data."
        )

    if location_level == metadata.LOCATION_LEVELS.SUBNATIONAL:
        subnationals = loader.fetch_subnational_names(location)
        if not subnationals:
            raise ValueError(f"{location} has no subnational locations.")
        subnationals_key = data_keys.SUBNATIONAL_LOCATIONS
        if subnationals_key not in artifact:
            artifact.write(subnationals_key, subnationals)
        elif artifact.load(subnationals_key) != subnationals:
            in_artifact = set(artifact.load(subnationals_key))
            raise ValueError(
                f"The artifact at {output_path} holds other subnational locations than "
                f"GBD has for {location} now. "
                f"Only in GBD: {sorted(set(subnationals) - in_artifact)}. "
                f"Only in the artifact: {sorted(in_artifact - set(subnationals))}. "
                "Rebuild it."
            )

    return artifact


def load_and_write_data(
    artifact: Artifact, key: str, location: str, replace: bool, location_level: str
):
    """Loads data and writes it to the artifact if not already present.

    Parameters
    ----------
    artifact
        The artifact to write to.
    key
        The entity key associated with the data to write.
    location
        The location associated with the data to load and the artifact to
        write to.
    replace
        Flag which determines whether to overwrite existing data
    location_level
        The location level of the data to load. One of ``metadata.LOCATION_LEVELS``.

    """
    if key in artifact and not replace:
        logger.debug(f"Data for {key} already in artifact.  Skipping...")
    else:
        logger.debug(f"Loading data for {key} for location {location}.")
        fetch_subnationals = location_level == metadata.LOCATION_LEVELS.SUBNATIONAL
        data = loader.get_data(key, location, fetch_subnationals)
        if isinstance(data, pd.DataFrame) and ("location" in data.index.names):
            data = rename_subnational_level(data)
        if key not in artifact:
            logger.debug(f"Writing data for {key} to artifact.")
            artifact.write(key, data)
        else:  # key is in artifact, but should be replaced
            logger.debug(f"Replacing data for {key} in artifact.")
            artifact.replace(key, data)
    return artifact.load(key)


def write_data(artifact: Artifact, key: str, data: pd.DataFrame):
    """Writes data to the artifact if not already present.

    Parameters
    ----------
    artifact
        The artifact to write to.
    key
        The entity key associated with the data to write.
    data
        The data to write.

    """
    if key in artifact:
        logger.debug(f"Data for {key} already in artifact.  Skipping...")
    else:
        logger.debug(f"Writing data for {key} to artifact.")
        artifact.write(key, data)
    return artifact.load(key)


# TODO - writing and reading by draw is necessary if you are using
#        LBWSG data. Find the read function in utilities.py
def write_data_by_draw(artifact: Artifact, key: str, data: pd.DataFrame):
    """Writes data to the artifact on a per-draw basis. This is useful
    for large datasets like Low Birthweight Short Gestation (LBWSG).

    Parameters
    ----------
    artifact
        The artifact to write to.
    key
        The entity key associated with the data to write.
    data
        The data to write.

    """
    with pd.HDFStore(artifact.path, complevel=9, mode="a") as store:
        key = EntityKey(key)
        artifact._keys.append(key)
        store.put(f"{key.path}/index", data.index.to_frame(index=False))
        data = data.reset_index(drop=True)
        for c in data.columns:
            store.put(f"{key.path}/{c}", data[c])
