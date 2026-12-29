from pathlib import Path
from types import SimpleNamespace

import pytest
from vivarium.config_tree import ConfigTree

from vivarium_gates_nutrition_optimization_child.components.fertility import (
    _get_fertility_data_directory,
)
from vivarium_gates_nutrition_optimization_child.constants import data_keys

PATHS = {"ethiopia": "/results/ethiopia/child_data", "nigeria": "/results/nigeria/child_data"}


def _builder(location: str) -> SimpleNamespace:
    """Return a stand-in builder with an artifact location and a fertility path mapping."""
    configuration = ConfigTree({"input_data": {"fertility_input_data_paths": PATHS}})
    artifact = {data_keys.POPULATION.LOCATION: location}
    return SimpleNamespace(
        configuration=configuration, data=SimpleNamespace(load=artifact.__getitem__)
    )


@pytest.mark.parametrize("location", ["Ethiopia", "Nigeria"])
def test_returns_the_path_of_the_artifact_country(location: str) -> None:
    assert _get_fertility_data_directory(_builder(location)) == Path(PATHS[location.lower()])


def test_country_without_an_entry_raises() -> None:
    with pytest.raises(ValueError, match=r"no entry for kenya.* \['ethiopia', 'nigeria'\]"):
        _get_fertility_data_directory(_builder("Kenya"))
