from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pandas as pd
import pytest
from vivarium.artifact import ArtifactException

from vivarium_gates_nutrition_optimization_child.components import population, treatment
from vivarium_gates_nutrition_optimization_child.constants import (
    data_keys,
    data_values,
    metadata,
)
from vivarium_gates_nutrition_optimization_child.location_level import get_subnational

NATIONAL = metadata.LOCATION_LEVELS.NATIONAL
SUBNATIONAL = metadata.LOCATION_LEVELS.SUBNATIONAL
SUBNATIONALS = ["Addis Ababa", "Afar", "Amhara"]


def _builder(
    artifact: dict[str, Any],
    subnational: Optional[str] = None,
    child_scenario: str = "baseline",
) -> SimpleNamespace:
    """Return a stand-in builder with an artifact and configuration values."""

    def _load(key: str) -> Any:
        if key not in artifact:
            raise ArtifactException(f"{key} should be in test.hdf.")
        return artifact[key]

    return SimpleNamespace(
        configuration=SimpleNamespace(
            population=SimpleNamespace(subnational=subnational),
            intervention=SimpleNamespace(child_scenario=child_scenario),
        ),
        data=SimpleNamespace(load=_load),
    )


NATIONAL_ARTIFACT = {
    data_keys.LOCATION_LEVEL: NATIONAL,
    data_keys.POPULATION.LOCATION: "Ethiopia",
}
SUBNATIONAL_ARTIFACT = {
    data_keys.POPULATION.LOCATION: "Ethiopia",
    data_keys.LOCATION_LEVEL: SUBNATIONAL,
    data_keys.SUBNATIONAL_LOCATIONS: SUBNATIONALS,
}


class TestGetSubnational:
    def test_national_artifact_with_null(self) -> None:
        assert get_subnational(_builder(NATIONAL_ARTIFACT)) is None

    def test_national_artifact_with_yaml_none(self) -> None:
        # YAML reads ``None`` as the string 'None'.
        assert get_subnational(_builder(NATIONAL_ARTIFACT, "None")) is None

    @pytest.mark.parametrize("subnational", ["All", "Afar"])
    def test_national_artifact_with_value_raises(self, subnational: str) -> None:
        with pytest.raises(ValueError, match="holds national data, so .* must be None"):
            get_subnational(_builder(NATIONAL_ARTIFACT, subnational))

    @pytest.mark.parametrize("subnational", ["All", "Afar"])
    def test_subnational_artifact_with_all_or_name(self, subnational: str) -> None:
        assert get_subnational(_builder(SUBNATIONAL_ARTIFACT, subnational)) == subnational

    @pytest.mark.parametrize("subnational", [None, "None"])
    def test_subnational_artifact_with_null_raises(self, subnational: Optional[str]) -> None:
        with pytest.raises(ValueError, match="holds subnational data, .* It is None"):
            get_subnational(_builder(SUBNATIONAL_ARTIFACT, subnational))

    def test_subnational_artifact_with_other_name_raises(self) -> None:
        with pytest.raises(ValueError, match="'Sidama', which is not a subnational"):
            get_subnational(_builder(SUBNATIONAL_ARTIFACT, "Sidama"))

    def test_artifact_without_location_level_raises(self) -> None:
        with pytest.raises(ArtifactException, match="Rebuild the artifact"):
            get_subnational(_builder({}))


class TestLoadSubnationalShares:
    @pytest.fixture
    def write_shares(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Callable[[list[str]], None]:
        """Write a share file with Ethiopia rows for the given subnationals."""

        def _write(subnationals: list[str]) -> None:
            path = tmp_path / "subnational_percentages.csv"
            pd.DataFrame(
                {
                    "location": subnationals + ["Lagos"],
                    "national_location": ["Ethiopia"] * len(subnationals) + ["Nigeria"],
                    "percent_in_location": [0.1] * (len(subnationals) + 1),
                }
            ).to_csv(path)
            monkeypatch.setattr(population, "SUBNATIONAL_PERCENTAGES", path)

        return _write

    def test_returns_shares_of_the_location(self, write_shares: Callable) -> None:
        write_shares(SUBNATIONALS)

        shares = population._load_subnational_shares(
            _builder(SUBNATIONAL_ARTIFACT), "Ethiopia"
        )

        assert shares["location"].tolist() == SUBNATIONALS
        assert list(shares.columns) == ["location", "percent_in_location"]

    def test_file_with_other_subnationals_raises(self, write_shares: Callable) -> None:
        write_shares(["Addis Ababa", "Afar", "Sidama"])

        with pytest.raises(
            ValueError,
            match=r"Missing from the file: \['Amhara'\]\. Missing from artifact: \['Sidama'\]\.",
        ):
            population._load_subnational_shares(_builder(SUBNATIONAL_ARTIFACT), "Ethiopia")

    def test_missing_file_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "subnational_percentages.csv"
        monkeypatch.setattr(population, "SUBNATIONAL_PERCENTAGES", path)

        with pytest.raises(FileNotFoundError, match="no subnational input data at"):
            population._load_subnational_shares(_builder(SUBNATIONAL_ARTIFACT), "Ethiopia")


@pytest.mark.parametrize(
    "component", [population.PopulationLineList, population.EvenlyDistributedPopulation]
)
def test_population_subnational_defaults_to_null(component: type) -> None:
    defaults = component().configuration_defaults

    assert defaults["population"]["subnational"] is None


class TestDistributeSubnationalLocations:
    @staticmethod
    def _distribute(population_size: int) -> pd.Series:
        """Return the subnationals EvenlyDistributedPopulation assigns to its simulants."""
        component = population.EvenlyDistributedPopulation()
        component.subnational_locations = SUBNATIONALS
        return component._distribute_subnational_locations(pd.RangeIndex(population_size))

    def test_assigns_blocks(self) -> None:
        assert self._distribute(7).tolist() == [
            "Addis Ababa",
            "Addis Ababa",
            "Afar",
            "Afar",
            "Amhara",
            "Amhara",
            "Addis Ababa",
        ]

    @pytest.mark.parametrize("population_size", [6, 7, 8])
    def test_counts_differ_by_at_most_one(self, population_size: int) -> None:
        counts = self._distribute(population_size).value_counts()

        assert sorted(counts.index) == SUBNATIONALS
        assert counts.sum() == population_size
        assert counts.max() - counts.min() <= 1


class TestLoadTargetedGhi:
    TARGETED_SCENARIO = "scenario_9_targeted_sqlns"

    @pytest.fixture
    def write_ghi(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Write a targeting file that covers Afar only."""
        path = tmp_path / "sqlns_targeting_ghi.csv"
        pd.DataFrame(
            {
                "location": SUBNATIONALS + ["Lagos"],
                "national_location": ["Ethiopia"] * len(SUBNATIONALS) + ["Nigeria"],
                "targeted_ghi": ["no", "yes", "no", "yes"],
            }
        ).to_csv(path)
        monkeypatch.setattr(treatment, "SQLNS_TARGETING_GHI", path)

    def test_national_artifact_raises(self) -> None:
        with pytest.raises(ValueError, match="The artifact holds national data."):
            treatment._load_targeted_ghi(
                _builder(NATIONAL_ARTIFACT, child_scenario=self.TARGETED_SCENARIO)
            )

    def test_returns_whether_each_subnational_is_covered(self, write_ghi: None) -> None:
        ghi = treatment._load_targeted_ghi(
            _builder(SUBNATIONAL_ARTIFACT, "All", self.TARGETED_SCENARIO)
        )

        assert ghi == {"Addis Ababa": False, "Afar": True, "Amhara": False}


class TestSQLNSCoverage:
    # The last age that SQ-LNS covers, and an age past the coverage window.
    COVERED_AGE = data_values.SQ_LNS.COVERAGE_END_AGE
    RECEIVED_AGE = data_values.SQ_LNS.COVERAGE_END_AGE + 0.5

    @staticmethod
    def _coverage(target_subnationals: bool, columns: dict[str, list]) -> list[str]:
        """Return the SQ-LNS coverage of simulants with full coverage propensity."""
        component = treatment.SQLNSTreatment()
        component.coverage_value = 1
        component.target_subnationals = target_subnationals
        component.targeted_ghi = {"Addis Ababa": False, "Afar": True}
        pop = pd.DataFrame(columns)
        pop[component.propensity_name] = 0.5
        component._population_view = SimpleNamespace(get=lambda index, column: pop[column])
        return component.get_current_coverage(pop.index).tolist()

    def test_untargeted_ignores_subnational(self) -> None:
        ages = [self.COVERED_AGE, self.COVERED_AGE, self.RECEIVED_AGE]
        coverage = self._coverage(False, {"age": ages})

        assert coverage == ["covered", "covered", "received"]

    def test_targeted_covers_targeted_subnationals_only(self) -> None:
        ages = [self.COVERED_AGE, self.COVERED_AGE, self.RECEIVED_AGE]
        subnationals = ["Afar", "Addis Ababa", "Addis Ababa"]
        coverage = self._coverage(True, {"age": ages, "subnational": subnationals})

        assert coverage == ["covered", "uncovered", "received"]
