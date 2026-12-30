from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from vivarium_gates_nutrition_optimization_child.components.calibration_paf import (
    fill_paf_rows,
)
from vivarium_gates_nutrition_optimization_child.constants import data_keys, metadata

SUBNATIONALS = ["Addis Ababa", "Afar"]
NEONATAL_AGES = [(0.0, 0.01917808), (0.01917808, 0.07671233)]
POST_NEONATAL_AGES = [(0.07671233, 1.0), (1.0, 5.0)]
UNDER_5_AGES = NEONATAL_AGES + POST_NEONATAL_AGES
POST_NEONATAL_START = POST_NEONATAL_AGES[0][0]
AGE_BINS = pd.DataFrame(UNDER_5_AGES + [(5.0, 10.0)], columns=["age_start", "age_end"])
SEXES = ["Female", "Male"]
DIMENSIONS = ["sex", "age_start", "age_end", "year_start", "year_end"]


def _builder(subnational: str | None) -> SimpleNamespace:
    """Return a stand-in builder for a national artifact, or a subnational one."""
    artifact: dict[str, Any] = {data_keys.POPULATION.AGE_BINS: AGE_BINS}
    if subnational is None:
        artifact[data_keys.LOCATION_LEVEL] = metadata.LOCATION_LEVELS.NATIONAL
    else:
        artifact[data_keys.LOCATION_LEVEL] = metadata.LOCATION_LEVELS.SUBNATIONAL
        artifact[data_keys.SUBNATIONAL_LOCATIONS] = SUBNATIONALS
    return SimpleNamespace(
        configuration=SimpleNamespace(population=SimpleNamespace(subnational=subnational)),
        data=SimpleNamespace(load=artifact.__getitem__),
    )


def _paf(ages: list[tuple[float, float]], value: float, **columns: list) -> pd.DataFrame:
    """Return a PAF table with one row per sex and age bin, in 2025."""
    rows = [
        {"sex": sex, "age_start": start, "age_end": end, "value": value}
        for sex in SEXES
        for start, end in ages
    ]
    paf = pd.DataFrame(rows).assign(year_start=2025, year_end=2026)
    return paf.merge(pd.DataFrame(columns), how="cross") if columns else paf


def _value_by_age(filled: pd.DataFrame) -> dict[float, float]:
    """Return the PAF value at each age start, which must not vary by other columns."""
    values = filled.groupby("age_start")["value"].unique()
    assert values.map(len).eq(1).all()
    return values.map(lambda v: v[0]).to_dict()


def _expected_by_age(neonatal: float, post_neonatal: float) -> dict[float, float]:
    """Return the expected PAF value at each under-5 age start."""
    return {start: neonatal for start, _ in NEONATAL_AGES} | {
        start: post_neonatal for start, _ in POST_NEONATAL_AGES
    }


def test_scalar_is_returned_unchanged() -> None:
    assert fill_paf_rows(_builder(None), 0.0) == 0.0


# A national-level key keeps the artifact's country in a ``location`` column.
@pytest.mark.parametrize("subnational", [None, "All"])
def test_drops_the_location_column(subnational: str | None) -> None:
    filled = fill_paf_rows(
        _builder(subnational), _paf(POST_NEONATAL_AGES, 0.3, location=["Ethiopia"])
    )

    assert "location" not in filled.columns
    assert _value_by_age(filled) == _expected_by_age(neonatal=0.0, post_neonatal=0.3)


class TestNationalArtifact:
    def test_fills_under_5_ages_without_subnational(self) -> None:
        filled = fill_paf_rows(_builder(None), _paf(POST_NEONATAL_AGES, 0.3))

        assert list(filled.columns) == DIMENSIONS + ["value"]
        assert len(filled) == len(SEXES) * len(UNDER_5_AGES)
        assert _value_by_age(filled) == _expected_by_age(neonatal=0.0, post_neonatal=0.3)


class TestSubnationalArtifact:
    def test_broadcasts_a_paf_without_subnational(self) -> None:
        filled = fill_paf_rows(_builder("All"), _paf(NEONATAL_AGES, 0.5))

        assert list(filled.columns) == ["subnational"] + DIMENSIONS + ["value"]
        assert sorted(filled["subnational"].unique()) == SUBNATIONALS
        assert len(filled) == len(SUBNATIONALS) * len(SEXES) * len(UNDER_5_AGES)
        assert _value_by_age(filled) == _expected_by_age(neonatal=0.5, post_neonatal=0.0)

    # The grid holds every subnational of the artifact, even when the simulation runs
    # one of them.
    @pytest.mark.parametrize("subnational", ["All", "Afar"])
    def test_keeps_each_subnational_value(self, subnational: str) -> None:
        paf = pd.concat(
            [
                _paf(POST_NEONATAL_AGES, 0.3, subnational=["Addis Ababa"]),
                _paf(POST_NEONATAL_AGES, 0.4, subnational=["Afar"]),
            ]
        )

        filled = fill_paf_rows(_builder(subnational), paf)

        post_neonatal = filled[filled["age_start"] >= POST_NEONATAL_START]
        assert post_neonatal.groupby("subnational")["value"].unique().map(list).to_dict() == {
            "Addis Ababa": [0.3],
            "Afar": [0.4],
        }
        assert (filled.loc[filled["age_start"] < POST_NEONATAL_START, "value"] == 0.0).all()
