from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

pytest.importorskip("vivarium_inputs", exc_type=ImportError)

from vivarium_gates_nutrition_optimization_child.constants import data_keys, paths
from vivarium_gates_nutrition_optimization_child.data import loader

ETHIOPIA = 179
KENYA = 180
NATIONAL_IDS = {"Ethiopia": ETHIOPIA, "Kenya": KENYA}
SUBNATIONALS = {44853: "Addis Ababa", 44854: "Afar", 44855: "Amhara"}
LOCATION_NAMES = {ETHIOPIA: "Ethiopia", KENYA: "Kenya", **SUBNATIONALS}


@pytest.fixture(autouse=True)
def gbd_locations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the GBD location lookups with Ethiopia, Kenya and three subnationals."""
    monkeypatch.setattr(
        loader,
        "get_national_location_id",
        lambda location: NATIONAL_IDS[location] if isinstance(location, str) else ETHIOPIA,
    )
    monkeypatch.setattr(
        loader.utility_data,
        "get_location_name",
        lambda location_id: LOCATION_NAMES[location_id],
    )


def _draws(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({"draw_0": [0.1 * i for i in range(n_rows)]})


class TestLocationLevel:
    def test_national(self) -> None:
        assert loader.location_level("Ethiopia") == "national"

    def test_subnational(self) -> None:
        assert loader.location_level(list(SUBNATIONALS)) == "subnational"

    @pytest.mark.parametrize(
        "location",
        [44853, ["44853", "44854"], [44853, "Afar"], ("Ethiopia",), None],
    )
    def test_other_types_raise(self, location: object) -> None:
        with pytest.raises(
            TypeError,
            match="A loader takes a national location name or a list of subnational location ids.",
        ):
            loader.location_level(location)


@pytest.mark.parametrize(
    "input_paths",
    [
        paths.SQLNS_RISK_RATIOS,
        paths.WASTING_TRANSITIONS_DATA_DIR,
        paths.UNDERWEIGHT_CONDITIONAL_DISTRIBUTIONS_DIR,
        paths.CGF_PAFS_DIR,
    ],
)
def test_leveled_input_paths_differ_only_by_level_folder(
    input_paths: dict[str, Path]
) -> None:
    national_parts = input_paths["national"].parts

    assert set(input_paths) == {"national", "subnational"}
    assert national_parts.count("national") == 1
    assert input_paths["subnational"] == Path(
        *["subnational" if part == "national" else part for part in national_parts]
    )


class TestReadLocationData:
    @pytest.fixture
    def write_csv(self, tmp_path: Path) -> Callable[[pd.DataFrame], Path]:
        """Write a data frame as a raw input file, with the pandas index column."""

        def _write(data: pd.DataFrame) -> Path:
            path = tmp_path / "input.csv"
            data.to_csv(path)
            return path

        return _write

    def test_national_file_for_one_country(self, write_csv: Callable) -> None:
        # The national wasting transition rate files have no location column.
        path = write_csv(
            pd.concat([pd.DataFrame({"sex": ["Female", "Male"]}), _draws(2)], axis=1)
        )

        data = loader.read_location_data(path, "Kenya")

        assert data["location"].tolist() == ["Kenya", "Kenya"]
        assert data["draw_0"].tolist() == [0.0, 0.1]
        assert "Unnamed: 0" not in data.columns

    def test_national_rows_by_location_id(self, write_csv: Callable) -> None:
        # The national underweight and CGF PAF files have a location_id column.
        path = write_csv(
            pd.concat(
                [pd.DataFrame({"location_id": [ETHIOPIA, KENYA, KENYA]}), _draws(3)], axis=1
            )
        )

        data = loader.read_location_data(path, "Kenya")

        assert data["location"].tolist() == ["Kenya", "Kenya"]
        assert data["draw_0"].tolist() == [0.1, 0.2]
        assert "location_id" not in data.columns

    def test_national_rows_by_lowercase_name(self, write_csv: Callable) -> None:
        # The national SQ-LNS file names each country in lowercase.
        path = write_csv(
            pd.concat([pd.DataFrame({"location": ["ethiopia", "kenya"]}), _draws(2)], axis=1)
        )

        data = loader.read_location_data(path, "Ethiopia")

        assert data["location"].tolist() == ["Ethiopia"]
        assert data["draw_0"].tolist() == [0.0]

    def test_national_without_rows_raises(self, write_csv: Callable) -> None:
        path = write_csv(
            pd.concat([pd.DataFrame({"location_id": [ETHIOPIA]}), _draws(1)], axis=1)
        )

        with pytest.raises(ValueError, match="has no rows for Kenya"):
            loader.read_location_data(path, "Kenya")

    def test_subnational_rows_by_location_id(self, write_csv: Callable) -> None:
        # The GBD 2021 subnational underweight, CGF PAF and SQ-LNS files have a
        # location_id column. The national_id column of the SQ-LNS file is dropped too.
        path = write_csv(
            pd.concat(
                [
                    pd.DataFrame(
                        {"location_id": [44853, 44854, 44855], "national_id": [ETHIOPIA] * 3}
                    ),
                    _draws(3),
                ],
                axis=1,
            )
        )

        data = loader.read_location_data(path, [44853, 44855])

        assert data["location"].tolist() == ["Addis Ababa", "Amhara"]
        assert data["draw_0"].tolist() == [0.0, 0.2]
        assert not {"location_id", "national_id"} & set(data.columns)

    def test_subnational_rows_by_name(self, write_csv: Callable) -> None:
        # The GBD 2021 subnational wasting transition rate files name each subnational.
        path = write_csv(
            pd.concat(
                [pd.DataFrame({"location": ["Addis Ababa", "Afar"]}), _draws(2)], axis=1
            )
        )

        data = loader.read_location_data(path, [44854])

        assert data["location"].tolist() == ["Afar"]
        assert data["draw_0"].tolist() == [0.1]

    def test_subnational_with_missing_rows_raises(self, write_csv: Callable) -> None:
        path = write_csv(
            pd.concat([pd.DataFrame({"location_id": [44853]}), _draws(1)], axis=1)
        )

        with pytest.raises(
            ValueError, match=r"no rows for the subnational locations \['Afar'\]"
        ):
            loader.read_location_data(path, [44853, 44854])

    def test_subnational_with_mismatched_name_raises(self, write_csv: Callable) -> None:
        # A file keyed by name must spell each subnational as GBD does.
        path = write_csv(
            pd.concat(
                [pd.DataFrame({"location": ["Addis Abeba", "Afar"]}), _draws(2)], axis=1
            )
        )

        with pytest.raises(
            ValueError, match=r"no rows for the subnational locations \['Addis Ababa'\]"
        ):
            loader.read_location_data(path, [44853, 44854])

    @pytest.mark.parametrize(
        "location, level", [("Kenya", "national"), ([44853], "subnational")]
    )
    def test_missing_file_raises(
        self, tmp_path: Path, location: str | list[int], level: str
    ) -> None:
        path = tmp_path / level / "179.csv"

        with pytest.raises(FileNotFoundError, match=f"no {level} input data at {path}"):
            loader.read_location_data(path, location)


class TestLoaderInputFile:
    class _Stop(Exception):
        """Stops a loader once it has chosen its input file."""

    @pytest.fixture
    def read_paths(self, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        """Record the file each loader reads, then stop the loader."""
        calls: list[Path] = []

        def _read(path: Path, location: str | list[int]) -> pd.DataFrame:
            calls.append(path)
            raise self._Stop

        monkeypatch.setattr(loader, "read_location_data", _read)
        monkeypatch.setattr(loader, "get_data", lambda *args, **kwargs: None)
        return calls

    @pytest.mark.parametrize(
        "load, key, input_paths, file_name",
        [
            (
                loader.load_wasting_transition_rates,
                data_keys.WASTING.TRANSITION_RATES,
                paths.WASTING_TRANSITIONS_DATA_DIR,
                "ethiopia.csv",
            ),
            (
                loader.load_underweight_exposure,
                data_keys.UNDERWEIGHT.EXPOSURE,
                paths.UNDERWEIGHT_CONDITIONAL_DISTRIBUTIONS_DIR,
                f"{ETHIOPIA}.csv",
            ),
            (
                loader.load_cgf_paf,
                data_keys.CHILD_GROWTH_FAILURE.PAF,
                paths.CGF_PAFS_DIR,
                f"{ETHIOPIA}.csv",
            ),
            (
                loader.load_sqlns_risk_ratios,
                data_keys.SQLNS_TREATMENT.RISK_RATIOS,
                paths.SQLNS_RISK_RATIOS,
                None,
            ),
        ],
    )
    def test_reads_file_of_location_level(
        self,
        read_paths: list[Path],
        load: Callable,
        key: str,
        input_paths: dict[str, Path],
        file_name: str | None,
    ) -> None:
        with pytest.raises(self._Stop):
            load(key, "Ethiopia")
        with pytest.raises(self._Stop):
            load(key, list(SUBNATIONALS))

        expected = [input_paths["national"], input_paths["subnational"]]
        if file_name is not None:
            expected = [directory / file_name for directory in expected]
        assert read_paths == expected
