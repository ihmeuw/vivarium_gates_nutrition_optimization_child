import inspect
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

pytest.importorskip("vivarium_inputs", exc_type=ImportError)

from vivarium_gates_nutrition_optimization_child.constants import data_keys, metadata
from vivarium_gates_nutrition_optimization_child.data import builder
from vivarium_gates_nutrition_optimization_child.tools import cli, make_artifacts

NATIONAL = metadata.LOCATION_LEVELS.NATIONAL
SUBNATIONAL = metadata.LOCATION_LEVELS.SUBNATIONAL
SUBNATIONAL_NAMES = ["Addis Ababa", "Afar", "Amhara"]


class TestOpenArtifact:
    @pytest.fixture(autouse=True)
    def subnational_names(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Patch the GBD subnational lookup with three Ethiopian subnationals."""
        names = list(SUBNATIONAL_NAMES)
        monkeypatch.setattr(builder.loader, "fetch_subnational_names", lambda location: names)
        return names

    @pytest.mark.parametrize("location_level", [NATIONAL, SUBNATIONAL])
    def test_writes_location_level(self, tmp_path: Path, location_level: str) -> None:
        artifact = builder.open_artifact(
            tmp_path / "ethiopia.hdf", "Ethiopia", location_level
        )

        assert artifact.load(data_keys.LOCATION_LEVEL) == location_level
        assert artifact.load(data_keys.METADATA_LOCATIONS) == ["Ethiopia"]

    @pytest.mark.parametrize("location_level", [NATIONAL, SUBNATIONAL])
    def test_reopens_at_same_level(self, tmp_path: Path, location_level: str) -> None:
        path = tmp_path / "ethiopia.hdf"
        builder.open_artifact(path, "Ethiopia", location_level)

        artifact = builder.open_artifact(path, "Ethiopia", location_level)

        assert artifact.load(data_keys.LOCATION_LEVEL) == location_level

    @pytest.mark.parametrize(
        "existing_level, new_level", [(NATIONAL, SUBNATIONAL), (SUBNATIONAL, NATIONAL)]
    )
    def test_rejects_other_level(
        self, tmp_path: Path, existing_level: str, new_level: str
    ) -> None:
        path = tmp_path / "ethiopia.hdf"
        builder.open_artifact(path, "Ethiopia", existing_level)

        with pytest.raises(ValueError, match=f"holds {existing_level} data"):
            builder.open_artifact(path, "Ethiopia", new_level)

    def test_writes_subnational_locations_to_subnational_artifact(
        self, tmp_path: Path
    ) -> None:
        artifact = builder.open_artifact(tmp_path / "ethiopia.hdf", "Ethiopia", SUBNATIONAL)

        assert artifact.load(data_keys.SUBNATIONAL_LOCATIONS) == SUBNATIONAL_NAMES

    def test_writes_no_subnational_locations_to_national_artifact(
        self, tmp_path: Path
    ) -> None:
        artifact = builder.open_artifact(tmp_path / "ethiopia.hdf", "Ethiopia", NATIONAL)

        assert data_keys.SUBNATIONAL_LOCATIONS not in artifact

    def test_rejects_location_without_subnationals(
        self, tmp_path: Path, subnational_names: list[str]
    ) -> None:
        subnational_names.clear()

        with pytest.raises(ValueError, match="Ethiopia has no subnational locations"):
            builder.open_artifact(tmp_path / "ethiopia.hdf", "Ethiopia", SUBNATIONAL)

    def test_rejects_other_subnationals(
        self, tmp_path: Path, subnational_names: list[str]
    ) -> None:
        path = tmp_path / "ethiopia.hdf"
        builder.open_artifact(path, "Ethiopia", SUBNATIONAL)
        subnational_names.remove("Afar")
        subnational_names.append("Sidama")

        with pytest.raises(
            ValueError,
            match=r"Only in GBD: \['Sidama'\]\. Only in the artifact: \['Afar'\]\.",
        ):
            builder.open_artifact(path, "Ethiopia", SUBNATIONAL)

    def test_rejects_unknown_level(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Location level must be one of"):
            builder.open_artifact(tmp_path / "ethiopia.hdf", "Ethiopia", "regional")

        assert not (tmp_path / "ethiopia.hdf").exists()


class TestMakeArtifactsCli:
    @pytest.fixture
    def build_artifacts_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
        """Replace build_artifacts in the CLI with a stub that records its arguments."""
        calls: list[tuple] = []
        monkeypatch.setattr(cli, "build_artifacts", lambda *args: calls.append(args))
        return calls

    @pytest.mark.parametrize("flags", [[], ["--national", "--subnational"]])
    def test_requires_exactly_one_level_flag(
        self, build_artifacts_calls: list[tuple], flags: list[str]
    ) -> None:
        result = CliRunner().invoke(cli.make_artifacts, ["-l", "Ethiopia", *flags])

        assert result.exit_code == 2
        assert "Pass exactly one of --national and --subnational" in result.output
        assert build_artifacts_calls == []

    @pytest.mark.parametrize(
        "flag, location_level", [("--national", NATIONAL), ("--subnational", SUBNATIONAL)]
    )
    def test_passes_location_level(
        self, build_artifacts_calls: list[tuple], flag: str, location_level: str
    ) -> None:
        result = CliRunner().invoke(cli.make_artifacts, ["-l", "Ethiopia", flag])

        assert result.exit_code == 0, result.output
        [args] = build_artifacts_calls
        bound = inspect.signature(make_artifacts.build_artifacts).bind(*args)
        assert bound.arguments["location"] == "Ethiopia"
        assert bound.arguments["location_level"] == location_level


class TestBuildArtifacts:
    @pytest.fixture
    def build_single_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[inspect.BoundArguments]:
        """Run build_artifacts off the cluster and record the build_single calls."""
        calls: list[inspect.BoundArguments] = []
        signature = inspect.signature(make_artifacts.build_single)

        def _build_single(*args: Any, **kwargs: Any) -> None:
            calls.append(signature.bind(*args, **kwargs))

        monkeypatch.setattr(make_artifacts, "running_from_cluster", lambda: False)
        monkeypatch.setattr(make_artifacts, "build_single", _build_single)
        return calls

    @pytest.mark.parametrize("location_level", [NATIONAL, SUBNATIONAL])
    def test_writes_to_level_directory(
        self,
        tmp_path: Path,
        build_single_calls: list[inspect.BoundArguments],
        location_level: str,
    ) -> None:
        make_artifacts.build_artifacts(
            location="Ethiopia",
            output_dir=str(tmp_path),
            append=False,
            replace_keys=(),
            verbose=0,
            location_level=location_level,
        )

        [call] = build_single_calls
        assert call.arguments["location"] == "Ethiopia"
        assert call.arguments["output_dir"] == tmp_path / location_level
        assert call.arguments["location_level"] == location_level
        assert list(tmp_path.iterdir()) == [tmp_path / location_level]
