import click
from loguru import logger
from vivarium.engine.framework.utilities import handle_exceptions
from vivarium.engine.interface.cli_tools import verbose_option

from vivarium_gates_nutrition_optimization_child.constants import metadata, paths
from vivarium_gates_nutrition_optimization_child.tools import (
    build_artifacts,
    configure_logging_to_terminal,
)


@click.command()
@click.option(
    "-l",
    "--location",
    default="all",
    show_default=True,
    type=click.Choice(metadata.LOCATIONS + ["all"]),
    help=(
        "Location for which to make an artifact. Note: prefer building archives on the cluster.\n"
        'If you specify location "all" you must be on a cluster node.'
    ),
)
@click.option(
    "--national",
    "build_national",
    is_flag=True,
    help="Build artifacts with national data. Pass this or --subnational.",
)
@click.option(
    "--subnational",
    "build_subnational",
    is_flag=True,
    help="Build artifacts with subnational data. Pass this or --national.",
)
@click.option(
    "-o",
    "--output-dir",
    default=str(paths.ARTIFACT_ROOT),
    show_default=True,
    type=click.Path(),
    help=(
        "Specify an output directory. The artifacts go to its 'national' or "
        "'subnational' subdirectory."
    ),
)
@click.option(
    "-a", "--append", is_flag=True, help="Append to the artifact instead of overwriting."
)
@click.option("-r", "--replace-keys", multiple=True, help="Specify keys to overwrite")
@click.option(
    "--resume",
    is_flag=True,
    help=(
        "Resume the previous '-l all' build in the output directory, rerunning only "
        "the locations that did not finish. Applies to on-cluster '-l all' builds only."
    ),
)
@verbose_option(help="Configure logging verbosity.")
@click.option(
    "--pdb",
    "with_debugger",
    is_flag=True,
    help="Drop into python debugger if an error occurs.",
)
def make_artifacts(
    location: str,
    output_dir: str,
    append: bool,
    replace_keys: tuple[str, ...],
    resume: bool,
    verbose: int,
    with_debugger: bool,
    build_national: bool,
    build_subnational: bool,
) -> None:
    if build_national == build_subnational:
        raise click.UsageError("Pass exactly one of --national and --subnational.")
    location_level = (
        metadata.LOCATION_LEVELS.NATIONAL
        if build_national
        else metadata.LOCATION_LEVELS.SUBNATIONAL
    )
    configure_logging_to_terminal(verbose)
    main = handle_exceptions(build_artifacts, logger, with_debugger=with_debugger)
    main(
        location,
        output_dir,
        append or replace_keys,
        replace_keys,
        verbose,
        location_level,
        resume,
    )
