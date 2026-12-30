===============================
vivarium_gates_nutrition_optimization_child
===============================

Research repository for the vivarium_gates_nutrition_optimization_child project.

.. contents::
   :depth: 1

Installation
------------

You will need ``conda`` to install all of this repository's requirements.
We recommend installing `Miniforge <https://github.com/conda-forge/miniforge>`_.

Once you have conda installed, you should open up your normal shell
(if you're on linux or OSX) or the ``git bash`` shell if you're on windows.

You'll then clone this repository and make the necessary environments.
The first step is to clone the repo::

  :~$ git clone https://github.com/ihmeuw/vivarium_gates_nutrition_optimization_child.git
  ...git will copy the repository from github and place it in your current directory...
  :~$ cd vivarium_gates_nutrition_optimization_child

There are two environment options: a **local conda environment** (for personal machines)
or a **shared environment on the cluster** with a lightweight venv wrapper.

To create or update an environment, use ``source environment.sh``. This will
automatically create the environment if it doesn't exist, or update it if it
is stale.

**Local conda environment** (default)::

  :~$ source environment.sh
  ...creates/activates the simulation conda environment...
  :~$ source environment.sh -t artifact
  ...creates/activates the artifact conda environment...

To deactivate a local conda environment, run ``conda deactivate``.

**Shared environment on the cluster** (recommended for cluster development)::

  :~$ source environment.sh -s
  ...creates/activates a venv overlay on the shared simulation environment...
  :~$ source environment.sh -s -t artifact
  ...creates/activates a venv overlay on the shared artifact environment...

To deactivate a shared cluster environment, run ``deactivate``.

Additional options are available; pass the ``-h`` flag to see them
(e.g. ``-f`` to force a rebuild, ``-l`` to install git lfs).

Alternatively, users can manually create conda environments as follows::

  :~$ conda create --name=vivarium_gates_nutrition_optimization_child_simulation python=3.11 git git-lfs
  ...conda will download python and base dependencies...
  :~$ conda activate vivarium_gates_nutrition_optimization_child_simulation
  (vivarium_gates_nutrition_optimization_child_simulation) :~$ pip install -e .[dev]
  ...pip will install vivarium and other requirements...
  (vivarium_gates_nutrition_optimization_child_simulation) :~$ conda deactivate
  :~$ conda create --name=vivarium_gates_nutrition_optimization_child_artifact python=3.11 git git-lfs
  ...conda will download python and base dependencies...
  :~$ conda activate vivarium_gates_nutrition_optimization_child_artifact
  (vivarium_gates_nutrition_optimization_child_artifact) :~$ pip install -e .[data]
  ...pip will install vivarium and other requirements...

Supported Python versions: 3.11

Note the ``-e`` flag that follows pip install. This will install the python
package in-place, which is important for making the model specifications later.

Vivarium uses the Hierarchical Data Format (HDF) as the backing storage
for the data artifacts that supply data to the simulation. You may not have
the needed libraries on your system to interact with these files, and this is
not something that can be specified and installed with the rest of the package's
dependencies via ``pip``. If you encounter HDF5-related errors, you should
install hdf tooling from within your environment like so::

  (vivarium_gates_nutrition_optimization_child) :~$ conda install hdf5

The ``(vivarium_gates_nutrition_optimization_child)`` that precedes your shell prompt will probably show
up by default, though it may not.  It's just a visual reminder that you
are installing and running things in an isolated programming environment
so it doesn't conflict with other source code and libraries on your
system.


Usage
-----

You'll find six directories inside the main
``src/vivarium_gates_nutrition_optimization_child`` package directory:

- ``artifacts``

  This directory contains all input data used to run the simulations.
  You can open these files and examine the input data using the vivarium
  artifact tools.  A tutorial can be found at https://vivarium.readthedocs.io/en/latest/tutorials/artifact.html#reading-data

- ``components``

  This directory is for Python modules containing custom components for
  the vivarium_gates_nutrition_optimization_child project. You should work with the
  engineering staff to help scope out what you need and get them built.

- ``data``

  If you have **small scale** external data for use in your sim, it can live here.
  This is almost certainly not the right place for data, so make sure there's not
  a better place to put it first.

- ``model_specifications``

  This directory should hold all model specifications and branch files
  associated with the project.

- ``tools``

  This directory hold Python files used to run scripts used to prepare input
  data or process outputs.


Running Simulations
-------------------

You can run your simulation from the command line. 
With your conda environment active, you can run with, e.g.::

   (vivarium_gates_nutrition_optimization_child) :~$ simulate run -vvv /<REPO_INSTALLATION_DIRECTORY>/vivarium_gates_nutrition_optimization_child/src/vivarium_gates_nutrition_optimization_child/model_specifications/model_spec.yaml -o /FILE/PATH/TO/SAVE/RESULTS -i src/vivarium_gates_nutrition_optimization_child/artifacts/<LEVEL>/<COUNTRY_TO_RUN_IN>.hdf

``<LEVEL>`` is ``national`` or ``subnational``, the level the artifact was built with.

The ``population.subnational`` configuration key must fit the artifact. The
simulation checks it at setup.

.. list-table::
   :header-rows: 1

   * - Artifact
     - ``population.subnational``
     - Results
   * - National
     - ``None`` (the default)
     - National
   * - Subnational
     - ``'All'``
     - National. Simulants are spread over the subnationals by population share.
   * - Subnational
     - The name of one subnational of the artifact
     - For that subnational

A subnational artifact lists its subnationals in its ``population.subnational_locations`` key.

The births come from a maternal model run. ``input_data.fertility_input_data_paths``
in the model spec maps each lowercase country name to the ``results`` folder of
that run. The simulation reads the entry for the country of the artifact. Each
input draw and random seed of a child run must be one that the maternal run
used. When the maternal model is run again, update the country's entry.

The simulation runs one country at a time: the country of the artifact. Artifact
file names use the lowercase country name, for example ``ethiopia.hdf``.

The ``-vvv`` flag will log verbosely, so you will get log messages every time
step. For more ways to run simulations, see the tutorials at
https://vivarium.readthedocs.io/en/latest/tutorials/running_a_simulation/index.html
and https://vivarium.readthedocs.io/en/latest/tutorials/exploration.html


Input data
----------

The model uses GBD 2023 input data. The GBD 2021 input files are kept for
reference in ``archive/gbd_2021``. The model does not read them.

Most inputs come from GBD at the level of the artifact. Four inputs come from
files instead, and each has a national and a subnational version. Each version
is in a ``national`` or ``subnational`` folder, the same layout as the
artifacts. A national artifact reads the national version, and a subnational
artifact reads the subnational version. A subnational artifact build stops with
an error if its subnational file does not exist. Inputs with only one version,
used at both levels, have no level folder.

In the table, ``<level>`` is ``national`` or ``subnational``, ``<name>`` is the
lowercase national location name, for example ``kenya``, and ``<id>`` is the
national GBD location id, for example ``180``. ``DATA`` is
``src/vivarium_gates_nutrition_optimization_child/data/raw`` and ``CLUSTER`` is
``/mnt/team/simulation_science/pub/models/vivarium_gates_nutrition_optimization_child/raw_data``.

.. list-table::
   :header-rows: 1

   * - Input
     - File
   * - Wasting transition rates
     - ``DATA/wasting_transition_rates/<level>/<name>.csv``
   * - Underweight exposure
     - ``CLUSTER/underweight_exp/<level>/<id>.csv``
   * - CGF PAFs
     - ``CLUSTER/cgf_pafs/<level>/<id>.csv``
   * - SQ-LNS effects
     - ``DATA/sqlns_effects/<level>/sqlns_effects.csv``

A subnational file has the format of the GBD 2021 subnational file for the
same input in ``archive/gbd_2021`` or in
``CLUSTER/archive/gbd_2021/<input>/<id>_subnational_GBD2021.csv``.
Its rows name each subnational by its GBD location id in a ``location_id``
column, or by its GBD location name in a ``location`` column. It must have rows
for every most-detailed subnational of the country in the GBD 2023 location
hierarchy. The GBD 2021 files do not meet this: for example, GBD 2023 splits the
Ethiopian subnational Southern Nations, Nationalities, and Peoples into Sidama,
South West, and Southern Nations, Nationalities, and Peoples with a new location
id. The SQ-LNS file must also have an ``effect_size`` column.

A subnational simulation also reads two files, with one row per subnational.
A run with ``population.subnational: 'All'`` reads the population share of
each subnational from ``DATA/subnational_percentages.csv``. A targeted SQ-LNS
scenario reads the targeted subnationals from ``DATA/sqlns_targeting_ghi.csv``.
The GBD 2021 versions are in ``archive/gbd_2021/data/raw``.


Regenerating the LBWSG PAFs
---------------------------

The artifact's LBWSG PAF key is read from
``src/vivarium_gates_nutrition_optimization_child/data/lbwsg_paf_outputs/<LEVEL>/<location>.parquet``,
where ``<LEVEL>`` is the level of the artifact that the simulation ran on (``national``
or ``subnational``). These files come from the ``data/lbwsg_paf.yaml`` simulation.
It places a cohort aged 0 to 14 days on a fixed grid of birth weight and gestational
age inside each LBWSG category and computes PAF = (E[RR] - 1) / E[RR] for each sex
and neonatal age group, weighting the categories by the artifact's LBWSG exposure
for that sex and age group.

To regenerate a location's PAFs, run the simulation on the location's artifact
from the simulation environment on the cluster::

   psimulate run -P proj_simscience -m 3 -r 00:15:00 -i <ARTIFACT> -o <OUTPUT_DIR> \
       src/vivarium_gates_nutrition_optimization_child/data/lbwsg_paf.yaml \
       src/vivarium_gates_nutrition_optimization_child/data/lbwsg_paf_branches.yaml

The branches file runs input draws 0 to 249 with one seed. When psimulate
finishes it prints the run's results directory. Write that run's PAFs to the
location's tracked file, then commit the file. The location and its level are
read from the artifact the run used::

   python -m vivarium_gates_nutrition_optimization_child.data.lbwsg_paf_results <RESULTS_DIR>

Finally, rewrite the PAF key of the artifact from the artifact environment::

   make_artifacts -l <LOCATION> --<LEVEL> -o <ARTIFACT_DIR> -r risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction

``make_artifacts`` requires ``--national`` or ``--subnational``. It writes the
artifact to the ``national`` or ``subnational`` subdirectory of ``<ARTIFACT_DIR>``
and records the level in the artifact's ``population.location_level`` key.
A subnational artifact also records the GBD names of its subnationals in the
``population.subnational_locations`` key.
Pass the level the artifact was built with: an artifact cannot take data at
another level.

For a location with no PAF file yet, the artifact build stops at the PAF key.
The PAF key is built after every key the simulation reads, so run the
simulation on that incomplete artifact and commit its PAF file. The
``make_artifacts -r`` command above then writes the PAF key and builds the
keys that are still missing.