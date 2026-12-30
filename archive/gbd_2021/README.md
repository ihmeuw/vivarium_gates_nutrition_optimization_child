# GBD 2021 input data (archive)

This folder holds the model input files that were in the package before the
move to GBD 2023 (MIC-7929). The model does not read these files, and no test
covers them. They are kept for reference only.

The layout matches the old location of each file under
`src/vivarium_gates_nutrition_optimization_child/`. For example,
`data/raw/wasting_transition_rates/ethiopia.csv` here was
`src/vivarium_gates_nutrition_optimization_child/data/raw/wasting_transition_rates/ethiopia.csv`.

`git log --follow <file>` shows the history of a file from before the move.

`data/raw/baseline_ifa.csv` was not moved. The model still uses it for
GBD 2023.
