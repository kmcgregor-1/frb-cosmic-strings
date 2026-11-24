# Cosmic String Wake Simulation

## Setup

From a Linux terminal, load Python and create the virtual environment:

```bash
module load python/3.12.4
python --version  # Confirm it reports 3.12.4
python -m venv ~/envs/zdm
source ~/envs/zdm/bin/activate
python -m pip install --upgrade pip
```

Install the local `zdm` checkout and the simulator's scientific dependencies:

```bash
python -m pip install -e ~/cosmic-strings/zdm
python -m pip install numpy pandas scipy
```

In a new terminal session, load the Python module and reactivate the environment:

```bash
module load python/3.12.4
source ~/envs/zdm/bin/activate
```

`module load` is for systems that use environment modules; omit it if Python 3.12.4 is already available directly.

## Scripts

### `cosmic_string_simulator.py`

Samples a survey-selected FRB population using `zdm`, then injects a
face-on cosmic-string wake. It calculates wake geometry, dispersion measure and scattering, and applies a toy detection-retention rule.

Run it from the project directory:

```bash
cd ~/cosmic-strings
python cosmic_string_simulator.py
```

The script saves all simulated sources, including rejected sources, to `simulations/cosmic_string_results.csv`. The `detected` column identifies retained sources.

### `simulate_and_search_wake.py`

Performs a simulation and searches for the wake using the permutation test.

## Notebook

`notebooks/wake_analysis.ipynb` contains wake analysis.