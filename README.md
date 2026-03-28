# DANCE: Dynamic Associative Network for Cluster Emergence

Implementation of the DANCE algorithm, as described in:

> **Dancing Between Phases: Self-Organized Learning Transitions in Competing Associative Networks**
> Saleh Sargolzaei and Luis Rueda
> *IEEE International Joint Conference on Neural Networks (IJCNN), 2026*
> *IEEE World Congress on Computational Intelligence (WCCI), 2026*

DANCE is a clustering algorithm based on competing Hopfield networks that exhibits emergent phase transitions from exploration to refinement without explicit scheduling.

## Overview

DANCE processes data points sequentially, maintaining prototype vectors in an ensemble of parallel Hopfield networks. For each new data point, a candidate network competes with existing prototype networks through energy minimization. The algorithm decides whether to create a new cluster, update an existing prototype, or reject the point based on softmax confidence and entropy thresholds.

The adaptive repulsion parameter $\lambda_t = \frac{2}{L_t^2 \times \text{mult}}$ naturally creates a two-phase learning behavior:
- **Exploration phase** (small network): strong repulsion drives new cluster creation
- **Refinement phase** (large network): weak repulsion favors prototype updates

## Repository Structure

```
dance-repo/
├── dance.py               # Core algorithm: DANCE and KernelizedDanceForFMNIST
├── utils.py               # Dataset loaders, evaluation metrics, visualization utilities
├── evaluate.py            # Reproduce Table 1: clustering performance across all datasets
├── energy_experiment.py   # Reproduce Figures 1-2: energy landscape and phase transition analysis
├── energy_viz.py          # Visualization functions for energy and phase transition plots
├── competition_viz.py     # Reproduce Figure 3: prototype competition dynamics
├── environment.yaml       # Conda environment specification
└── README.md
```

## Setup

All dependencies are listed in `environment.yaml`. To create the environment:

```bash
conda env create -f environment.yaml
conda activate dance
```

## Reproducing Results

### Table 1: Clustering Performance

```bash
python evaluate.py
```

This runs DANCE on all four datasets (Zoo, MicePE, MNIST, Fashion-MNIST) with the tuned hyperparameters reported in the paper. Results are saved to `results.csv` and t-SNE visualizations are generated for each dataset.

### Figures 1-2: Phase Transition and Energy Landscape Analysis

```bash
python energy_experiment.py
```

This runs DANCE with energy tracking on MNIST and generates:
- `energy_landscape.png` (Figure 2): energy evolution, cluster count, repulsion parameter, decision distribution
- `phase_transition.png` (Figure 1): cluster growth rate, decision confidence, phase detection

To generate figures for other datasets, modify the dataset loading section in `energy_experiment.py`.

### Figure 3: Prototype Competition Dynamics

```bash
python competition_viz.py
```

This tracks how prototype overlaps evolve during Hopfield network updates, showing the winner-take-all competition dynamics.

## Datasets

| Dataset | Samples | Features | Classes | Source |
|---------|---------|----------|---------|--------|
| Zoo | 101 | 16 | 7 | [UCI / Kaggle](https://www.kaggle.com/datasets/uciml/zoo-animal-classification) |
| MicePE | 1,080 | 80 | 8 | [Kaggle](https://www.kaggle.com/datasets/ruslankl/mice-protein-expression) |
| MNIST | 60,000 | 784 | 10 | [torchvision](https://pytorch.org/vision/stable/datasets.html#mnist) |
| Fashion-MNIST | 1,000 (train) / 10,000 (test) | 784 | 10 | [torchvision](https://pytorch.org/vision/stable/datasets.html#fashion-mnist) |

Zoo and MicePE are downloaded automatically via `kagglehub` (requires Kaggle API credentials). MNIST and Fashion-MNIST are downloaded via `torchvision`.

## Hyperparameters

| Dataset | mult | H | beta_inv | tau | lr | entropy_threshold | updates |
|---------|------|---|----------|-----|-----|-------------------|---------|
| Zoo | 1.0 | 50 | 0.39 | 0.65 | 3.10 | inf | 1 |
| MicePE | 0.78 | 0.7 | 0.08 | 0.8 | 1.3 | 0.95 | 1 |
| MNIST | 0.9225 | 1.2 | 0.08 | 0.7 | 0.8 | 0.90 | 1 |
| F-MNIST | 0.1 | 1.2 | 0.08 | 0.75 | 0.1 | - | 7 |

Fashion-MNIST uses `KernelizedDanceForFMNIST` with polynomial order `p=3`.

## Citation

```bibtex
@inproceedings{sargolzaei2026dance,
  title={Dancing Between Phases: Self-Organized Learning Transitions in Competing Associative Networks},
  author={Sargolzaei, Saleh and Rueda, Luis},
  booktitle={International Joint Conference on Neural Networks (IJCNN)},
  year={2026},
  organization={IEEE}
}
```

## Acknowledgments

This research work has been partially supported by the Natural Sciences and Engineering Research Council of Canada, NSERC, and the Vector Institute for Artificial Intelligence.
