# energy_experiment.py

from dance import DANCE
from utils import get_MNIST, get_zoo, get_micepe
import matplotlib.pyplot as plt
import numpy as np
import time

dance_hyperparams = {
    "Zoo": {
        "H": 50,
        "mult": 1.0,
        "beta_inv": 0.39,
        "tau": 0.65,
        "lr": 3.10,
        "entropy_threshold": float("inf"),
        "n_updates": 1,
    },
    "MicePE": {
        "H": 0.7,
        "mult": 0.78,
        "beta_inv": 0.08,
        "tau": 0.8,
        "lr": 1.3,
        "entropy_threshold": 0.95,
        "n_updates": 1,
    },
    "MNIST": {
        "H": 1.2,
        "mult": 0.9225,
        "beta_inv": 0.08,
        "tau": 0.66,
        "lr": 0.8,
        "entropy_threshold": 0.90,
        "n_updates": 1,
    },
}

# Import our visualization functions
from energy_viz import (
    plot_energy_landscape,
    plot_phase_transition,
    plot_update_dynamics,
)

# Set up experiment parameters
print("Loading MNIST dataset...")
X, y = get_MNIST(
    num_samples=1000, operation="binary", seed=0
)  # Using smaller sample for faster experiment
print(f"Loaded {len(X)} samples")

# print("Loading MicePE dataset...")
# X, y = get_micepe()  # Using smaller sample for faster experiment
# print(f"Loaded {len(X)} samples")

# Configure DANCE model with parameters for MNIST
dance_model = DANCE(**dance_hyperparams["MNIST"])

# Run clustering with tracking
print("Running DANCE clustering with energy tracking...")
start_time = time.time()
trajectory = dance_model.cluster_with_tracking(X)
end_time = time.time()
print(f"Clustering completed in {end_time - start_time:.2f} seconds")
print(f"Final cluster count: {dance_model.K}")

# Save trajectory data
np.save("dance_energy_trajectory.npy", trajectory)
print("Saved trajectory data to dance_energy_trajectory.npy")

# Generate visualizations
print("Generating visualizations...")

# 1. Overall energy landscape
fig1 = plot_energy_landscape(trajectory)
fig1.savefig("energy_landscape.png", dpi=150)

# 2. Phase transition analysis
fig2 = plot_phase_transition(
    trajectory, window_size=10, tau=dance_model.tau
)  # Pass the threshold parameter
fig2.savefig("phase_transition.png", dpi=150)

# 3. Update dynamics for selected points
fig3 = plot_update_dynamics(trajectory)
fig3.savefig("update_dynamics.png", dpi=150)

print("Visualizations saved.")
print("Experiment complete!")
