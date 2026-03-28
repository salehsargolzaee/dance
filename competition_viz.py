# competition_viz.py
import numpy as np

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
        "tau": 0.65,
        "lr": 0.8,
        "entropy_threshold": 0.90,
        "n_updates": 1,
    },
}


def visualize_prototype_competition(competition_data, idx=0, img_shape=(28, 28)):
    """
    Visualize network competition for a specific data point with a cleaner layout
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize
    import matplotlib.gridspec as gridspec

    data = competition_data[idx]
    n_protos = data["pre_K"]

    # Create figure with GridSpec for more flexible layout
    fig = plt.figure(figsize=(16, 12))

    # Create a flexible grid layout
    gs = gridspec.GridSpec(4, 4, figure=fig, height_ratios=[1, 1, 1.5, 1.5])

    # Title
    fig.suptitle(
        f"Prototype Competition: Point {data['point_idx']} - {data['decision'].title()}",
        fontsize=16,
        y=0.98,
    )

    # 1. Left panel: Input and candidate states
    gs_left = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[0:2, 0:2])

    # Input data point
    ax_input = fig.add_subplot(gs_left[0, 0])
    ax_input.imshow(data["data_point"].reshape(img_shape), cmap="gray")
    ax_input.set_title("Input Data Point")
    ax_input.axis("off")

    # Initial candidate state
    ax_init = fig.add_subplot(gs_left[1, 0])
    candidate_idx = data["states_sequence"][0].shape[0] - 1
    ax_init.imshow(
        data["states_sequence"][0][candidate_idx].reshape(img_shape), cmap="gray"
    )
    ax_init.set_title("Initial Candidate")
    ax_init.axis("off")

    # Final candidate state
    ax_final = fig.add_subplot(gs_left[1, 1])
    ax_final.imshow(
        data["states_sequence"][-1][candidate_idx].reshape(img_shape), cmap="gray"
    )
    ax_final.set_title("Final Candidate")
    ax_final.axis("off")

    # Update result
    ax_result = fig.add_subplot(gs_left[2, :])
    if data["decision"] == "new_cluster":
        ax_result.text(
            0.5,
            0.5,
            f"New Cluster Created\nConfidence: {data['confidence']:.3f}",
            fontsize=14,
            ha="center",
            va="center",
        )
    elif data["decision"] == "update_existing":
        # Find which prototype changed the most
        diff = np.sum(np.abs(data["post_memories"] - data["pre_memories"]), axis=1)
        updated_idx = np.argmax(diff)
        ax_result.text(
            0.5,
            0.5,
            f"Prototype {updated_idx+1} Updated\nConfidence: {data['confidence']:.3f}",
            fontsize=14,
            ha="center",
            va="center",
        )
    else:
        ax_result.text(
            0.5,
            0.5,
            f"Point Rejected\nEntropy: {data['entropy']:.3f}",
            fontsize=14,
            ha="center",
            va="center",
        )
    ax_result.axis("off")

    # 2. Right panel: Existing prototypes in a scrollable grid
    gs_right = gridspec.GridSpecFromSubplotSpec(
        n_protos // 2 + n_protos % 2, 2, subplot_spec=gs[0:2, 2:4]
    )

    for k in range(n_protos):
        row, col = k // 2, k % 2
        ax = fig.add_subplot(gs_right[row, col])
        ax.imshow(data["pre_memories"][k].reshape(img_shape), cmap="gray")
        ax.set_title(f"Prototype {k+1}")
        ax.axis("off")

    # 3. Bottom left: Competition dynamics
    ax_overlaps = fig.add_subplot(gs[2, :])

    # Plot overlap between candidate and each prototype
    for k in range(data["pre_K"]):
        overlaps = [seq[candidate_idx, k] for seq in data["overlap_sequence"]]
        ax_overlaps.plot(overlaps, marker="o", label=f"Overlap with Proto {k+1}")

    ax_overlaps.set_xlabel("Update Step")
    ax_overlaps.set_ylabel("Overlap")
    ax_overlaps.set_title("Competition Dynamics")
    ax_overlaps.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax_overlaps.grid(True, alpha=0.3)

    # 4. Bottom panels: Network competition matrix and difference
    ax_network = fig.add_subplot(gs[3, 0:2])

    # Final network-prototype overlaps matrix
    last_overlaps = data["overlap_sequence"][-1]
    im = ax_network.imshow(last_overlaps, cmap="viridis")
    ax_network.set_title("Final Network-Prototype Overlaps")
    ax_network.set_xlabel("Prototype Index")
    ax_network.set_ylabel("Network Index")
    cbar = plt.colorbar(im, ax=ax_network)
    cbar.set_label("Overlap Magnitude")

    # If update happened, show difference
    if data["decision"] == "update_existing":
        ax_diff = fig.add_subplot(gs[3, 2:4])
        diff = np.sum(np.abs(data["post_memories"] - data["pre_memories"]), axis=1)
        updated_idx = np.argmax(diff)
        diff_img = (
            data["post_memories"][updated_idx] - data["pre_memories"][updated_idx]
        )

        # Get max magnitude for symmetric colormap
        vmax = max(abs(diff_img.min()), abs(diff_img.max()))
        norm = Normalize(vmin=-vmax, vmax=vmax)
        im_diff = ax_diff.imshow(
            diff_img.reshape(img_shape), cmap="coolwarm", norm=norm
        )
        ax_diff.set_title(f"Prototype {updated_idx+1} Update Difference")
        ax_diff.axis("off")

        # Add colorbar with detailed explanation
        cbar_diff = plt.colorbar(im_diff, ax=ax_diff)
        cbar_diff.set_label("Change (Blue: Negative, Red: Positive)")

    plt.tight_layout()
    fig.subplots_adjust(top=0.94)
    return fig


def run_competition_experiment():
    """Run prototype competition visualization experiment"""
    from dance import DANCE
    from utils import get_MNIST, get_zoo, get_micepe
    import numpy as np
    import matplotlib.pyplot as plt

    # Load smaller subset for faster computation
    print("Loading MNIST dataset for competition analysis...")
    X, y = get_MNIST(num_samples=200, operation="binary", seed=20)
    print(f"Loaded {len(X)} samples")

    # Configure DANCE with same parameters
    dance_model = DANCE(**dance_hyperparams["MNIST"])

    # Track competition
    print("Tracking prototype competition...")
    competition_data = dance_model.track_prototype_competition(X, sample_points=30)
    print(f"Captured competition data for {len(competition_data)} points")

    # Save competition data
    np.save("dance_competition_data.npy", competition_data)
    print("Saved competition data to dance_competition_data.npy")

    # Visualize a few interesting examples
    print("Generating visualizations...")

    # Indices for different kinds of points
    creation_idx = -1
    update_idx = -1

    # Find examples of different decisions
    for i, data in enumerate(competition_data):
        if data["decision"] == "new_cluster" and creation_idx == -1:
            creation_idx = i
        elif data["decision"] == "update_existing" and update_idx == -1:
            update_idx = i

    # Generate visualizations for each type of decision
    if creation_idx >= 0:
        fig1 = visualize_prototype_competition(competition_data, creation_idx)
        fig1.savefig("competition_new_cluster.png", dpi=200)

    if update_idx >= 0:
        fig2 = visualize_prototype_competition(competition_data, update_idx)
        fig2.savefig("competition_update.png", dpi=200)

    # Show all points
    for i in range(len(competition_data)):
        fig = visualize_prototype_competition(competition_data, i)
        fig.savefig(f"competition_point_{i}.png", dpi=200)

    print("Competition visualizations saved.")
    print("Experiment complete!")


def create_competition_dynamics_plot(competition_data, idx=0, save_path=None):
    """
    Create a clean, paper-friendly version of just the competition dynamics
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import matplotlib as mpl

    # Set better default styles for paper
    plt.rcParams.update(
        {
            "font.size": 14,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 2,
            "lines.linewidth": 3,
            "xtick.major.width": 2,
            "ytick.major.width": 2,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
        }
    )

    data = competition_data[idx]
    candidate_idx = data["states_sequence"][0].shape[0] - 1

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(5.5, 4))

    # Enhanced color palette with better contrast
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ]

    # Get overlap values - truncate to just start and end points for clarity
    proto_lines = []
    proto_values = []

    for k in range(data["pre_K"]):
        overlaps = [seq[candidate_idx, k] for seq in data["overlap_sequence"]]
        # Only plot the start (0) and end (1) points for clarity
        x_points = [0, 1]  # Integer update steps only
        y_points = [overlaps[0], overlaps[-1]]

        (line,) = ax.plot(
            x_points,
            y_points,
            marker="o",
            markeredgecolor="black",
            markeredgewidth=1.0,
            color=colors[k % len(colors)],
            label=f"Proto {k+1}",
            solid_capstyle="round",
        )

        proto_lines.append(line)
        proto_values.append(
            (k + 1, y_points[-1])
        )  # store prototype number and final value

    # Sort prototypes by final overlap value for better legend organization
    proto_values.sort(key=lambda x: x[1], reverse=True)
    sorted_handles = []
    sorted_labels = []

    for proto_num, _ in proto_values:
        idx = proto_num - 1  # Convert to 0-based index
        sorted_handles.append(proto_lines[idx])
        sorted_labels.append(f"Proto {proto_num}")

    # Add light grid only on y-axis
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Set integer ticks on x-axis
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Initial", "Final"])

    # Bold labels
    ax.set_xlabel("Update Step", fontweight="bold")
    ax.set_ylabel("Overlap with Prototypes", fontweight="bold")
    ax.set_title("Competition Dynamics", fontweight="bold")

    # Move legend outside the plot area to the right
    ax.legend(
        sorted_handles,
        sorted_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        framealpha=0.9,
        ncol=1,
        fontsize=12,
    )

    # Adjust y-axis limits for better visualization
    ymin = min([v[1] for v in proto_values]) - 0.01
    ymax = max([v[1] for v in proto_values]) + 0.01
    ax.set_ylim(ymin, ymax)

    # Tighten layout but allow extra space on the right for the legend
    plt.tight_layout()
    plt.subplots_adjust(right=0.75)  # Make room for legend on the right

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved competition dynamics to {save_path}")

    return fig


def create_competition_two_panel_figure(competition_data, idx=0, save_path=None):
    """
    Create a two-panel figure with competition dynamics and prototype difference
    with legend outside the plot
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import matplotlib as mpl
    from matplotlib.colors import Normalize

    # Set better default styles for paper
    plt.rcParams.update(
        {
            "font.size": 12,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 1.5,
            "lines.linewidth": 2.5,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
        }
    )

    data = competition_data[idx]
    candidate_idx = data["states_sequence"][0].shape[0] - 1
    img_shape = (28, 28)  # For MNIST

    # Create figure with two panels
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9, 4), gridspec_kw={"width_ratios": [1.3, 1]}
    )

    # --- First panel: Competition dynamics ---
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ]

    proto_lines = []
    proto_values = []

    for k in range(data["pre_K"]):
        overlaps = [seq[candidate_idx, k] for seq in data["overlap_sequence"]]
        x_points = [0, 1]  # Integer update steps only
        y_points = [overlaps[0], overlaps[-1]]

        (line,) = ax1.plot(
            x_points,
            y_points,
            marker="o",
            markeredgecolor="black",
            markeredgewidth=1.0,
            color=colors[k % len(colors)],
            label=f"Proto {k+1}",
        )

        proto_lines.append(line)
        proto_values.append((k + 1, y_points[-1]))

    # Sort prototypes by final value
    proto_values.sort(key=lambda x: x[1], reverse=True)
    winning_proto = proto_values[0][0]

    # Format first panel
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Initial", "Final"])
    ax1.set_xlabel("Update Step", fontweight="bold")
    ax1.set_ylabel("Overlap with Prototypes", fontweight="bold")
    ax1.set_title("Competition Dynamics", fontweight="bold")

    # Adjust y-axis limits
    ymin = min([v[1] for v in proto_values]) - 0.01
    ymax = max([v[1] for v in proto_values]) + 0.01
    ax1.set_ylim(ymin, ymax)

    # Add legend outside the plot with all prototypes
    sorted_handles = [proto_lines[p - 1] for p, _ in proto_values]
    sorted_labels = [f"Proto {p}" for p, _ in proto_values]
    ax1.legend(
        sorted_handles,
        sorted_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        framealpha=0.9,
        fontsize=10,
    )

    # --- Second panel: Prototype update difference ---
    if data["decision"] == "update_existing":
        # Find which prototype was updated
        diff = np.sum(np.abs(data["post_memories"] - data["pre_memories"]), axis=1)
        updated_idx = np.argmax(diff)
        diff_img = (
            data["post_memories"][updated_idx] - data["pre_memories"][updated_idx]
        )

        # Get max magnitude for symmetric colormap
        vmax = max(abs(diff_img.min()), abs(diff_img.max()))
        norm = Normalize(vmin=-vmax, vmax=vmax)

        # Show the update difference
        im = ax2.imshow(diff_img.reshape(img_shape), cmap="coolwarm", norm=norm)
        ax2.set_title(f"Update Difference", fontweight="bold")
        ax2.axis("off")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax2, orientation="vertical", shrink=0.8)
        cbar.set_label("Pixel Change", fontsize=10, fontweight="bold")
    else:
        # If no update occurred, show a message
        ax2.text(
            0.5,
            0.5,
            "No prototype update",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
        )
        ax2.axis("off")

    # Adjust layout to make room for the legend
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.5)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved competition two-panel figure to {save_path}")

    return fig


if __name__ == "__main__":
    run_competition_experiment()
    # competition_data = np.load("dance_competition_data.npy", allow_pickle=True)
    # create_competition_two_panel_figure(
    #     competition_data, idx=28, save_path="competition_dynamics_paper.png"
    # )
