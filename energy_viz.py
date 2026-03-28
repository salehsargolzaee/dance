# energy_viz.py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def plot_energy_landscape(trajectory):
    """
    Plot overall energy landscape evolution optimized for paper visibility
    """
    import matplotlib as mpl

    # Increase default font sizes and line widths for better visibility
    mpl.rcParams["font.size"] = 14
    mpl.rcParams["axes.titlesize"] = 16
    mpl.rcParams["axes.labelsize"] = 14
    mpl.rcParams["xtick.labelsize"] = 12
    mpl.rcParams["ytick.labelsize"] = 12
    mpl.rcParams["axes.linewidth"] = 1.5
    mpl.rcParams["lines.linewidth"] = 2.5
    mpl.rcParams["legend.fontsize"] = 12
    mpl.rcParams["font.weight"] = "bold"
    mpl.rcParams["axes.titleweight"] = "bold"
    mpl.rcParams["axes.labelweight"] = "bold"

    # Create figure with better spacing
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    plt.subplots_adjust(hspace=0.3, wspace=0.3)  # More space between subplots

    # 1. Energy trajectory over time
    ax1 = axes[0, 0]
    ax1.plot(trajectory["energy"], "b-", linewidth=3)
    ax1.set_title("Energy Evolution", fontweight="bold")
    ax1.set_xlabel("Datapoints Processed", fontweight="bold")
    ax1.set_ylabel("Energy", fontweight="bold")
    ax1.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)
    ax1.grid(True, alpha=0.3)  # Light grid for better readability

    # 2. Cluster count over time
    ax2 = axes[0, 1]
    ax2.plot(trajectory["cluster_counts"], "r-", linewidth=3)
    ax2.set_title("Cluster Count Evolution", fontweight="bold")
    ax2.set_xlabel("Datapoints Processed", fontweight="bold")
    ax2.set_ylabel("Number of Clusters", fontweight="bold")
    ax2.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)
    ax2.grid(True, alpha=0.3)

    # 3. Lambda evolution
    ax3 = axes[1, 0]
    ax3.plot(trajectory["lambda_values"], "g-", linewidth=3)
    ax3.set_title("Repulsion Parameter (λ)", fontweight="bold")
    ax3.set_xlabel("Datapoints Processed", fontweight="bold")
    ax3.set_ylabel("λ Value", fontweight="bold")
    ax3.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)
    ax3.grid(True, alpha=0.3)

    # 4. Decision distribution
    ax4 = axes[1, 1]
    decisions = trajectory["decisions"]
    counts = {"new_cluster": 0, "update_existing": 0, "reject": 0}
    for d in decisions:
        if d in counts:
            counts[d] += 1

    # Improved color scheme for better contrast
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # Blue, orange, green
    ax4.bar(
        counts.keys(),
        counts.values(),
        color=colors,
        width=0.6,
        edgecolor="black",
        linewidth=1.5,
    )
    ax4.set_title("Decision Distribution", fontweight="bold")
    ax4.set_ylabel("Count", fontweight="bold")

    # Rotate labels if needed for legibility
    plt.setp(ax4.get_xticklabels(), rotation=10, ha="right", rotation_mode="anchor")
    ax4.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)

    # Add count values on top of bars
    for i, v in enumerate(counts.values()):
        ax4.text(
            i,
            v + (max(counts.values()) * 0.02),
            str(v),
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

    plt.tight_layout(pad=1.5)
    return fig


def plot_update_dynamics(trajectory, indices=None):
    """
    Visualize energy dynamics during updates for specific points
    Optimized for paper visibility
    """
    import matplotlib as mpl

    # Increase default font sizes and line widths
    mpl.rcParams["font.size"] = 14
    mpl.rcParams["axes.titlesize"] = 16
    mpl.rcParams["axes.labelsize"] = 14
    mpl.rcParams["xtick.labelsize"] = 12
    mpl.rcParams["ytick.labelsize"] = 12
    mpl.rcParams["axes.linewidth"] = 1.5
    mpl.rcParams["lines.linewidth"] = 2.5
    mpl.rcParams["lines.markersize"] = 8
    mpl.rcParams["font.weight"] = "bold"
    mpl.rcParams["axes.titleweight"] = "bold"
    mpl.rcParams["axes.labelweight"] = "bold"

    if indices is None:
        # Pick more evenly spaced representative points
        indices = [
            1,  # Early point (exploration)
            len(trajectory["update_energies"]) // 4,
            len(trajectory["update_energies"]) // 2,
            3 * len(trajectory["update_energies"]) // 4,
            len(trajectory["update_energies"]) - 1,  # Late point (refinement)
        ]

    # Create figure with better spacing between subplots
    fig, axes = plt.subplots(len(indices), 1, figsize=(8, 2.5 * len(indices)))
    plt.subplots_adjust(hspace=0.4)  # More space between subplots

    if len(indices) == 1:
        axes = [axes]

    for i, idx in enumerate(indices):
        energy_trace = trajectory["update_energies"][idx]
        decision = trajectory["decisions"][idx]
        confidence = trajectory["confidence"][idx]

        ax = axes[i]

        # Use clearer markers and thicker lines
        ax.plot(
            energy_trace,
            "bo-",
            linewidth=3,
            markersize=8,
            markerfacecolor="blue",
            markeredgecolor="black",
            markeredgewidth=1,
        )

        # Add clear phase label
        phase = (
            "Exploration"
            if idx < len(trajectory["update_energies"]) // 4
            else "Refinement"
        )
        title = f"Point {idx+1}: {decision.title()} (Confidence: {confidence:.3f})"

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Update Step", fontweight="bold")
        ax.set_ylabel("Energy", fontweight="bold")
        ax.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)

        # Add grid for easier reading
        ax.grid(True, alpha=0.3, linestyle="--")

        # Add arrow showing direction of energy change
        if len(energy_trace) > 1:
            direction = (
                "Increasing" if energy_trace[-1] > energy_trace[0] else "Decreasing"
            )
            color = "red" if direction == "Increasing" else "green"
            ax.annotate(
                direction,
                xy=(len(energy_trace) - 1, energy_trace[-1]),
                xytext=(
                    len(energy_trace) - 1,
                    energy_trace[-1] + (max(energy_trace) - min(energy_trace)) * 0.2,
                ),
                arrowprops=dict(facecolor=color, shrink=0.05, width=2, headwidth=10),
                ha="center",
                fontsize=12,
            )

    plt.tight_layout(pad=1.5)
    return fig


def plot_phase_transition(trajectory, window_size=10, tau=None, average_window=None):
    """
    Visualize phase transitions optimized for small figure sizes in academic papers.
    """
    from scipy import stats
    from scipy.signal import find_peaks
    import matplotlib as mpl

    # Increase default font sizes and line widths for better visibility
    mpl.rcParams["font.size"] = 14
    mpl.rcParams["axes.titlesize"] = 16
    mpl.rcParams["axes.labelsize"] = 14
    mpl.rcParams["xtick.labelsize"] = 12
    mpl.rcParams["ytick.labelsize"] = 12
    mpl.rcParams["axes.linewidth"] = 1.5
    mpl.rcParams["lines.linewidth"] = 2.5
    mpl.rcParams["lines.markersize"] = 8
    mpl.rcParams["legend.fontsize"] = 12
    mpl.rcParams["font.weight"] = "bold"
    mpl.rcParams["axes.titleweight"] = "bold"
    mpl.rcParams["axes.labelweight"] = "bold"

    # Ensure window_size is an integer
    window_size = int(window_size)

    if average_window is None:
        average_window = 2 * window_size
    else:
        average_window = int(average_window)

    # Compute new clusters per window with sliding window
    counts = trajectory["cluster_counts"]
    new_clusters = []
    x_points = []

    # Use overlapping windows with 75% overlap
    step_size = max(1, window_size // 4)

    for i in range(0, int(len(counts) - window_size), int(step_size)):
        new_clusters.append(counts[i + window_size] - counts[i])
        x_points.append(i + window_size // 2)

    # Statistical change-point detection
    transition_point, ci_low, ci_high = None, None, None

    if len(new_clusters) > 5:
        # 1. Smooth data to reduce noise
        smoothed = np.convolve(new_clusters, np.ones(3) / 3, mode="valid")

        # 2. Calculate derivative
        derivative = np.diff(smoothed)

        # 3. Find significant negative peaks (95% confidence)
        z_scores = stats.zscore(derivative)
        peaks, _ = find_peaks(-z_scores, height=1.96)

        if len(peaks) > 0:
            transition_idx = peaks[0]
            transition_point = x_points[transition_idx + 1]

            # Sensitivity analysis with multiple thresholds
            sensitivity_points = []
            thresholds = [1.5, 1.65, 1.8, 1.96, 2.1, 2.2]

            for thresh in thresholds:
                peaks_sens, _ = find_peaks(-z_scores, height=thresh)
                if len(peaks_sens) > 0:
                    sensitivity_points.append(x_points[peaks_sens[0] + 1])

            if len(sensitivity_points) > 1:
                ci_low, ci_high = min(sensitivity_points), max(sensitivity_points)
            else:
                window_half = window_size // 2
                ci_low = max(0, transition_point - window_half)
                ci_high = min(len(counts), transition_point + window_half)

    # Create figure with more white space between subplots
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    plt.subplots_adjust(hspace=0.3)  # Add more vertical space between subplots

    # 1. Plot cluster growth rate with clearer markers
    ax1 = axes[0]
    ax1.plot(x_points, new_clusters, "b-", linewidth=3.0, alpha=0.8)
    ax1.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)
    ax1.set_ylabel("New Clusters\nper Window", fontweight="bold")
    ax1.set_title("Cluster Growth Rate", fontweight="bold")

    # Make transition line thicker and more visible
    if transition_point:
        ax1.axvline(
            x=transition_point,
            color="r",
            linestyle="-",
            linewidth=3.0,
            label=f"Transition at {transition_point}",
        )
        ax1.fill_betweenx(
            [min(new_clusters), max(new_clusters)],
            ci_low,
            ci_high,
            color="r",
            alpha=0.25,  # Increased opacity
        )
        # Simpler legend to save space
        ax1.legend(loc="best", frameon=True, framealpha=0.9)

    # 2. Plot confidence values with more visible points
    ax2 = axes[1]
    confidence = trajectory["confidence"]

    # Larger scatter points with stronger outline
    ax2.scatter(
        range(1, len(confidence) + 1),
        confidence,
        c="b",
        s=20,
        alpha=0.7,
        edgecolors="darkblue",
        linewidths=0.5,
    )

    # Bolder trend line
    from scipy.ndimage import gaussian_filter1d

    x_density = np.linspace(1, len(confidence), 500)  # Reduced points for smoother line
    confidence_smooth = gaussian_filter1d(confidence, sigma=len(confidence) / 40)
    confidence_smooth = np.interp(
        x_density, range(1, len(confidence) + 1), confidence_smooth
    )
    ax2.plot(x_density, confidence_smooth, "k-", alpha=0.8, linewidth=3)

    # Make confidence interval more visible
    mean_conf = np.mean(confidence)
    std_conf = np.std(confidence)
    ax2.axhline(y=mean_conf, color="k", linestyle="-", alpha=0.7, linewidth=2)
    ax2.axhspan(
        mean_conf - 1.96 * std_conf,
        mean_conf + 1.96 * std_conf,
        alpha=0.3,  # Increased opacity
        color="gray",
        label="95% CI",
    )

    ax2.set_ylabel("Confidence", fontweight="bold")
    ax2.set_title("Decision Confidence", fontweight="bold")
    ax2.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)

    # Make threshold line more visible
    if tau is not None:
        ax2.axhline(y=tau, color="r", linestyle="-", linewidth=3, label=f"τ={tau:.2f}")

    # Compact legend
    ax2.legend(loc="best", frameon=True, framealpha=0.9, ncol=2)

    # 3. Plot decision types with multiple window sizes (restored feature)
    ax3 = axes[2]

    # Convert decisions to numeric values
    decision_values = []
    for d in trajectory["decisions"]:
        if d == "new_cluster":
            decision_values.append(1)
        elif d == "update_existing":
            decision_values.append(0.5)
        else:  # reject
            decision_values.append(0)

    # Handle based on dataset size
    if len(decision_values) < 10:
        # For very small datasets, plot raw values
        ax3.plot(range(len(decision_values)), decision_values, "g-", linewidth=3)
        ax3.set_ylabel("Decision Type", fontweight="bold")
    else:
        # Adaptive window size based on dataset size
        window = min(average_window, len(decision_values) // 3)
        window = max(2, window)

        # Restore multiple window sizes but optimize for visibility
        if len(decision_values) >= 30:
            # Use clearer colors with more contrast
            colors = ["lightgreen", "forestgreen", "darkgreen"]
            # Use two or three window sizes with clear differentiation
            window_sizes = [
                max(2, window // 3),  # Smaller window
                window,  # Medium window
                min(len(decision_values) // 2, window * 3),  # Larger window
            ]

            # Plot with increased line width for better visibility
            for i, (w, color) in enumerate(zip(window_sizes, colors)):
                running_avg = np.convolve(decision_values, np.ones(w) / w, mode="valid")
                x_avg = np.linspace(
                    w // 2, len(decision_values) - w // 2, len(running_avg)
                )
                linewidth = 3.5 - i * 0.5  # Thicker lines for smaller windows
                label = f"Window={w}" if i == 1 else None
                ax3.plot(
                    x_avg,
                    running_avg,
                    color=color,
                    linewidth=linewidth,
                    alpha=0.8 - i * 0.1,
                    label=label,
                )

            # Add a compact legend
            if window_sizes[1] <= 50:  # Only show legend for reasonable window sizes
                ax3.legend(loc="upper right", frameon=True, framealpha=0.9)
        else:
            # For smaller datasets, use just one window for clarity
            running_avg = np.convolve(
                decision_values, np.ones(window) / window, mode="valid"
            )
            x_avg = np.linspace(
                window // 2, len(decision_values) - window // 2, len(running_avg)
            )
            ax3.plot(
                x_avg,
                running_avg,
                color="forestgreen",
                linewidth=3.5,
                alpha=0.9,
                label=f"Window={window}",
            )
            ax3.legend(loc="upper right")

        ax3.set_ylabel("Decision Type\nAverage", fontweight="bold")

    ax3.set_title("Phase Detection", fontweight="bold")
    ax3.set_xlabel("Datapoints Processed", fontweight="bold")
    ax3.tick_params(axis="both", which="major", labelsize=12, width=1.5, length=6)

    # Add clear y-axis labels
    ax3.set_yticks([0, 0.5, 1])
    ax3.set_yticklabels(["Reject", "Update", "New"])

    # Make transition line prominent
    if transition_point:
        ax3.axvline(x=transition_point, color="r", linestyle="-", linewidth=3)
        if ci_low is not None and ci_high is not None:
            ax3.axvspan(ci_low, ci_high, color="r", alpha=0.2)

    # Set tight layout with enough padding
    plt.tight_layout(pad=1.5)
    return fig
