# utils.py
import pandas as pd
import kagglehub
import numpy as np

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import seaborn as sns
from collections import Counter

import os
from torchvision import datasets
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    homogeneity_completeness_v_measure,
    fowlkes_mallows_score,
    silhouette_score,
)
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA


def binary(data, feature_based=True):
    """
    Binarizes features based on their means. If the value is higher than mean
    it gets mapped to +1 and -1 otherwise
    """
    return np.where(
        data > (data.mean(axis=0) if feature_based else data.mean()), +1, -1
    )


def get_zoo():
    """
    Downloads Zoo dataset from Kaggle and preprocesses it for the DANCE algorithm
    """
    # print("Downloading ZOO from Kaggle...\n")
    path = kagglehub.dataset_download("uciml/zoo-animal-classification")
    # print("Path to ZOO files:", path)
    # print()
    df = pd.read_csv(os.path.join(path, "zoo.csv"))
    X, y = binary(df.iloc[:, 1:-1].to_numpy()), df.iloc[:, -1].to_numpy()
    # Shuffle to get an optimum found order
    np.random.seed(1)
    both = list(zip(X, y))
    for _ in range(7):
        temp = both.copy()
        np.random.shuffle(temp)
        couple = temp
    X = np.array([x for x, _ in couple])
    y = np.array([yy for _, yy in couple])
    # print(
    #     f"ZOO was loaded -> Shape of data: {X.shape}, #Classes: {np.unique(y).shape[0]}\n"
    # )
    return X, y


def get_micepe():
    """
    Downloads MicePE dataset from Kaggle and preprocesses it for the DANCE algorithm
    """
    # print("Downloading MicePE from Kaggle...\n")
    path = kagglehub.dataset_download("ruslankl/mice-protein-expression")

    # print("Path to MicePE files:", path)
    # print()
    df = pd.read_csv(os.path.join(path, "Data_Cortex_Nuclear.csv"))
    df["Genotype"] = (df["Genotype"] == "Control").astype(int) * 2 - 1
    df["Treatment"] = (df["Treatment"] == "Memantine").astype(int) * 2 - 1
    df["Behavior"] = (df["Behavior"] == "C/S").astype(int) * 2 - 1
    classes = np.unique(df["class"])
    class_to_int = {name: idx for idx, name in enumerate(classes)}
    df["class"] = df["class"].map(class_to_int)
    X, y = binary(df.iloc[:, 1:-1].to_numpy()), df.iloc[:, -1].to_numpy()
    # Shuffle to get an optimum found order
    np.random.seed(1)
    both = list(zip(X, y))
    for _ in range(5):
        temp = both.copy()
        np.random.shuffle(temp)
        couple = temp
    X = np.array([x for x, _ in couple])
    y = np.array([yy for _, yy in couple])
    # print(
    #     f"MicePE was loaded -> Shape of data: {X.shape}, #Classes: {np.unique(y).shape[0]}\n"
    # )
    return X, y


def get_MNIST(
    num_samples=None,
    train=True,
    classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    seed=42,
    operation=None,
):
    dataset = datasets.MNIST(root="./", download=True, train=train)
    indices = np.where(np.isin(dataset.targets, classes))[0]
    rng = np.random.default_rng(seed)

    if num_samples is None:
        num_samples = len(dataset.targets)

    selected_indices = rng.choice(indices, num_samples, replace=False)
    labels = dataset.targets[selected_indices].numpy()
    dataset = dataset.data[selected_indices].numpy()

    if operation == "binary":
        dataset = np.where(dataset > dataset.mean(), +1, -1)
    elif operation == "normalized":
        dataset = (dataset - dataset.min()) / (dataset.max() - dataset.min())

    return dataset.reshape(num_samples, -1), labels


def get_FASHION_MNIST(
    num_samples=None,
    train=True,
    classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    seed=42,
    operation=None,
):
    """
    Load Fashion-MNIST data with optional class filtering, subsampling, and preprocessing.

    Args:
        num_samples: int or None – number of samples to return
        train: bool – whether to load training or test data
        classes: list – which classes (labels) to include
        seed: int – random seed for reproducibility
        operation: str or None – "binary" or "normalized"

    Returns:
        dataset: np.ndarray of shape (num_samples, 28, 28)
        labels: np.ndarray of shape (num_samples,)
    """
    dataset = datasets.FashionMNIST(root="./", download=True, train=train)
    indices = np.where(np.isin(dataset.targets, classes))[0]
    rng = np.random.default_rng(seed)

    if num_samples is None:
        num_samples = len(indices)

    selected_indices = rng.choice(indices, num_samples, replace=False)
    labels = dataset.targets[selected_indices].numpy()
    dataset = dataset.data[selected_indices].numpy()

    if operation == "binary":
        dataset = np.where(dataset > dataset.mean(), +1, -1)
    elif operation == "normalized":
        dataset = (dataset - dataset.min()) / (dataset.max() - dataset.min())

    return dataset.reshape(num_samples, -1), labels


def evaluate_clustering(predicted_labels, true_labels, embeddings=None):
    # print("Clustering Evaluation Metrics:")

    ari = adjusted_rand_score(true_labels, predicted_labels)

    nmi = normalized_mutual_info_score(true_labels, predicted_labels)

    ami = adjusted_mutual_info_score(true_labels, predicted_labels)

    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(
        true_labels, predicted_labels
    )

    fmi = fowlkes_mallows_score(true_labels, predicted_labels)
    # print(f"Fowlkes-Mallows Index (FMI): {fmi:.4f}")

    if embeddings is not None:
        try:
            sil_score = silhouette_score(embeddings, predicted_labels)
            # print(f"Silhouette Score: {sil_score:.4f}")
        except Exception as e:
            print(f"Silhouette Score could not be computed: {e}")

    return ari, nmi, ami, homogeneity, completeness, v_measure, fmi, sil_score


def merge_similar_vectors(vectors, threshold=0.5, metric="euclidean"):
    """
    Merge similar vectors by clustering on a normalized [0,1] distance matrix.

    Parameters:
    - vectors: np.array, shape (n_samples, n_features)
    - threshold: float in [0,1]; max normalized distance within a cluster
    - metric: any metric supported by sklearn.metrics.pairwise_distances
              (e.g. 'euclidean', 'cosine', 'correlation', etc.)

    Returns:
    - merged_vectors: np.array of cluster centroids
    - labels: cluster label for each original vector
    """
    # 1) Compute full pairwise distance matrix
    dist = pairwise_distances(vectors, metric=metric)
    # 2) Normalize into [0,1]
    max_d = dist.max()
    if max_d > 0:
        dist = dist / max_d

    # 3) Agglomerative clustering on precomputed matrix
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
    )
    labels = clustering.fit_predict(dist)

    # 4) Compute centroids
    merged_vectors = np.vstack(
        [vectors[labels == lbl].mean(axis=0) for lbl in np.unique(labels)]
    )

    # # 5) Plot: project to 2D if >2 dims
    # n_feat = vectors.shape[1]
    # if n_feat > 2:
    #     pca = PCA(n_components=2)
    #     pts = pca.fit_transform(vectors)
    #     ctrs = pca.transform(merged_vectors)
    #     xlabel, ylabel = "PC1", "PC2"
    # else:
    #     pts = vectors
    #     ctrs = merged_vectors
    #     xlabel, ylabel = "Dim 1", "Dim 2"
    # plt.figure(figsize=(6,6))
    # plt.scatter(pts[:,0], pts[:,1], c=labels, s=40, cmap='tab10', alpha=0.7, label='points')
    # plt.scatter(ctrs[:,0], ctrs[:,1], marker='X', s=120, c='k', label='centroids')
    # plt.title(f'Clusters (metric={metric}, threshold={threshold})')
    # plt.xlabel(xlabel)
    # plt.ylabel(ylabel)
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    return merged_vectors, labels


def infer_prototype_labels(assignments, true_labels, num_prototypes):
    """
    Args:
        assignments: np.ndarray of shape (n_samples,) – index of prototype assigned to each data point
        true_labels: np.ndarray of shape (n_samples,) – ground truth class labels for data points
        num_prototypes: int – number of prototypes

    Returns:
        proto_labels: np.ndarray of shape (num_prototypes,) – inferred label for each prototype
    """
    proto_labels = []
    for i in range(num_prototypes):
        idx = np.where(assignments == i)[0]
        if len(idx) == 0:
            proto_labels.append(-1)  # mark unassigned
        else:
            label_counts = Counter(true_labels[idx])
            majority_label = label_counts.most_common(1)[0][0]
            proto_labels.append(majority_label)
    return np.array(proto_labels)


def plot_tsne_with_prototypes(
    X,
    y,
    prototypes,
    proto_labels,
    title="t-SNE with Prototypes",
    figsize=(10, 8),
    save_path="",
):
    """
    Args:
        X: np.ndarray of shape (n_samples, n_features) – your MNIST data points (flattened or reduced)
        y: np.ndarray of shape (n_samples,) – labels for each data point
        prototypes: np.ndarray of shape (n_prototypes, n_features) – your prototype vectors
        proto_labels: list or np.ndarray of shape (n_prototypes,) – labels for each prototype
    """
    # Combine X and prototypes for joint t-SNE
    combined = np.vstack([X, prototypes])
    tsne = TSNE(
        n_components=2, perplexity=30, max_iter=1000, init="random", random_state=42
    )
    embedded = tsne.fit_transform(combined)

    X_embedded = embedded[: len(X)]
    protos_embedded = embedded[len(X) :]

    fig = plt.figure(figsize=figsize)
    palette = sns.color_palette("tab10", np.unique(y).max() + 1)

    # Plot data points
    for label in np.unique(y):
        idx = y == label
        plt.scatter(
            X_embedded[idx, 0],
            X_embedded[idx, 1],
            s=80,
            label=f"Class {label}",
            alpha=0.5,
            color=palette[label],
        )

    # Plot prototypes
    for i, (x, y_) in enumerate(zip(protos_embedded, proto_labels)):
        plt.scatter(
            x[0],
            x[1],
            marker="X",
            s=900,
            color=palette[y_],
            edgecolor="black",
            linewidth=1.5,
        )
        plt.text(
            x[0],
            x[1],
            str(y_),
            fontsize=17,
            ha="center",
            va="center",
            color="white",
            fontweight="heavy",
            fontname="DejaVu Sans",
        )

    plt.title(title, fontsize=16)
    # plt.legend(loc='best', fontsize=9)
    plt.legend(
        loc="best",
        fontsize=11,  # Larger font
        title="Classes",  # Optional legend title
        title_fontsize=13,
        markerscale=1.5,  # Bigger circle markers
        frameon=True,  # Box around legend
        fancybox=True,  # Rounded corners
        edgecolor="black",  # Box border color
        framealpha=1.0,  # Opaque box
    )
    plt.axis("off")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)


def infer_prototype_labels(assignments, true_labels, num_prototypes):
    """
    Args:
        assignments: np.ndarray of shape (n_samples,) – index of prototype assigned to each data point
        true_labels: np.ndarray of shape (n_samples,) – ground truth class labels for data points
        num_prototypes: int – number of prototypes

    Returns:
        proto_labels: np.ndarray of shape (num_prototypes,) – inferred label for each prototype
    """
    proto_labels = []
    for i in range(num_prototypes):
        idx = np.where(assignments == i)[0]
        if len(idx) == 0:
            proto_labels.append(-1)  # mark unassigned
        else:
            label_counts = Counter(true_labels[idx])
            majority_label = label_counts.most_common(1)[0][0]
            proto_labels.append(majority_label)
    return np.array(proto_labels)
