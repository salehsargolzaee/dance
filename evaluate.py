from dance import *
from utils import *
import time


# Dictionary of hyperparameters for non-kernelized versions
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
        "tau": 0.7,
        "lr": 0.8,
        "entropy_threshold": 0.90,
        "n_updates": 1,
    },
}

models = {name: DANCE(**params) for name, params in dance_hyperparams.items()}

# Initialize F-MNIST separately to a kernelized version
models["F-MNIST"] = KernelizedDanceForFMNIST(p=3)


# Dictionary of functions to load each dataset

get_dataset = {
    "Zoo": get_zoo(),
    "MicePE": get_micepe(),
    "MNIST": get_MNIST(num_samples=60000, operation="binary", seed=0),
    "F-MNIST": get_FASHION_MNIST(num_samples=1000, operation="normalized", seed=0),
}

content = "Dataset,ARI,NMI,AMI,Homogeneity,Completeness,V_measure,FMI,Sil.,num_cluster,training_time\n"
for dataset_name, model in models.items():
    content += f"{dataset_name},"
    X, y = get_dataset[dataset_name]
    print(f"Started clustering for {dataset_name}...\n")
    start = time.time()
    model.cluster(X)
    duration = time.time() - start

    print(f"Evaluating the clustering...\n")
    memories = np.copy(model.memories)

    if dataset_name == "F-MNIST":
        X, y = get_FASHION_MNIST(10000, train=False, operation="binary")
        # Binarize the memories to have a similar procedure as others in evaluation
        model.memories, model.externals = binary(
            model.memories, feature_based=False
        ), binary(model.externals, feature_based=False)
        memories, _ = merge_similar_vectors(model.memories, 0.5, metric="euclidean")

    predicted_labels = X.dot(memories.T).argmax(axis=1)
    results = evaluate_clustering(predicted_labels, y, embeddings=X)
    for res in results:
        content += f"{res:.4f}" + ","
    content += f"{len(memories)},{duration:.4f}\n"

    plot_tsne_with_prototypes(
        X,
        y,
        memories,
        infer_prototype_labels(predicted_labels, y, len(memories)),
        save_path=f"./{dataset_name}_tSNE.png",
    )

print("Saving evaluation results under the name 'results.csv'")
with open("results.csv", "w") as f:
    f.write(content)
