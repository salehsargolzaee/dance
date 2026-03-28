# dance.py
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax


class DANCE:
    def __init__(
        self,
        memories=None,
        H=1,
        mult=1,
        tau=0.9,
        beta_inv=0.08,
        lr=0.01,
        n_updates=1,
        entropy_threshold=float("inf"),
        g=np.sign,
    ):

        self.g = g
        self.tau = tau
        self.H = H
        self.mult = mult
        self.beta_inv = beta_inv
        self.lr = lr
        self.n_updates = n_updates
        self.entropy_threshold = entropy_threshold
        if memories is not None:

            if len(memories.shape) == 1:
                memories = memories[None, :]

            self.memories = memories
            self.K, self.N = memories.shape
            self.externals = np.copy(memories)

            self.L = self.externals.shape[0]
            # print(self.K, self.L)

            self.mixed = self.get_mixed()
            self.states = np.tile(self.mixed, (self.L, 1))
            self.lam = 2 / (self.L * self.L * self.mult)

        else:
            self.memories = None

    def get_mixed(self):
        return self.g(self.externals.sum(axis=0))

    def similarities(self, external=False):
        return (
            self.states.dot(self.externals.T) / self.N
            if external
            else self.states.dot(self.memories.T) / self.N
        )

    def energy(self):
        sim = self.similarities()
        simsim = sim.dot(sim.T) ** 2
        return (
            -self.N * np.sum(sim**2)
            - self.H * np.trace(self.similarities(external=True))
            + self.N * self.lam * (np.sum(simsim) - np.trace(simsim)) / 2
        )

    def update(self, epochs, noise_scale=0.05, verbose=True):
        # print(f"Initial energy: {self.energy()}")
        for _ in range(epochs):
            for a in range(self.L):
                sim = self.similarities()
                simsim = sim.dot(sim.T)
                noise = noise_scale * (np.random.rand(self.N) * 2 - 1)
                intra_layer = -2 * np.sum(sim[a][:, None] * self.memories, axis=0)
                external = -self.H * self.externals[a]
                inter_layer = 0
                for b in range(self.L):
                    if b == a:
                        continue
                    inter_layer += simsim[a, b] * np.sum(
                        sim[b][:, None] * self.memories, axis=0
                    )
                inter_layer *= 2 * self.lam
                self.states[a] = self.g(
                    np.tanh(-(intra_layer + external + inter_layer)) + noise_scale
                )
            # if verbose:
            # print(f"Epoch {_+1}/{epochs} - Energy: {self.energy()}")

    def show_states(self, width, height):
        fig, axis = plt.subplots(2, self.L, dpi=100, figsize=(20, 6))
        for i in range(self.L):
            if len(axis.shape) < 2:
                axis[0].imshow(self.states[i].reshape(width, height))
                axis[1].imshow(self.externals[i].reshape(width, height))
            else:
                axis[0][i].imshow(self.states[i].reshape(width, height))
                axis[1][i].imshow(self.externals[i].reshape(width, height))
        plt.show()

    def _set_up(self, memories):

        if len(memories.shape) == 1:
            memories = memories[None, :]

        self.memories = memories
        self.K, self.N = memories.shape
        self.externals = np.copy(memories)

        self.L = self.externals.shape[0]

        self.mixed = self.get_mixed()
        self.states = np.tile(self.mixed, (self.L, 1))
        self.lam = 2 / (self.L * self.L * self.mult)

    def _check_candidate_state(
        self,
        temperature: float = 0.08,
    ) -> bool:
        """
        Parameters
        ----------
        temperature : float, optional
            Soft‑max temperature.  Lower = sharper, 0.08 is usually fine.
        """
        candidate_state = self.states[-1]  # (d,)
        externals = np.asarray(self.externals)  # (L, d)
        temperature = self.beta_inv

        # ---------- soft‑max sharpness ----------
        # Cosine similarity (works even if vectors aren’t unit‑norm)
        dot = externals @ candidate_state
        norm = np.linalg.norm(externals, axis=1) * np.linalg.norm(candidate_state)
        sims = dot / (norm + 1e-12)  # (L,)

        probs = softmax(sims / temperature, axis=0)  # (L,)
        last = probs[-1]
        probs = probs
        probs_prev = probs[:-1]
        norm_mult = 1 - last
        norm_div = np.sum(probs_prev)
        norm_probs_prev = (probs_prev / norm_div) * norm_mult
        entropy = -np.sum(norm_probs_prev * np.log(norm_probs_prev + 1e-12))
        max_entropy = np.log(self.K)
        entropy_norm = entropy / max(max_entropy, np.finfo(float).eps)  # ∈ (0, 1]
        # print(f"Entropy: {entropy_norm}, Last = {last}, Softmax = {probs}, Division: {probs[-1] / entropy_norm }")
        return entropy_norm, last

    def _get_softmax_based_on_vec(self, vec):
        memories_and_state = np.vstack([self.memories, vec])
        exp_sims = np.exp(memories_and_state.dot(memories_and_state.T) / self.N)[-1]
        softmax = exp_sims / np.sum(exp_sims)
        return softmax

    def _update_memories(self, lr=1.3):
        lr = self.lr
        # The converged state of the candidate hopfield
        new_data = self.states[-1]

        # Calculate the similarity of converged state of the candidate with all the previous memories
        softmax = self._get_softmax_based_on_vec(new_data)[:-1]
        mx = softmax.max()

        ind = np.where(softmax == mx)[0]
        values = softmax[ind]
        softmax[:] = 0
        softmax[ind] = values
        # print(softmax)

        diffs = np.tile(new_data, (self.L - 1, 1)) - self.memories

        new_memories = self.memories + (diffs * lr * softmax[:, None])
        self._set_up(new_memories)

    def _try_new_datapoint(self, new_data):

        self.externals = np.vstack([self.externals, new_data])

        self.L += 1
        # print(f"\nStart with: {self.K}")
        # print(soft)
        self.states = np.tile(self.get_mixed(), (self.L, 1))
        self.lam = 2 / (self.L * self.L * self.mult)

        self.update(self.n_updates, noise_scale=0.0, verbose=False)

        # self.show_states(28, 28)

        entropy, last = self._check_candidate_state()

        if last > self.tau:
            self._set_up(np.vstack([self.memories, self.externals[-1]]))
        elif entropy < self.entropy_threshold:
            self._update_memories()
        else:
            self._set_up(self.memories)
        # print(f"End with: {self.K}\n")

    def cluster(self, dataset):

        if self.memories is None:
            self._set_up(dataset[0])
            no_memory = True

        for i in range(1 if no_memory else 0, dataset.shape[0]):
            current_data = dataset[i]
            self._try_new_datapoint(current_data)

    def cluster_with_tracking(self, dataset):
        """
        Run clustering while tracking energy landscape dynamics
        Returns: dict with trajectory data
        """
        trajectory = {
            "energy": [],  # Energy at each step
            "cluster_counts": [],  # Number of clusters at each step
            "decisions": [],  # Decision made for each point
            "confidence": [],  # Confidence values for each decision
            "entropy": [],  # Entropy values for decisions
            "lambda_values": [],  # Lambda values at each step
            "update_energies": [],  # Energy during updates (list of lists)
        }

        # Initial setup
        if self.memories is None:
            self._set_up(dataset[0])

        # Track initial state
        trajectory["energy"].append(self.energy())
        trajectory["cluster_counts"].append(self.K)
        trajectory["lambda_values"].append(self.lam)

        for i in range(1, dataset.shape[0]):
            # Track energy before processing new point
            pre_energy = self.energy()
            pre_K = self.K

            # Process point with energy tracking during updates
            current_data = dataset[i]
            update_energy_trace = self._try_new_datapoint_with_tracking(current_data)

            # Record all the data
            trajectory["energy"].append(self.energy())
            trajectory["cluster_counts"].append(self.K)
            trajectory["lambda_values"].append(self.lam)
            trajectory["update_energies"].append(update_energy_trace["energies"])
            trajectory["decisions"].append(update_energy_trace["decision"])
            trajectory["confidence"].append(update_energy_trace["confidence"])
            trajectory["entropy"].append(update_energy_trace["entropy"])

            # Log progress periodically
            if i % 100 == 0 or i == dataset.shape[0] - 1:
                print(f"Processed {i+1}/{dataset.shape[0]} points. Clusters: {self.K}")

        return trajectory

    def _try_new_datapoint_with_tracking(self, new_data):
        """
        Modified version of _try_new_datapoint that tracks dynamics
        Returns: dict with tracking data for this point
        """
        tracking_data = {
            "energies": [],  # Energy at each update step
            "decision": None,  # Final decision for this point
            "confidence": 0,  # Final confidence score
            "entropy": 0,  # Final entropy score
        }

        # Set up with new datapoint
        self.externals = np.vstack([self.externals, new_data])
        self.L += 1
        self.states = np.tile(self.get_mixed(), (self.L, 1))
        self.lam = 2 / (self.L * self.L * self.mult)

        # Track initial energy
        tracking_data["energies"].append(self.energy())

        # Run update steps and track energy
        for u in range(self.n_updates):
            self.update(1, noise_scale=0.0, verbose=False)
            tracking_data["energies"].append(self.energy())

        # Decision phase with tracking
        entropy, last = self._check_candidate_state()
        tracking_data["confidence"] = last
        tracking_data["entropy"] = entropy

        if last > self.tau:
            # Create new cluster
            tracking_data["decision"] = "new_cluster"
            self._set_up(np.vstack([self.memories, self.externals[-1]]))
        elif entropy < self.entropy_threshold:
            # Update existing cluster
            tracking_data["decision"] = "update_existing"
            self._update_memories()
        else:
            # Reject point
            tracking_data["decision"] = "reject"
            self._set_up(self.memories)

        return tracking_data

    def track_prototype_competition(self, dataset, sample_points=5):
        """
        Track competition between prototypes for specific data points

        Parameters:
        - dataset: numpy array of data points
        - sample_points: number of points to sample for detailed tracking

        Returns:
        - competition_data: list of dictionaries with competition details
        """
        # Initialize storage
        competition_data = []

        # If not already set up
        if self.memories is None:
            self._set_up(dataset[0])

        # Determine points to sample (evenly spaced)
        total_points = min(1000, len(dataset))  # Cap at 1000 for memory reasons
        if total_points < sample_points:
            sample_indices = list(range(1, total_points))
        else:
            sample_indices = [
                int(i * total_points / sample_points)
                for i in range(1, sample_points + 1)
            ]

        # Process dataset
        for i in range(1, total_points):
            current_data = dataset[i]

            # If this is a point to track in detail
            if i in sample_indices:
                # Store initial state
                pre_memories = np.copy(self.memories)
                pre_K = self.K

                # Set up for tracking
                self.externals = np.vstack([self.externals, current_data])
                self.L += 1
                self.states = np.tile(self.get_mixed(), (self.L, 1))
                self.lam = 2 / (self.L * self.L * self.mult)

                # Track states and overlaps during update
                states_sequence = []
                overlap_sequence = []

                # Store initial state
                states_sequence.append(np.copy(self.states))

                # Calculate initial overlaps
                initial_overlaps = np.zeros((self.L, self.K))
                for a in range(self.L):
                    for mu in range(self.K):
                        initial_overlaps[a, mu] = (1 / self.N) * np.sum(
                            self.states[a] * self.memories[mu]
                        )
                overlap_sequence.append(initial_overlaps)

                # Perform update steps with tracking
                for u in range(self.n_updates):
                    self.update(1, noise_scale=0.0, verbose=False)

                    # Store state after update
                    states_sequence.append(np.copy(self.states))

                    # Calculate overlaps
                    overlaps = np.zeros((self.L, self.K))
                    for a in range(self.L):
                        for mu in range(self.K):
                            overlaps[a, mu] = (1 / self.N) * np.sum(
                                self.states[a] * self.memories[mu]
                            )
                    overlap_sequence.append(overlaps)

                # Get decision
                entropy, confidence = self._check_candidate_state()

                if confidence > self.tau:
                    decision = "new_cluster"
                    # Process point normally to update state
                    self._set_up(np.vstack([self.memories, self.externals[-1]]))
                elif entropy < self.entropy_threshold:
                    decision = "update_existing"
                    # Find which prototype was most likely updated
                    similarities = self.states[-1] @ self.memories.T / self.N
                    updated_idx = np.argmax(similarities)
                    # Update memory
                    self._update_memories()
                else:
                    decision = "reject"
                    self._set_up(self.memories)

                # Store competition data
                competition_data.append(
                    {
                        "point_idx": i,
                        "data_point": current_data,
                        "pre_memories": pre_memories,
                        "post_memories": np.copy(self.memories),
                        "states_sequence": states_sequence,
                        "overlap_sequence": overlap_sequence,
                        "decision": decision,
                        "entropy": entropy,
                        "confidence": confidence,
                        "pre_K": pre_K,
                        "post_K": self.K,
                    }
                )
            else:
                # Process point normally
                self._try_new_datapoint(current_data)

        return competition_data


class KernelizedDanceForFMNIST:
    """
    Incremental Hopfield-style clustering with energy order p >= 2.
    Used for Fashion-MNIST with higher-order energy terms (polynomial kernels).
    """

    def __init__(self, memories=None, H=1.2, mult=1.0, p=2):
        assert p >= 2, "order p must be >= 2"
        self.p = int(p)
        self.H = H
        self._set_up(memories, mult=mult)

    def get_mixed(self):
        return np.tanh(self.externals.sum(axis=0))

    def similarities(self, external=False):
        mat = self.externals if external else self.memories
        return (self.states @ mat.T) / self.N

    def energy(self):
        sim = self.similarities()
        cross = sim @ sim.T
        diag_sim = np.sum(self.states * self.externals, axis=1) / self.N

        return (
            -self.N * np.sum(sim**self.p)
            - self.H * self.N * np.sum(diag_sim ** (self.p - 1))
            + self.N * self.lam * (np.sum(cross**self.p) - np.trace(cross**self.p)) / 2
        )

    def update(self, epochs, noise_scale=0.05):
        for _ in range(epochs):
            sim = self.similarities()
            cross = sim @ sim.T
            diag_sim = np.sum(self.states * self.externals, axis=1) / self.N
            for a in range(self.L):
                intra = -self.p * np.sum(
                    (sim[a] ** (self.p - 1))[:, None] * self.memories, axis=0
                )
                external = (
                    -self.H
                    * (self.p - 1)
                    * (diag_sim[a] ** (self.p - 2))
                    * self.externals[a]
                )
                inter = 0.0
                for b in range(self.L):
                    if b == a:
                        continue
                    coef = cross[a, b] ** (self.p - 1)
                    inter += coef * np.sum(sim[b][:, None] * self.memories, axis=0)
                inter *= self.p * self.lam

                field = -(intra + external + inter)
                noise = noise_scale * (np.random.rand(self.N) * 2 - 1)
                self.states[a] = np.tanh(np.tanh(field) + noise)

    def cluster(self, dataset):
        if self.memories is None:
            self._set_up(dataset[0])
        for i in range(1, dataset.shape[0]):
            self._try_new_datapoint(dataset[i])

    def _set_up(self, memories, mult=1.0):
        if memories is None:
            self.memories = None
            return
        if memories.ndim == 1:
            memories = memories[None, :]
        self.memories = memories
        self.K, self.N = memories.shape
        self.externals = np.copy(memories)
        self.L = self.externals.shape[0]
        self.mixed = self.get_mixed()
        self.states = np.tile(self.mixed, (self.L, 1))
        self.lam = 2 / (self.L * self.L * mult)

    def _get_softmax_based_on_vec(self, vec):
        mem_plus = np.vstack([self.memories, vec])
        sims = np.exp(mem_plus @ mem_plus.T / self.N)[-1]
        return sims / sims.sum()

    def _update_memories(self, lr=0.1):
        new = self.states[-1]
        soft = self._get_softmax_based_on_vec(new)[:-1]
        soft *= soft == soft.max()
        diffs = np.tile(new, (self.L - 1, 1)) - self.memories
        self._set_up(self.memories + lr * soft[:, None] * diffs)

    def _check_candidate_state(self, temperature=0.08):
        cand = self.states[-1]
        sims = (self.externals @ cand) / (
            np.linalg.norm(self.externals, axis=1) * np.linalg.norm(cand) + 1e-12
        )
        return softmax(sims / temperature)[-1]

    def _try_new_datapoint(self, new):
        self.externals = np.vstack([self.externals, new])
        self.L += 1
        self.states = np.tile(self.get_mixed(), (self.L, 1))
        self.lam = 2 / (self.L * self.L * 0.1)
        self.update(7, noise_scale=0.0)
        last = self._check_candidate_state()
        if last > 0.75:
            self._set_up(np.vstack([self.memories, self.externals[-1]]))
        elif last < 0.5:
            self._update_memories()
        else:
            self._set_up(self.memories)

    def show_states(self, w=28, h=28):
        fig, ax = plt.subplots(2, self.L, figsize=(2 * self.L, 4), dpi=100)
        for i in range(self.L):
            ax[0 if self.L > 1 else 0, i if self.L > 1 else 0].imshow(
                self.states[i].reshape(w, h), cmap="gray"
            )
            ax[0 if self.L > 1 else 0, i if self.L > 1 else 0].axis("off")
            ax[1 if self.L > 1 else 1, i if self.L > 1 else 0].imshow(
                self.externals[i].reshape(w, h), cmap="gray"
            )
            ax[1 if self.L > 1 else 1, i if self.L > 1 else 0].axis("off")
        plt.tight_layout()
        plt.show()
