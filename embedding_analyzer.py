import json
import os
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA


class EmbeddingCoherenceAnalyzer:
    """
    Analysis tool for the latent space of a set of chunk embeddings.

    Its purpose is to detect oversmoothing — the failure mode of late-chunking
    methods (Jina AI) where neighbouring chunks collapse onto near-identical
    vectors and lose the distinctiveness that retrieval depends on.
    """
    
    def __init__(self, data_source: Union[str, List[Dict]]):
        """
        :param data_source: Path to a JSON file, or a list of chunk dicts directly.
        """
        self.data = self._load_data(data_source)

        # Extract and validate the vectors
        try:
            self.vectors = np.array([item['vector'] for item in self.data], dtype=np.float32)
            self.texts = [item.get('text', '') for item in self.data]
        except KeyError:
            # If input is empty or invalid, handle gracefully or raise
            if not self.data:
                 print("Warning: Empty data source.")
                 self.vectors = np.array([])
            else:
                 raise ValueError("Input data must contain a 'vector' key.")

        if len(self.vectors) > 0:
            self.n_samples, self.dim = self.vectors.shape
        else:
            self.n_samples, self.dim = (0, 0)
            
        self.sim_matrix = None
        
        print(f"Initialized Analyzer: {self.n_samples} chunks, {self.dim} dimensions.")

    def _load_data(self, source) -> List[Dict]:
        if isinstance(source, str):
            if not os.path.exists(source):
                raise FileNotFoundError(f"File {source} not found.")
            with open(source, 'r', encoding='utf-8') as f:
                return json.load(f)
        return source

    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Computes the normalised cosine similarity matrix (N x N).
        """
        if self.n_samples == 0:
            return np.array([])

        # L2 normalisation — the model usually returns normalised vectors, but not always
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10 # guard against division by zero
        normalized_vectors = self.vectors / norms

        # Dot product of normalised vectors = cosine similarity
        self.sim_matrix = np.dot(normalized_vectors, normalized_vectors.T)
        return self.sim_matrix

    def analyze_structure(self) -> Dict[str, float]:
        """
        Main analysis entry point for oversmoothing detection.
        Returns a dict of the key metrics.
        """
        if self.n_samples < 2:
            return {
                'local_coherence_avg': 0.0,
                'local_coherence_std': 0.0,
                'global_homogeneity_avg': 0.0,
                'smoothing_ratio': 0.0,
                'pca_explained_variance_top3': 0.0
            }

        if self.sim_matrix is None:
            self.compute_similarity_matrix()
            
        metrics = {}
        
        # 1. Sequential similarity (neighbouring chunks)
        # Offset-1 diagonal holds the neighbour pairs (i, i+1)
        diag_1 = np.diagonal(self.sim_matrix, offset=1)
        metrics['local_coherence_avg'] = float(np.mean(diag_1))
        metrics['local_coherence_std'] = float(np.std(diag_1))

        # 2. Global homogeneity (background noise)
        # Upper triangle without the diagonal = every chunk pair
        mask = np.triu_indices_from(self.sim_matrix, k=1)
        metrics['global_homogeneity_avg'] = float(np.mean(self.sim_matrix[mask]))

        # 3. Smoothing ratio (the critical indicator)
        # Global noise over local coherence. The closer to 1.0, the worse:
        # a neighbour becomes indistinguishable from a random chunk.
        if metrics['local_coherence_avg'] != 0:
            metrics['smoothing_ratio'] = metrics['global_homogeneity_avg'] / metrics['local_coherence_avg']
        else:
            metrics['smoothing_ratio'] = 0.0

        # 4. Dimensional anisotropy (PCA)
        # How much variance the first 3 components explain. A high value (>0.8)
        # means the vectors lie on a line or a plane — i.e. dimensional collapse.
        try:
            pca = PCA(n_components=min(10, self.n_samples))
            pca.fit(self.vectors)
            metrics['pca_explained_variance_top3'] = float(np.sum(pca.explained_variance_ratio_[:3]))
        except Exception:
             metrics['pca_explained_variance_top3'] = 0.0
        
        return metrics

    def generate_report(self):
        """Prints a formatted report to the console."""
        m = self.analyze_structure()

        print(f"\n{'='*50}")
        print("          DOCUMENT STRUCTURE REPORT          ")
        print(f"{'='*50}")
        print(f"Local coherence (lag-1):     {m['local_coherence_avg']:.4f} (±{m['local_coherence_std']:.4f})")
        print(f"Global homogeneity:          {m['global_homogeneity_avg']:.4f}")
        print(f"Smoothing ratio:             {m['smoothing_ratio']:.4f}")
        print(f"Anisotropy (PCA top-3):      {m['pca_explained_variance_top3']:.4f}")
        print(f"{'-' * 50}")

        # Interpretation
        print("INTERPRETATION:")
        if m['local_coherence_avg'] > 0.90:
            print("(!) WARNING: Extremely high local similarity. Strong oversmoothing suspected.")
        elif m['local_coherence_avg'] < 0.50:
            print("(!) INFO: Low local continuity. The text may be fragmented.")

        if m['smoothing_ratio'] > 0.85:
            print("(!) CRITICAL: Global and local similarity are merging. Semantic depth lost.")
        else:
            print("(OK) The ratio of local to global similarity is healthy.")
        print(f"{'='*50}\n")
        return m

    def visualize(self, save_path: Optional[str] = None):
        """
        Draws the similarity heatmap and the context-decay curve.

        :param save_path: If given, writes the chart to this file. If None, only returns the Figure.
        :return: The matplotlib Figure.
        """
        if self.n_samples < 2:
            print("Not enough samples to visualize.")
            return None

        if self.sim_matrix is None:
            self.compute_similarity_matrix()
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # 1. Heatmap
        sns.heatmap(self.sim_matrix, cmap='viridis', vmin=0, vmax=1, ax=ax1)
        ax1.set_title('Cosine Similarity Matrix')
        ax1.set_xlabel('Chunk Index')
        ax1.set_ylabel('Chunk Index')
        
        # 2. Decay curve — how similarity falls off with distance
        max_lag = min(100, self.n_samples - 1)
        lags = range(1, max_lag + 1)
        avg_sims = [np.mean(np.diagonal(self.sim_matrix, offset=l)) for l in lags]
        
        ax2.plot(lags, avg_sims, linewidth=2, color='#e74c3c')
        ax2.set_title('Context Decay: Similarity vs Distance')
        ax2.set_xlabel('Distance (Chunks)')
        ax2.set_ylabel('Average Cosine Similarity')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Charts saved to '{save_path}'")
            
        return fig
