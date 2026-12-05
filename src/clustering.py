import logging
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("Pipeline")


class ListingSegmenter:
    def __init__(self, config: dict):
        self.config = config
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2, random_state=config.get("pipeline", {}).get("random_state", 42))
        self.best_k = 3
        self.elbow_scores = []
        self.silhouette_scores = {}
        self.cluster_profiles = pd.DataFrame()
        self._is_fitted = False

    def _validate_and_scale(self, df: pd.DataFrame, features: list, fit: bool = False) -> np.ndarray:
        if df.empty:
            raise ValueError("Cannot cluster an empty DataFrame.")

        missing = set(features) - set(df.columns)
        if missing:
            raise ValueError(f"Missing clustering feature columns: {sorted(missing)}")

        feature_df = df[features].copy()
        if feature_df.isnull().any().any():
            raise ValueError("Clustering features contain NaN values. Impute or drop before clustering.")

        # Drop or guard against constant (zero-variance) columns
        zero_var_cols = [col for col in features if feature_df[col].nunique() <= 1]
        if len(zero_var_cols) == len(features):
            raise ValueError("All clustering features have zero variance; clustering is undefined.")
        if zero_var_cols:
            logger.warning(f"Dropping constant features with zero variance: {zero_var_cols}")
            features = [col for col in features if col not in zero_var_cols]
            feature_df = feature_df[features]

        if len(df) < 3:
            raise ValueError(f"Dataset too small for clustering (rows={len(df)}, minimum=3).")

        if fit or not self._is_fitted:
            scaled = self.scaler.fit_transform(feature_df)
            self._is_fitted = True
        else:
            scaled = self.scaler.transform(feature_df)
        return scaled

    def find_best_k(self, df: pd.DataFrame) -> int:
        features = self.config["features"]["clustering_cols"]
        scaled_data = self._validate_and_scale(df, features, fit=True)

        max_k = min(self.config.get("pipeline", {}).get("max_k", 6), len(df) - 1)
        random_state = self.config.get("pipeline", {}).get("random_state", 42)
        self.elbow_scores = []
        self.silhouette_scores = {}

        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labels = km.fit_predict(scaled_data)
            if len(set(labels)) < 2:
                continue
            self.elbow_scores.append(float(km.inertia_))
            self.silhouette_scores[k] = float(silhouette_score(scaled_data, labels))

        if not self.silhouette_scores:
            self.best_k = 2
            logger.warning("Insufficient distinct clusters found; defaulting to K=2.")
        else:
            self.best_k = max(self.silhouette_scores, key=self.silhouette_scores.get)
            logger.info(f"Optimal cluster K selected: K={self.best_k} (silhouette={self.silhouette_scores[self.best_k]:.4f})")
        return self.best_k

    def _assign_profile_labels(self, profiles: pd.DataFrame) -> dict:
        """Assign transparent, centroid-verified segment names."""
        label_map = {}
        remaining_ids = list(profiles.index)

        # 1. Identify lowest-sentiment cluster only if its sentiment is genuinely below neutral/median
        if "Average_Sentiment" in profiles.columns and len(remaining_ids) >= 2:
            lowest_sent_id = profiles.loc[remaining_ids, "Average_Sentiment"].idxmin()
            if profiles.loc[lowest_sent_id, "Average_Sentiment"] < profiles["Average_Sentiment"].median():
                label_map[lowest_sent_id] = "Low-Sentiment / Attention Needed"
                remaining_ids.remove(lowest_sent_id)

        # 2. Identify highest-value cluster among remaining clusters
        value_col = "Aggregated_Listing_Value" if "Aggregated_Listing_Value" in profiles.columns else (
            "Average_Listing_Price" if "Average_Listing_Price" in profiles.columns else remaining_ids[0]
        )
        if value_col in profiles.columns and remaining_ids:
            top_val_id = profiles.loc[remaining_ids, value_col].idxmax()
            label_map[top_val_id] = "High-Value Flagship Listings"
            remaining_ids.remove(top_val_id)

        # 3. Label remaining clusters neutrally by rank
        for idx, c_id in enumerate(remaining_ids, start=1):
            label_map[c_id] = "Core Catalog Listings" if len(remaining_ids) == 1 else f"Core Tier {idx} Listings"

        return label_map

    def fit_clusters(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        features = self.config["features"]["clustering_cols"]
        scaled_features = self._validate_and_scale(df, features, fit=not self._is_fitted)

        k = min(self.best_k, len(df) - 1)
        random_state = self.config.get("pipeline", {}).get("random_state", 42)
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        df["Cluster_ID"] = km.fit_predict(scaled_features)
        df["Cluster_Label"] = df["Cluster_ID"].apply(lambda cid: f"Cluster_{cid}")

        n_components = min(2, scaled_features.shape[1], len(df))
        if n_components == 2:
            pca_coords = self.pca.fit_transform(scaled_features)
            df["PCA_1"] = pca_coords[:, 0]
            df["PCA_2"] = pca_coords[:, 1]
        else:
            df["PCA_1"] = scaled_features[:, 0]
            df["PCA_2"] = 0.0

        self.cluster_profiles = df.groupby("Cluster_ID")[features].mean().round(4)
        logger.info(f"Cluster centroid profiles:\n{self.cluster_profiles}")

        label_map = self._assign_profile_labels(self.cluster_profiles)
        df["Strategic_Segment"] = df["Cluster_ID"].map(label_map)
        return df
