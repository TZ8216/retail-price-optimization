import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


class CustomerSegmenter:
    def __init__(
        self,
        n_clusters: int = 3,
        random_state: int = 42,
        user_col: str = None,
        product_col: str = None,
        summary_feature_cols: list[str] = None,
        result_feature_cols: list[str] = None,
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")

        self.user_col = user_col
        self.product_col = product_col
        self.summary_feature_cols = list(summary_feature_cols) if summary_feature_cols else []
        self.result_feature_cols = list(result_feature_cols) if result_feature_cols else []
        self.feature_cols = self.result_feature_cols + self.summary_feature_cols

        self.user_data = None
        self.silhouette = None

    def _check_cols(self, df: pd.DataFrame, cols: list[str], df_name: str):
        if not cols:
            raise ValueError(f"{df_name} 未指定需要的列名。")
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"{df_name} 找不到列 {missing}，实际列名有: {list(df.columns)}")

    def build_features(self, summary_data: pd.DataFrame, result_df: pd.DataFrame) -> pd.DataFrame:
        self._check_cols(summary_data, [self.user_col, self.product_col] + self.summary_feature_cols, "summary_data")
        self._check_cols(result_df, [self.product_col] + self.result_feature_cols, "result_df")

        merged = summary_data.dropna(subset=[self.product_col]).merge(
            result_df[[self.product_col] + self.result_feature_cols],
            on=self.product_col,
            how="left",
        )

        df = (
            merged.groupby(self.user_col, as_index=False)[self.feature_cols]
            .mean()
            .rename(columns={self.user_col: "userId"})
        )
        return df

    def fit_predict(self, summary_data: pd.DataFrame, result_df: pd.DataFrame) -> pd.DataFrame:
        df = self.build_features(summary_data, result_df)

        X = df[self.feature_cols].copy()
        for col in self.feature_cols:
            X[col] = np.log1p(X[col])

        X_scaled = self.scaler.fit_transform(X)
        df["cluster"] = self.model.fit_predict(X_scaled)

        self.silhouette = round(silhouette_score(X_scaled, df["cluster"]), 4)
        self.user_data = df
        return df

    def graph(
        self,
        x_col: str,
        y_col: str,
        size_col: str = None,
        xlabel: str = None,
        ylabel: str = None,
        size_label: str = None,
        log_x: bool = True,
        save_path: str = "customer_clusters.png",
    ):
        if self.user_data is None:
            raise ValueError("请先调用 fit_predict() 进行训练分群后再画图。")

        plot_cols = [x_col, y_col] + ([size_col] if size_col else [])
        self._check_cols(self.user_data, plot_cols, "user_data")

        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
        palette = {0: "#2563EB", 1: "#D97706", 2: "#059669"}

        for k in sorted(self.user_data["cluster"].unique()):
            sub = self.user_data[self.user_data["cluster"] == k]
            bubble_sizes = (
                np.clip(np.log1p(sub[size_col]) * 18, 30, 200) if size_col else 60
            )
            ax.scatter(
                sub[x_col],
                sub[y_col],
                s=bubble_sizes,
                c=palette.get(k, "#6B7280"),
                label=f"Cluster {k} (n={len(sub)})",
                alpha=0.78,
                edgecolors="white",
                linewidth=0.7,
            )

        centroids = self.user_data.groupby("cluster")[[x_col, y_col]].mean()
        ax.scatter(
            centroids[x_col],
            centroids[y_col],
            marker="X",
            s=180,
            c="#111827",
            edgecolors="white",
            linewidth=1.2,
            zorder=5,
            label="Cluster Mean (Centroid)",
        )

        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel or f"Average {x_col}" + (" (Log Scale)" if log_x else ""), fontsize=11)
        ax.set_ylabel(ylabel or f"Average {y_col}", fontsize=11)

        subtitle = f"Bubble Size = {size_label or size_col}" if size_col else ""
        title_main = f"K-Means Customer Segmentation (Silhouette = {self.silhouette})"
        ax.set_title(f"{title_main}\n{subtitle}" if subtitle else title_main, fontsize=12, fontweight="bold")

        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, fontsize=9.5, loc="best")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
        plt.show()

    def get_cluster_summary(self) -> pd.DataFrame:
        if self.user_data is None:
            raise ValueError("please use fit_predict() for clustering")

        summary = self.user_data.groupby("cluster")[self.feature_cols].mean().round(4)
        summary["user_count"] = self.user_data.groupby("cluster")["userId"].count()
        return summary
