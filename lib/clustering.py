import sklearn.cluster as cluster
import sklearn.metrics as metrics
import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import logging

from scipy.optimize import linear_sum_assignment

from .config import Config
from .data import LABEL

logger = logging.getLogger(__name__)

# matplotlibのフォントマネージャーのログを抑制
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)

# Polarsの設定: 列名の大量出力を抑制
pl.Config.set_tbl_cols(10)  # 最大10列まで表示
pl.Config.set_tbl_rows(20)  # 最大20行まで表示
pl.Config.set_fmt_str_lengths(50)  # 文字列の最大長を50文字に制限
# エラーメッセージでの列名表示を抑制
pl.Config.set_fmt_table_cell_list_len(10)  # セルリストの最大長を10に制限

class Clustering:
    def __init__(self, df: pl.DataFrame, config: Config):
        logger.debug("Clustering.__init__: 開始")
        logger.debug(f"Clustering.__init__: 入力データ - 行数: {df.height}, 列数: {len(df.columns)}")
        
        self.config = config
        self.x = df.drop(LABEL)
        self.y_true = df.select(LABEL)
        logger.debug(f"Clustering.__init__: 特徴量データ - 行数: {self.x.height}, 列数: {len(self.x.columns)}")
        logger.debug(f"Clustering.__init__: ラベルデータ - 行数: {self.y_true.height}, 列数: {len(self.y_true.columns)}")
        
        self.y_pred = None
        self.method = None  # クラスタリング手法
        self.n_clusters_used = None  # 使用したクラスタ数（k-meansの場合）
        logger.debug("Clustering.__init__: 完了")
    
    def set_date(self, date: str):
        self.date = date
    
    def _set_method(self, n_clusters: int = None):
        """クラスタリング手法を設定"""
        method_name = self.config.get("clustering_method")
        logger.debug(f"Clustering._set_method: 開始 - 手法={method_name}, n_clusters={n_clusters}")
        
        match method_name:
            case "kmeans":
                if n_clusters is None:
                    raise ValueError("n_clusters must be specified for k-means")
                logger.debug(f"Clustering._set_method: KMeansを初期化 (n_clusters={n_clusters})")
                self.method = cluster.KMeans(n_clusters=n_clusters, random_state=42)
                self.n_clusters_used = n_clusters
            case "dbscan":
                logger.debug("Clustering._set_method: DBSCANを初期化")
                self.method = cluster.DBSCAN()
                self.n_clusters_used = None
            case _:
                raise ValueError(f"Invalid clustering method: {method_name}")
        
        logger.debug("Clustering._set_method: 完了")

    def fit_predict(self, n_clusters: int = None):
        """クラスタリングを実行"""
        logger.debug(f"Clustering.fit_predict: 開始 - n_clusters={n_clusters}")
        logger.debug(f"Clustering.fit_predict: 特徴量データ形状 - 行数: {self.x.height}, 列数: {len(self.x.columns)}")
        
        # 毎回新しいインスタンスを作成（k-meansの場合は異なるn_clustersで試すため）
        self._set_method(n_clusters)
        
        logger.debug("Clustering.fit_predict: クラスタリングを実行中...")
        x_array = self.x.to_numpy() if hasattr(self.x, 'to_numpy') else np.array(self.x)
        logger.debug(f"Clustering.fit_predict: NumPy配列形状 = {x_array.shape}")
        
        self.y_pred = self.method.fit_predict(x_array)
        logger.debug("Clustering.fit_predict: クラスタリング完了")
        logger.debug(f"Clustering.fit_predict: 予測結果の形状 = {self.y_pred.shape}")
        logger.debug(f"Clustering.fit_predict: ユニークなクラスタ数 = {len(np.unique(self.y_pred))}")
        logger.debug(f"Clustering.fit_predict: ノイズポイント数 = {np.sum(self.y_pred == -1)}")
    
    def get_internal_metrics(self) -> dict:
        """内部評価指標（DB係数、CH係数）を計算"""
        logger.debug("Clustering.get_internal_metrics: 開始")
        
        # xをnumpy配列に変換
        x_array = self.x.to_numpy() if hasattr(self.x, 'to_numpy') else np.array(self.x)
        logger.debug(f"Clustering.get_internal_metrics: 特徴量配列形状 = {x_array.shape}")
        
        # ノイズポイント（-1）がある場合は除外
        mask = self.y_pred != -1
        n_noise = np.sum(~mask)
        logger.debug(f"Clustering.get_internal_metrics: ノイズポイント数 = {n_noise}, 有効ポイント数 = {np.sum(mask)}")
        
        if np.sum(mask) == 0:
            logger.warning("Clustering.get_internal_metrics: 有効ポイントが0のため、NaNを返します")
            return {
                "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan
            }
        
        x_filtered = x_array[mask]
        y_pred_filtered = self.y_pred[mask]
        logger.debug(f"Clustering.get_internal_metrics: フィルタ後データ形状 = {x_filtered.shape}")
        
        # クラスタが1つしかない場合は計算できない
        n_unique_clusters = len(np.unique(y_pred_filtered))
        logger.debug(f"Clustering.get_internal_metrics: ユニークなクラスタ数 = {n_unique_clusters}")
        
        if n_unique_clusters < 2:
            logger.warning("Clustering.get_internal_metrics: クラスタ数が1以下のため、NaNを返します")
            return {
                "davies_bouldin": np.nan,
                "calinski_harabasz": np.nan
            }
        
        # DB係数（Davies-Bouldin Index）
        logger.debug("Clustering.get_internal_metrics: DB係数を計算中...")
        davies_bouldin = metrics.davies_bouldin_score(x_filtered, y_pred_filtered)
        logger.debug(f"Clustering.get_internal_metrics: DB係数 = {davies_bouldin:.4f}")
        
        # CH係数（Calinski-Harabasz Index）
        logger.debug("Clustering.get_internal_metrics: CH係数を計算中...")
        calinski_harabasz = metrics.calinski_harabasz_score(x_filtered, y_pred_filtered)
        logger.debug(f"Clustering.get_internal_metrics: CH係数 = {calinski_harabasz:.4f}")
        
        logger.debug("Clustering.get_internal_metrics: 完了")
        return {
            "davies_bouldin": davies_bouldin,
            "calinski_harabasz": calinski_harabasz
        }
    
    def evaluate(self, date: str, clustering_method: str):
        logger.debug("Clustering.evaluate: 開始")
        
        # y_trueを配列に変換
        y_true_array = self.y_true.to_numpy().flatten()
        logger.debug(f"Clustering.evaluate: 真のラベル配列形状 = {y_true_array.shape}")
        logger.debug(f"Clustering.evaluate: ユニークな真のラベル数 = {len(np.unique(y_true_array))}")
        
        # ラベル名を数値IDにマッピング（confusion_matrix用）
        label_names = np.unique(y_true_array)
        label_to_id = {label: idx for idx, label in enumerate(label_names)}
        y_true_numeric = np.array([label_to_id[label] for label in y_true_array])
        logger.debug(f"Clustering.evaluate: ラベル名を数値IDにマッピング完了")
        
        # 分布（予測結果、真のラベル）を比較する
        y_true_counts = pl.DataFrame({
            LABEL: y_true_array
        }).group_by(LABEL).agg(pl.count().alias("count")).sort(LABEL)
        
        y_pred_counts = pl.DataFrame({
            "cluster": self.y_pred
        }).group_by("cluster").agg(pl.count().alias("count")).sort("cluster")
        
        logger.info("=== 分布の比較 ===")
        logger.info("真のラベルの分布:")
        # 統計情報のみを表示（列名の大量出力を避ける）
        logger.info(f"  ユニークなラベル数: {len(y_true_counts)}")
        # 簡潔に表示（列名の出力を抑制）
        for row in y_true_counts.iter_rows(named=True):
            logger.info(f"    {row[LABEL]}: {row['count']}件")
        logger.info("予測クラスタの分布:")
        logger.info(f"  ユニークなクラスタ数: {len(y_pred_counts)}")
        # 簡潔に表示（列名の出力を抑制）
        for row in y_pred_counts.iter_rows(named=True):
            logger.info(f"    クラスタ {row['cluster']}: {row['count']}件")

        # クラスタ数を比較する
        n_true_labels = len(np.unique(y_true_array))
        n_pred_clusters = len(np.unique(self.y_pred[self.y_pred != -1]))  # -1はノイズとして除外
        if n_true_labels * 2 < n_pred_clusters:
            logger.error(f"Clustering.evaluate: 真のラベル数({n_true_labels}) * 2 < 予測クラスタ数({n_pred_clusters}) のため、評価を中断します")
            return None, None
        n_noise = np.sum(self.y_pred == -1)
        
        logger.info("=== クラスタ数の比較 ===")
        logger.info(f"真のラベル数: {n_true_labels}")
        logger.info(f"予測クラスタ数: {n_pred_clusters}")
        if n_noise > 0:
            logger.info(f"ノイズポイント数: {n_noise}")

        # 予測クラスタのユニークな値を取得（-1（ノイズ）を含む）
        unique_clusters_all = np.unique(self.y_pred)
        # -1（ノイズ）を除外したクラスタ番号
        unique_clusters = unique_clusters_all[unique_clusters_all != -1]
        unique_clusters = np.sort(unique_clusters)  # ソート
        
        logger.debug(f"Clustering.evaluate: ユニークなクラスタ数（ノイズ除く）= {len(unique_clusters)}")
        logger.debug(f"Clustering.evaluate: ユニークなクラスタ = {unique_clusters}")
        
        # クラスタが存在しない場合（すべてノイズ）の処理
        if len(unique_clusters) == 0:
            logger.warning("すべてのデータがノイズとして分類されました。混同行列を作成できません。")
            mapping_with_names = {}
            cm = None
        else:
            # 手動で混同行列を作成
            # 行: 真のラベル（label_namesの順序）、列: 予測クラスタ（unique_clustersの順序）
            n_labels = len(label_names)
            n_clusters = len(unique_clusters)
            cm = np.zeros((n_labels, n_clusters), dtype=int)
            
            # クラスタIDから列インデックスへのマッピング
            cluster_to_col = {cluster_id: col_idx for col_idx, cluster_id in enumerate(unique_clusters)}
            
            # 各サンプルについてカウント
            for i in range(len(y_true_numeric)):
                label_idx = y_true_numeric[i]
                cluster_id = self.y_pred[i]
                
                # ノイズ（-1）は除外
                if cluster_id != -1 and cluster_id in cluster_to_col:
                    col_idx = cluster_to_col[cluster_id]
                    cm[label_idx, col_idx] += 1
            
            logger.debug(f"Clustering.evaluate: 混同行列の形状 = {cm.shape}")
            logger.debug(f"Clustering.evaluate: 真のラベル数 = {n_labels}, 予測クラスタ数 = {n_clusters}")
            
            # ハンガリアンアルゴリズムで対応関係を見つける
            row_indices, col_indices = linear_sum_assignment(cm, maximize=True)
            logger.debug(f"Clustering.evaluate: row_indicesの範囲 = [{min(row_indices) if len(row_indices) > 0 else 'N/A'}, {max(row_indices) if len(row_indices) > 0 else 'N/A'}]")
            logger.debug(f"Clustering.evaluate: col_indicesの範囲 = [{min(col_indices) if len(col_indices) > 0 else 'N/A'}, {max(col_indices) if len(col_indices) > 0 else 'N/A'}]")
            
            # row_indices: 真のラベルインデックス, col_indices: 予測クラスタインデックス（列インデックス）
            # クラスタインデックス（列インデックス） -> 真のラベルインデックスのマッピングを作成
            mapping = {col_idx: row_idx for row_idx, col_idx in zip(row_indices, col_indices)}

            mapping_with_names = {}
            for col_idx, label_idx in mapping.items():
                if 0 <= label_idx < len(label_names):
                    true_label_name = label_names[label_idx]
                    # 列インデックスから実際のクラスタIDを取得
                    cluster_id = unique_clusters[col_idx]
                    mapping_with_names[cluster_id] = true_label_name
                else:
                    logger.warning(f"クラスタ列インデックス {col_idx} に対応するラベルインデックス {label_idx} が範囲外です (label_namesのサイズ: {len(label_names)})")
        
        # 指標を計算する（数値IDを使用）
        ari = metrics.adjusted_rand_score(y_true_numeric, self.y_pred)
        nmi = metrics.normalized_mutual_info_score(y_true_numeric, self.y_pred)
        homogeneity = metrics.homogeneity_score(y_true_numeric, self.y_pred)
        completeness = metrics.completeness_score(y_true_numeric, self.y_pred)
        v_measure = metrics.v_measure_score(y_true_numeric, self.y_pred)

        # purity / entropy（ノイズ -1 を除いた混同行列 cm から計算）
        purity = np.nan
        entropy = np.nan
        if cm is not None and cm.size > 0:
            col_sums = cm.sum(axis=0)
            total_assigned = int(col_sums.sum())
            if total_assigned > 0:
                # purity = (各クラスタで最頻ラベル数の合計) / (割り当て総数)
                purity = float(cm.max(axis=0).sum() / total_assigned)

                # entropy = クラスタサイズで重み付けした平均エントロピー（自然対数）
                entropies = []
                weights = []
                for j in range(cm.shape[1]):
                    n_j = int(col_sums[j])
                    if n_j == 0:
                        continue
                    p = cm[:, j].astype(float) / n_j
                    p = p[p > 0]
                    ent_j = float(-(p * np.log(p)).sum())
                    entropies.append(ent_j)
                    weights.append(n_j)
                if weights:
                    entropy = float(np.average(entropies, weights=weights))
        
        logger.info("=== 評価指標 ===")
        logger.info(f"Adjusted Rand Index (ARI): {ari:.4f}")
        logger.info(f"Normalized Mutual Information (NMI): {nmi:.4f}")
        logger.info(f"Homogeneity Score: {homogeneity:.4f}")
        logger.info(f"Completeness Score: {completeness:.4f}")
        logger.info(f"V-measure Score: {v_measure:.4f}")
        logger.info(f"Purity: {purity:.4f}" if not np.isnan(purity) else "Purity: NaN")
        logger.info(f"Entropy: {entropy:.4f}" if not np.isnan(entropy) else "Entropy: NaN")
        
        logger.info("=== クラスタとラベルのマッピング ===")
        for cluster_idx, label_name in sorted(mapping_with_names.items()):
            logger.info(f"クラスタ {cluster_idx} -> ラベル: {label_name}")
        
        # 混同行列を可視化（クラスタが存在する場合のみ）
        if cm is not None and cm.size > 0:
            self._plot_confusion_matrix(cm, label_names, mapping_with_names, y_true_array, date, clustering_method, unique_clusters)
        else:
            logger.warning("混同行列が空のため、プロットをスキップします。")

        # 評価指標とconfigを保存
        metrics_dict = {
            "ari": ari,
            "nmi": nmi,
            "homogeneity": homogeneity,
            "completeness": completeness,
            "v_measure": v_measure,
            "purity": purity,
            "entropy": entropy,
            "n_true_labels": n_true_labels,
            "n_pred_clusters": n_pred_clusters,
            "n_noise": int(n_noise),
        }
        
        # k-meansの場合は使用したクラスタ数も記録
        if self.n_clusters_used is not None:
            metrics_dict["n_clusters_used"] = self.n_clusters_used
        
        # 個別保存（k-meansの場合は後でまとめるので、ここでは保存しない）
        save_individual = self.config.get("clustering_method") != "kmeans"
        if save_individual:
            self._save_results(metrics_dict, mapping_with_names)

        return mapping_with_names, metrics_dict
    
    def _plot_confusion_matrix(self, cm: np.ndarray, label_names: np.ndarray, mapping_with_names: dict, y_true_array: np.ndarray, date: str, clustering_method: str, unique_clusters: np.ndarray):
        """混同行列を可視化して保存"""
        # 空の配列チェック
        if cm is None or cm.size == 0:
            logger.warning("混同行列が空のため、プロットをスキップします。")
            return
        
        # 結果を保存するディレクトリを作成
        output_dir = Path("results") / f"{clustering_method}_{date}"
        output_dir.mkdir(exist_ok=True)
        
        # タイムスタンプ付きファイル名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # k-meansの場合はクラスタ数もファイル名に含める
        if self.n_clusters_used is not None:
            filename = f"confusion_matrix_{timestamp}_k{self.n_clusters_used}.png"
        else:
            filename = f"confusion_matrix_{timestamp}.png"
        output_path = output_dir / filename
        
        # 混同行列のサイズを取得
        cm_shape = cm.shape
        logger.debug(f"_plot_confusion_matrix: 混同行列の形状 = {cm_shape}")
        n_labels = cm_shape[0]  # 実際のcmの行数（True Labelの数）
        n_clusters = cm_shape[1]  # 実際のcmの列数（予測クラスタの数）
        
        # 列数が0の場合はスキップ
        if n_clusters == 0:
            logger.warning("混同行列の列数が0のため、プロットをスキップします。")
            return
        
        logger.debug(f"_plot_confusion_matrix: n_labels = {n_labels}, n_clusters = {n_clusters}")
        logger.debug(f"_plot_confusion_matrix: label_namesの数 = {len(label_names)}")
        logger.debug(f"_plot_confusion_matrix: unique_clusters = {unique_clusters}")
        
        # label_namesの数とcmの行数が一致することを確認（evaluateで既に調整済み）
        if len(label_names) != n_labels:
            logger.warning(f"_plot_confusion_matrix: label_namesの数({len(label_names)})とcmの行数({n_labels})が一致しません")
            # cmの行数に合わせてlabel_namesを調整
            if len(label_names) > n_labels:
                label_names = label_names[:n_labels]
            else:
                # 不足している場合は番号で補完（通常は発生しない）
                additional_labels = [f"Label_{i}" for i in range(len(label_names), n_labels)]
                label_names = np.concatenate([label_names, additional_labels])
        
        # unique_clustersの数とcmの列数が一致することを確認
        if len(unique_clusters) != n_clusters:
            logger.warning(f"_plot_confusion_matrix: unique_clustersの数({len(unique_clusters)})とcmの列数({n_clusters})が一致しません")
            # cmの列数に合わせてunique_clustersを調整（通常は発生しない）
            if len(unique_clusters) > n_clusters:
                unique_clusters = unique_clusters[:n_clusters]
            else:
                # 不足している場合は補完（通常は発生しない）
                additional_clusters = np.arange(len(unique_clusters), n_clusters)
                unique_clusters = np.concatenate([unique_clusters, additional_clusters])
        
        # クラスタのラベル名を準備（実際のクラスタ番号を使用: C0, C1, C2, ...）
        # unique_clustersはcmの列インデックスと対応している
        cluster_labels = [f"C{cluster_id}" for cluster_id in unique_clusters]
        logger.debug(f"_plot_confusion_matrix: クラスタラベル = {cluster_labels[:10]}..." if len(cluster_labels) > 10 else f"_plot_confusion_matrix: クラスタラベル = {cluster_labels}")
        
        # 混同行列を正規化（行方向の割合で表示）
        cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-6)
        logger.debug(f"_plot_confusion_matrix: cm_normalizedの形状 = {cm_normalized.shape}")
        
        # 図のサイズを設定
        fig, ax = plt.subplots(figsize=(max(12, n_clusters * 0.8), max(10, n_labels * 0.6)))
        
        # アノテーションテキストを作成（実際の数値と正規化された値を両方表示）
        # アノテーションテキストを作成（実際の数値と正規化された値を両方表示）
        # cm_normalizedの形状に合わせて作成
        annot_text = np.empty((cm_normalized.shape[0], cm_normalized.shape[1]), dtype=object)
        for i in range(cm_normalized.shape[0]):
            for j in range(cm_normalized.shape[1]):
                count = int(cm[i, j])
                ratio = cm_normalized[i, j]
                if count > 0:
                    annot_text[i, j] = f"{count}\n({ratio:.2f})"
                else:
                    annot_text[i, j] = ""
        
        logger.debug(f"_plot_confusion_matrix: annot_textの形状 = {annot_text.shape}")
        logger.debug(f"_plot_confusion_matrix: cm_normalizedの形状 = {cm_normalized.shape}")
        
        # 形状が一致しているか確認
        if annot_text.shape != cm_normalized.shape:
            logger.error(f"_plot_confusion_matrix: 形状が一致しません - annot_text: {annot_text.shape}, cm_normalized: {cm_normalized.shape}")
            raise ValueError(f"Shape mismatch: annot_text {annot_text.shape} != cm_normalized {cm_normalized.shape}")
        
        # seabornでヒートマップを作成
        sns.heatmap(
            cm_normalized,
            annot=annot_text,
            fmt='',
            cmap='Blues',
            xticklabels=cluster_labels,
            yticklabels=label_names,
            cbar_kws={'label': 'Ratio'},
            ax=ax,
            linewidths=0.5,
            linecolor='gray'
        )
        
        # ラベルとタイトルを設定
        ax.set_xlabel('Predicted Cluster', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix (number: count, parentheses: normalized ratio)', fontsize=14, fontweight='bold', pad=20)
        
        # レイアウトを調整
        plt.tight_layout()
        
        # 保存
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("=== 混同行列を保存しました ===")
        logger.info(f"保存先: {output_path}")
    
    def _save_results(self, metrics_dict: dict, mapping_with_names: dict):
        """評価指標とconfigをCSVに保存"""
        # 結果を保存するディレクトリを作成
        output_dir = Path("results") / f"{self.config.get('clustering_method')}_{self.date}"
        output_dir.mkdir(exist_ok=True)
        
        # タイムスタンプ付きファイル名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # k-meansの場合はクラスタ数もファイル名に含める
        if self.n_clusters_used is not None:
            filename = f"evaluation_{timestamp}_k{self.n_clusters_used}.csv"
        else:
            filename = f"evaluation_{timestamp}.csv"
        output_path = output_dir / filename
        
        # configの内容を取得
        config_dict = self.config.get_all()
        
        # マッピングを文字列として保存
        mapping_str = ", ".join([f"{k}:{v}" for k, v in sorted(mapping_with_names.items())])
        
        # 全ての情報を1行のDataFrameにまとめる
        results_dict = {
            **config_dict,  # configの内容
            **metrics_dict,  # 評価指標
            "mapping": mapping_str,  # クラスタとラベルのマッピング
        }
        
        # DataFrameを作成してCSVに保存
        results_df = pl.DataFrame([results_dict])
        results_df.write_csv(output_path)
        
        logger.info("=== 結果を保存しました ===")
        logger.info(f"保存先: {output_path}")