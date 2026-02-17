import json
import resource
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import polars as pl
import logging
import coloredlogs

from lib.config import Config
from lib.data import load_data, preprocess_data, LABEL
from lib.clustering import Clustering
from lib.db import save_experiment_result

size = 32 * 1024 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (size, size))
# ロギング設定
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
coloredlogs.install(level='DEBUG', logger=logger)

# matplotlibのフォントマネージャーのログを抑制
logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)

# エラーログファイルハンドラーを追加する関数
def setup_error_log_file_handler(output_dir: Path, clustering_method: str, date: str):
    """エラーログをファイルに書き出すハンドラーを設定"""
    output_dir.mkdir(exist_ok=True)
    error_log_path = output_dir / "error.log"
    
    # 既存のハンドラーをチェック（同じファイルパスのハンドラーが既に存在する場合は追加しない）
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == str(error_log_path.absolute()):
            logger.debug(f"エラーログファイルハンドラーは既に設定されています: {error_log_path}")
            return handler
    
    # ファイルハンドラーを作成（ERRORレベル以上のみ）
    file_handler = logging.FileHandler(error_log_path, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.ERROR)
    
    # フォーマッターを設定
    formatter = logging.Formatter(
        '%(asctime)s %(name)s[%(process)d] %(levelname)s %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    
    # ルートロガーにハンドラーを追加（すべてのモジュールのエラーをキャッチ）
    root_logger.addHandler(file_handler)
    
    logger.info(f"エラーログファイルを設定しました: {error_log_path}")
    return file_handler

def plot_internal_metrics(results: list, output_dir: Path, date: str):
    """内部評価指標を可視化"""
    n_clusters_list = [r["n_clusters"] for r in results]
    db_scores = [r["davies_bouldin"] for r in results]
    ch_scores = [r["calinski_harabasz"] for r in results]
    
    # NaNを除外（DB係数またはCH係数のいずれかが有効なものを使用）
    valid_indices = [i for i in range(len(results)) if not (np.isnan(db_scores[i]) and np.isnan(ch_scores[i]))]
    if not valid_indices:
        logger.warning("有効な内部評価指標がありません")
        return
    
    n_clusters_valid = [n_clusters_list[i] for i in valid_indices]
    db_valid = [db_scores[i] for i in valid_indices]
    ch_valid = [ch_scores[i] for i in valid_indices]
    
    # 2つのサブプロットを作成
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # DB係数
    axes[0].plot(n_clusters_valid, db_valid, marker='o', linewidth=2, markersize=8, color='orange')
    axes[0].set_xlabel('Number of Clusters', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Davies-Bouldin Index', fontsize=12, fontweight='bold')
    axes[0].set_title('Davies-Bouldin Index (lower is better)', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(n_clusters_valid)
    
    # CH係数
    axes[1].plot(n_clusters_valid, ch_valid, marker='o', linewidth=2, markersize=8, color='green')
    axes[1].set_xlabel('Number of Clusters', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Calinski-Harabasz Index', fontsize=12, fontweight='bold')
    axes[1].set_title('Calinski-Harabasz Index (higher is better)', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(n_clusters_valid)
    
    plt.tight_layout()
    
    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"internal_metrics_{timestamp}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info("=== 内部評価指標のプロットを保存しました ===")
    logger.info(f"保存先: {output_path}")


def _csv_safe_value(v):
    """CSV/DataFrame 用にネストした値や numpy をスカラーに変換する。"""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (np.integer, np.floating)):
        return float(v) if isinstance(v, np.floating) else int(v)
    return v


def _csv_safe_row(row: dict) -> dict:
    """1行分の辞書を CSV 出力可能な値だけに変換する。"""
    return {k: _csv_safe_value(v) for k, v in row.items()}


def main():
    logger.info("=" * 80)
    logger.info("Start clustering experiment")
    logger.info("=" * 80)
    
    config_path = Path(__file__).parent / "config.yaml"
    logger.debug(f"main: 設定ファイルパス = {config_path}")
    
    config = Config(config_path)
    logger.debug("main: 設定を読み込み完了")
    logger.debug(f"main: 設定内容 = {config.get_all()}")

    if config.get("debug"):
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
    
    data_path = Path(config.get("data_path")) / config.get("dataset_name")
    logger.debug(f"main: データパス = {data_path}")

    try:
        logger.debug("main: データ読み込み開始")
        df = load_data(data_path)
        logger.debug(f"main: データ読み込み完了 - 行数: {df.height}, 列数: {len(df.columns)}")
        
        logger.debug("main: データ前処理開始")
        df = preprocess_data(df, config)
        logger.debug(f"main: データ前処理完了 - 行数: {df.height}, 列数: {len(df.columns)}")
    except Exception as e:
        # エラー時に列名の大量出力を避けるため、簡潔なエラーメッセージを表示
        logger.error("データの読み込みまたは前処理に失敗しました")
        logger.error(f"エラーの種類: {type(e).__name__}")
        logger.error(f"エラーメッセージ: {str(e)}")
        import traceback
        logger.error("トレースバック:")
        logger.error(traceback.format_exc())
        raise
    
    if config.get("debug"):
        for col in df.columns:
            logger.debug(f"main: 列名 = {col}")
    
    datetime_now = datetime.now().strftime("%Y%m%d_%H%M%S")

    clustering_method = config.get("clustering_method")
    logger.debug(f"main: クラスタリング手法 = {clustering_method}")
    logger.info(f"Clustering method: {clustering_method}")
    
    # エラーログファイルハンドラーを設定
    output_dir = Path("results") / f"{clustering_method}_{datetime_now}"
    error_file_handler = setup_error_log_file_handler(output_dir, clustering_method, datetime_now)
    
    if clustering_method == "kmeans":
        # k-meansの場合は真のクラス数の±4で実験
        logger.debug("main: k-means実験を開始")
        y_true = df.select(LABEL).to_numpy().flatten()
        n_true_labels = len(np.unique(y_true))
        logger.debug(f"main: 真のクラス数 = {n_true_labels}")
        
        logger.info(f"=== k-means実験: 真のクラス数={n_true_labels} ===")
        n_clusters_min = max(2, n_true_labels - 4)
        n_clusters_max = n_true_labels + 4
        logger.info(f"クラスタ数を {n_clusters_min} から {n_clusters_max} まで試します\n")
        logger.debug(f"main: 試行するクラスタ数範囲 = {n_clusters_min} ～ {n_clusters_max}")
        
        # 内部評価指標と外部評価指標を記録
        internal_metrics_results = []
        all_results = []
        
        # 真のクラス数の±4で実験
        for n_clusters in range(n_clusters_min, n_clusters_max + 1):
            logger.info('=' * 80)
            logger.info(f"--- n_clusters = {n_clusters} ---")
            logger.info('=' * 80)
            logger.debug("main: Clusteringインスタンスを作成中...")
            clustering = Clustering(df, config)
            clustering.set_date(datetime_now)
            logger.debug("main: fit_predictを実行中...")
            clustering.fit_predict(n_clusters=n_clusters)
            
            # 内部評価指標を計算
            logger.debug("main: 内部評価指標を計算中...")
            internal_metrics = clustering.get_internal_metrics()
            internal_metrics_results.append({
                "n_clusters": n_clusters,
                **internal_metrics
            })
            
            logger.info(f"  DB係数: {internal_metrics['davies_bouldin']:.4f}")
            logger.info(f"  CH係数: {internal_metrics['calinski_harabasz']:.4f}")
            
            # 評価を実行して結果を取得
            logger.debug("main: 外部評価指標を計算中...")
            mapping_with_names, metrics_dict = clustering.evaluate(datetime_now, clustering_method)

            # DB に保存
            try:
                save_experiment_result(
                    config_dict=config.get_all(),
                    clustering_method=clustering_method,
                    date=datetime_now,
                    metrics_dict=metrics_dict,
                    internal_metrics=internal_metrics,
                )
            except Exception:
                logger.exception("main: k-means 実験結果の DB 保存に失敗しました")

            # 全ての結果を記録（内部評価指標も含める）。ネストは文字列化して CSV 対応
            result_row = {
                **config.get_all(),  # configの内容
                **metrics_dict,  # 外部評価指標
                **internal_metrics,  # 内部評価指標
            }
            all_results.append(_csv_safe_row(result_row))
            logger.debug(f"main: n_clusters={n_clusters} の実験完了")
        
        # 結果をまとめてCSVに保存
        logger.debug("main: 結果をCSVに保存中...")
        output_dir = Path("results") / f"{clustering_method}_{datetime_now}"
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_path = output_dir / f"kmeans_summary_{timestamp}.csv"
        
        logger.debug(f"main: DataFrameを作成中... (行数: {len(all_results)})")
        results_df = pl.DataFrame(all_results)
        logger.debug("main: CSVに書き込み中...")
        results_df.write_csv(summary_path)
        
        logger.info("=== k-means実験結果をまとめて保存しました ===")
        logger.info(f"保存先: {summary_path}")
        logger.info(f"行数: {len(all_results)}")
        
        # 内部評価指標を可視化
        logger.debug("main: 内部評価指標を可視化中...")
        plot_internal_metrics(internal_metrics_results, output_dir, datetime_now)
        
    else:
        # DBSCANなどの自動推定アルゴリズムは1回だけ実行
        logger.debug(f"main: {clustering_method}実験を開始（自動推定）")
        logger.info(f"=== {clustering_method}実験（自動推定） ===\n")
        logger.debug("main: Clusteringインスタンスを作成中...")
        clustering = Clustering(df, config)
        clustering.set_date(datetime_now)
        logger.debug("main: fit_predictを実行中...")
        clustering.fit_predict()
        logger.debug("main: 内部評価指標を計算中...")
        internal_metrics = clustering.get_internal_metrics()
        logger.debug("main: 評価を実行中...")
        mapping_with_names, metrics_dict = clustering.evaluate(datetime_now, clustering_method)
        logger.debug(f"main: {clustering_method}実験完了")

        # metrics_dict が None の場合は（evaluate 側で評価中断）DB 保存をスキップ
        if metrics_dict is not None:
            try:
                save_experiment_result(
                    config_dict=config.get_all(),
                    clustering_method=clustering_method,
                    date=datetime_now,
                    metrics_dict=metrics_dict,
                    internal_metrics=internal_metrics,
                )
            except Exception:
                logger.exception("main: 実験結果の DB 保存に失敗しました")

    logger.info("=" * 80)
    logger.info("End clustering experiment")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
