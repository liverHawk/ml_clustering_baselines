import polars as pl
from pathlib import Path
import logging
import coloredlogs

from .config import Config


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
coloredlogs.install(level='DEBUG', logger=logger)

# Polarsの設定: 列名の大量出力を抑制（エラーメッセージ含む）
pl.Config.set_tbl_cols(10)  # 最大10列まで表示
pl.Config.set_fmt_table_cell_list_len(10)  # セルリストの最大長を10に制限


CATEGORIES_DICT = {
    "CICIDS2017_flow_improved": ["Protocol", "Src Port", "Dst Port"],
    "CSECICIDS2018_improved": ["Protocol", "Src Port", "Dst Port"],
}

LABEL = "Label"


def load_data(path: Path) -> pl.DataFrame:
    logger.debug(f"load_data: データパス = {path}")
    csv_files = list(path.glob("*.csv"))
    logger.debug(f"load_data: 見つかったCSVファイル数 = {len(csv_files)}")

    dfs = []
    for i, fp in enumerate(csv_files):
        logger.debug(f"load_data: ファイル {i+1}/{len(csv_files)} を読み込み中: {fp.name}")
        df = pl.read_csv(fp)
        logger.debug(f"load_data: ファイル {fp.name} - 行数: {df.height}, 列数: {len(df.columns)}")
        dfs.append(df)

    logger.debug(f"load_data: 全ファイルを結合中...")
    result = pl.concat(dfs)
    logger.debug(f"load_data: 結合完了 - 最終行数: {result.height}, 最終列数: {len(result.columns)}")
    return result


def preprocess_data(df: pl.LazyFrame, config: Config) -> pl.DataFrame:
    logger.debug("preprocess_data: 開始")
    # LazyFrameをDataFrameに変換（必要に応じて）
    if isinstance(df, pl.LazyFrame):
        logger.debug("preprocess_data: LazyFrameをDataFrameに変換中...")
        df = df.collect()
    logger.debug(f"preprocess_data: 入力データ - 行数: {df.height}, 列数: {len(df.columns)}")
    
    logger.debug("preprocess_data: normalize_data を実行中...")
    df = normalize_data(df, config)
    logger.debug(f"preprocess_data: normalize_data 完了 - 行数: {df.height}, 列数: {len(df.columns)}")

    logger.debug("preprocess_data: category_processing を実行中...")
    df = category_processing(df, config)
    logger.debug(f"preprocess_data: category_processing 完了 - 行数: {df.height}, 列数: {len(df.columns)}")
    logger.debug("preprocess_data: 完了")
    return df


def category_processing(df: pl.DataFrame, config: Config) -> pl.DataFrame:
    logger.debug("category_processing: 開始")
    cols = df.columns
    dataset_name = config.get("dataset_name")
    category_method = config.get("category_method")
    logger.debug(f"category_processing: データセット={dataset_name}, カテゴリ処理方法={category_method}")
    logger.debug(f"category_processing: 入力データ - 行数: {df.height}, 列数: {len(cols)}")

    categories = CATEGORIES_DICT[dataset_name]
    logger.debug(f"category_processing: カテゴリ列 = {categories}")
    
    try:
        logger.debug("category_processing: カテゴリ列を選択中...")
        df_categories = df.select(categories)
        logger.debug(f"category_processing: df_categories - 行数: {df_categories.height}, 列数: {len(df_categories.columns)}")
        
        logger.debug("category_processing: その他の列を選択中...")
        df_others = df.select([col for col in cols if col not in categories])
        logger.debug(f"category_processing: df_others - 行数: {df_others.height}, 列数: {len(df_others.columns)}")
    except Exception as e:
        # エラー時に列名の大量出力を避けるため、列数のみを表示
        logger.error(f"category_processing: エラー発生 - {type(e).__name__}: {str(e)}")
        raise RuntimeError(
            f"カテゴリ列の選択に失敗しました。"
            f"データセット: {dataset_name}, "
            f"必要なカテゴリ: {categories}, "
            f"データの列数: {len(cols)}"
        ) from e

    match category_method:
        case "one-hot":
            # まず正規化してからワンホットエンコーディング
            logger.debug("category_processing: カテゴリ列を正規化中...")
            # カテゴリ列のみを含むDataFrameなので、すべての列を正規化
            # normalize_method = config.get("normalize_method")
            # df_categories_normalized = _normalize(df_categories, categories, normalize_method)
            # logger.debug(f"category_processing: カテゴリ列の正規化完了 - 列数: {len(df_categories_normalized.columns)}")
            
            logger.debug("category_processing: ワンホットエンコーディングを実行中...")
            df_categories = df_categories.to_dummies()
            logger.debug(f"category_processing: ワンホットエンコーディング完了 - 列数: {len(df_categories.columns)}")
        case "normalize":
            logger.debug("category_processing: カテゴリ列を正規化中...")
            # カテゴリ列のみを含むDataFrameなので、すべての列を正規化
            normalize_method = config.get("normalize_method")
            df_categories = _normalize(df_categories, categories, normalize_method)
            logger.debug(f"category_processing: カテゴリ列の正規化完了 - 列数: {len(df_categories.columns)}")
        case "delete":
            logger.debug("category_processing: カテゴリ列を削除中...")
            df_categories = df_categories.drop(categories)
            logger.debug(f"category_processing: カテゴリ列の削除完了 - 列数: {len(df_categories.columns)}")
        case _:
            raise ValueError(f"Invalid category method: {category_method}")

    # カテゴリ列とその他の列は列方向に結合したいので horizontal に連結する
    try:
        logger.debug("category_processing: データフレームを結合中...")
        logger.debug(f"category_processing: df_others列数={len(df_others.columns)}, df_categories列数={len(df_categories.columns)}")
        df_final = pl.concat([df_others, df_categories], how="horizontal")
        logger.debug(f"category_processing: 結合完了 - 最終行数: {df_final.height}, 最終列数: {len(df_final.columns)}")
    except Exception as e:
        # エラー時に列名の大量出力を避けるため、列数のみを表示
        logger.error(f"category_processing: 結合エラー - {type(e).__name__}: {str(e)}")
        raise RuntimeError(
            f"データフレームの結合に失敗しました。"
            f"df_othersの列数: {len(df_others.columns)}, "
            f"df_categoriesの列数: {len(df_categories.columns)}"
        ) from e
    logger.debug("category_processing: 完了")

    df_final = df_final.drop(["Timestamp", "Src IP", "Dst IP"])

    df_final = df_final.with_columns(
        pl.when(pl.col("Label").str.contains("Attempted")).then(pl.lit("BENIGN")).otherwise(pl.col("Label")).alias("Label")
    )

    df_final = df_final.filter(
        pl.col("Label") != "BENIGN"
    )

    df_final = df_final.filter(
        pl.col("Label").is_in(config.get("clustering_labels"))
    )

    with open("label.txt", "w") as f:
        for label in df_final.select("Label").unique().to_series().to_list():
            f.write(f"- {label}\n")

    df_final = sampling_data(df_final, config)
    return df_final


def sampling_data(df: pl.DataFrame, config: Config) -> pl.DataFrame:
    n_sampling = config.get("n_sampling")
    if n_sampling is None:
        n_sampling = 10
    elif n_sampling == "all":
        return df

    logger.debug(f"sampling_data: サンプリング数 = {n_sampling}")
    df_samples = []
    labels = df["Label"].unique().to_list()
    for label in labels:
        df_label = df.filter(pl.col("Label") == label)
        label_count = df_label.height
        # サンプリング数がデータ数より大きい場合は、データ数に制限
        actual_n_sampling = min(n_sampling, label_count)
        logger.debug(f"sampling_data: ラベル '{label}' - データ数: {label_count}, サンプリング数: {actual_n_sampling}")
        df_sample = df_label.sample(actual_n_sampling)
        df_samples.append(df_sample)
    df_sampled = pl.concat(df_samples)
    logger.debug(f"sampling_data: サンプリング完了 - 行数: {df_sampled.height}, 列数: {len(df_sampled.columns)}")
    return df_sampled

def normalize_data(df: pl.DataFrame, config: Config, category: bool = False) -> pl.DataFrame:
    logger.debug(f"normalize_data: 開始 (category={category})")
    logger.debug(f"normalize_data: 入力データ - 行数: {df.height}, 列数: {len(df.columns)}")
    
    origin_categories = CATEGORIES_DICT[config.get("dataset_name")]
    logger.debug(f"normalize_data: 元のカテゴリ列 = {origin_categories}")
    
    categories = []
    logger.debug("normalize_data: カテゴリ列を検索中...")
    for col in df.columns:
        for cate in origin_categories:
            if cate in col:
                categories.append(col)
                break
    logger.debug(f"normalize_data: 見つかったカテゴリ列数 = {len(categories)}")

    label = LABEL
    if category:
        logger.debug("normalize_data: category=True の処理")
        exclude_cols = [label] + categories
        logger.debug(f"normalize_data: 除外列数 = {len(exclude_cols)}")
        try:
            df_excluded = df.select(exclude_cols)
            normalize_col = list(set(df.columns) - set(exclude_cols))
            logger.debug(f"normalize_data: 正規化対象列数 = {len(normalize_col)}")
            df_nomalized = df.select(normalize_col)
        except Exception as e:
            logger.error(f"normalize_data: 列選択エラー - {type(e).__name__}: {str(e)}")
            raise RuntimeError(
                f"正規化対象列の選択に失敗しました。"
                f"データの列数: {len(df.columns)}"
            ) from e

        logger.debug(f"normalize_data: 正規化を実行中 (method={config.get('normalize_method')})...")
        df_nomalized = _normalize(df_nomalized, normalize_col, config.get("normalize_method"))
        logger.debug("normalize_data: 正規化完了")
        
        # 正規化したカラムを元の除外カラムと列方向に結合
        try:
            logger.debug("normalize_data: データフレームを結合中...")
            logger.debug(f"normalize_data: df_excluded列数={len(df_excluded.columns)}, df_nomalized列数={len(df_nomalized.columns)}")
            df_final = pl.concat([df_excluded, df_nomalized], how="horizontal")
            logger.debug(f"normalize_data: 結合完了 - 最終列数: {len(df_final.columns)}")
        except Exception as e:
            logger.error(f"normalize_data: 結合エラー - {type(e).__name__}: {str(e)}")
            raise RuntimeError(
                f"データフレームの結合に失敗しました。"
                f"df_excludedの列数: {len(df_excluded.columns)}, "
                f"df_nomalizedの列数: {len(df_nomalized.columns)}"
            ) from e

        logger.debug("normalize_data: 完了 (category=True)")
        return df_final
    else:
        logger.debug("normalize_data: category=False の処理")
        exclude_cols = list(set(df.columns) - set(categories))
        logger.debug(f"normalize_data: 除外列数 = {len(exclude_cols)}, カテゴリ列数 = {len(categories)}")

        try:
            # categoriesを除外した列を選択
            logger.debug("normalize_data: 除外列を選択中...")
            df_tmp = df.select(exclude_cols)
            logger.debug(f"normalize_data: df_tmp - 行数: {df_tmp.height}, 列数: {len(df_tmp.columns)}")
            
            # 元のdfからcategoriesを選択（df_tmpからではない）
            logger.debug("normalize_data: カテゴリ列を選択中...")
            df_normalized = df.select(categories)
            logger.debug(f"normalize_data: df_normalized - 行数: {df_normalized.height}, 列数: {len(df_normalized.columns)}")
        except Exception as e:
            logger.error(f"normalize_data: 列選択エラー - {type(e).__name__}: {str(e)}")
            raise RuntimeError(
                f"正規化対象列の選択に失敗しました。"
                f"データの列数: {len(df.columns)}, "
                f"必要なカテゴリ: {categories}"
            ) from e

        logger.debug(f"normalize_data: 正規化を実行中 (method={config.get('normalize_method')})...")
        df_normalized = _normalize(df_normalized, categories, config.get("normalize_method"))
        logger.debug("normalize_data: 正規化完了")

        # 正規化済みのカテゴリ列を元のフレームと列方向に結合
        try:
            logger.debug("normalize_data: データフレームを結合中...")
            logger.debug(f"normalize_data: df_tmp列数={len(df_tmp.columns)}, df_normalized列数={len(df_normalized.columns)}")
            df_final = pl.concat([df_tmp, df_normalized], how="horizontal")
            logger.debug(f"normalize_data: 結合完了 - 最終列数: {len(df_final.columns)}")
        except Exception as e:
            logger.error(f"normalize_data: 結合エラー - {type(e).__name__}: {str(e)}")
            raise RuntimeError(
                f"データフレームの結合に失敗しました。"
                f"df_tmpの列数: {len(df_tmp.columns)}, "
                f"df_normalizedの列数: {len(df_normalized.columns)}"
            ) from e
        logger.debug("normalize_data: 完了 (category=False)")
        return df_final


def _normalize(df: pl.DataFrame, cols: list[str], method: str) -> pl.DataFrame:
    logger.debug(f"_normalize: 開始 - 方法={method}, 対象列数={len(cols)}")
    match method:
        case "min-max":
            logger.debug("_normalize: min-max正規化を実行中...")
            result = df.with_columns([
                ((pl.col(col) - pl.col(col).min()) / (pl.col(col).max() - pl.col(col).min() + 1e-6)).alias(col)
                for col in cols
            ])
            logger.debug("_normalize: min-max正規化完了")
            return result
        case "z-score":
            logger.debug("_normalize: z-score正規化を実行中...")
            result = df.with_columns([
                ((pl.col(col) - pl.col(col).mean()) / (pl.col(col).std() + 1e-6)).alias(col)
                for col in cols
            ])
            logger.debug("_normalize: z-score正規化完了")
            return result
        case _:
            raise ValueError(f"Invalid normalize method: {method}")

