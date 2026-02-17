from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import logging

from sqlalchemy import (
    create_engine,
    text,
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text,
)
from sqlalchemy.orm import declarative_base, sessionmaker


logger = logging.getLogger(__name__)


# SQLite データベース（results ディレクトリ配下）を使用
DB_PATH = Path("results") / "experiments.sqlite3"
DB_PATH.parent.mkdir(exist_ok=True)

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class ExperimentResult(Base):
    __tablename__ = "experiment_results"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # 実験メタ情報
    date = Column(String, index=True)  # main.py 内で使っている date 文字列
    clustering_method = Column(String, index=True)
    n_clusters_used = Column(Integer, nullable=True)

    # 外部評価指標
    ari = Column(Float)
    nmi = Column(Float)
    homogeneity = Column(Float)
    completeness = Column(Float)
    v_measure = Column(Float)
    purity = Column(Float)
    entropy = Column(Float)
    n_true_labels = Column(Integer)
    n_pred_clusters = Column(Integer)
    n_noise = Column(Integer)

    # 内部評価指標
    davies_bouldin = Column(Float)
    calinski_harabasz = Column(Float)

    # ハイパーパラメータ一式（config.yaml の内容をそのまま保持）
    config_json = Column(Text)


class FailedExperiment(Base):
    """main.py が異常終了した実験を記録するテーブル。"""

    __tablename__ = "failed_experiments"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # そのときの設定
    config_json = Column(Text)

    # 終了ステータス
    returncode = Column(Integer)
    signal = Column(Integer, nullable=True)

    # エラー情報（サマリ）
    error_message = Column(Text, nullable=True)


def init_db() -> None:
    """テーブルが存在しなければ作成する（簡易マイグレーション含む）。"""
    Base.metadata.create_all(bind=engine)

    # 既存 DB への追記（ALTER TABLE ADD COLUMN）
    # create_all は既存テーブルに列追加しないため、必要最小限だけ対応する
    with engine.connect() as conn:
        cols = conn.execute(text("PRAGMA table_info('experiment_results')")).fetchall()
        existing = {row[1] for row in cols}  # row[1] = name
        if "purity" not in existing:
            conn.execute(text("ALTER TABLE experiment_results ADD COLUMN purity FLOAT"))
        if "entropy" not in existing:
            conn.execute(text("ALTER TABLE experiment_results ADD COLUMN entropy FLOAT"))
        conn.commit()


def save_experiment_result(
    config_dict: dict,
    clustering_method: str,
    date: str,
    metrics_dict: dict,
    internal_metrics: dict | None = None,
) -> None:
    """評価指標とハイパーパラメータを DB に 1 行として保存する。"""
    init_db()

    session = SessionLocal()
    try:
        internal_metrics = internal_metrics or {}

        record = ExperimentResult(
            date=date,
            clustering_method=clustering_method,
            n_clusters_used=metrics_dict.get("n_clusters_used"),
            ari=metrics_dict.get("ari"),
            nmi=metrics_dict.get("nmi"),
            homogeneity=metrics_dict.get("homogeneity"),
            completeness=metrics_dict.get("completeness"),
            v_measure=metrics_dict.get("v_measure"),
            purity=metrics_dict.get("purity"),
            entropy=metrics_dict.get("entropy"),
            n_true_labels=metrics_dict.get("n_true_labels"),
            n_pred_clusters=metrics_dict.get("n_pred_clusters"),
            n_noise=metrics_dict.get("n_noise"),
            davies_bouldin=internal_metrics.get("davies_bouldin"),
            calinski_harabasz=internal_metrics.get("calinski_harabasz"),
            config_json=json.dumps(config_dict, ensure_ascii=False),
        )

        session.add(record)
        session.commit()
        logger.info("評価結果をデータベースに保存しました")
    except Exception:
        session.rollback()
        logger.exception("評価結果のデータベース保存に失敗しました")
    finally:
        session.close()


def save_failed_experiment(
    config_dict: dict,
    returncode: int,
    error_message: str | None = None,
) -> None:
    """multi.py などから、失敗した実験を記録する。"""
    init_db()

    session = SessionLocal()
    try:
        # 負の returncode の場合はシグナル番号として扱う（Linux の慣習）
        signal_num = -returncode if returncode < 0 else None

        record = FailedExperiment(
            config_json=json.dumps(config_dict, ensure_ascii=False),
            returncode=returncode,
            signal=signal_num,
            error_message=error_message,
        )
        session.add(record)
        session.commit()
        logger.info("失敗した実験をデータベースに保存しました")
    except Exception:
        session.rollback()
        logger.exception("失敗した実験のデータベース保存に失敗しました")
    finally:
        session.close()

