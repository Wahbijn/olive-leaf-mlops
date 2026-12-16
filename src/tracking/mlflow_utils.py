"""Suivi MLflow commun à l'entraînement et à l'évaluation.

Deux modes, choisis automatiquement :
    - Databricks : si DATABRICKS_HOST et DATABRICKS_TOKEN sont définis (environnement ou .env).
      Tracking URI "databricks", expérience MLFLOW_EXPERIMENT (chemin du workspace, ex. /Users/<moi>/olive-leaf).
    - local (repli) : sinon. Base SQLite mlruns/mlflow.db + artefacts dans mlruns/artifacts/
      (dossier ignoré par Git). Sert à pytest et à la CI, sans Databricks.
      Consultation : mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Le jeton n'est jamais affiché ni écrit : MLflow le lit lui-même dans l'environnement.
"""
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[2]
load_dotenv(RACINE / ".env")             # n'écrase pas les variables déjà définies (Kaggle, CI)

EXPERIENCE_LOCALE = "olive-disease"


def mode_suivi() -> str:
    """'databricks' si l'hôte et le jeton sont définis, sinon 'local'."""
    return "databricks" if os.environ.get("DATABRICKS_HOST") and os.environ.get("DATABRICKS_TOKEN") else "local"


def configurer(dossier_local: Path | None = None) -> str:
    """Règle le tracking URI et l'expérience MLflow ; renvoie le mode utilisé."""
    import mlflow

    mode = mode_suivi()
    if mode == "databricks":
        experience = os.environ.get("MLFLOW_EXPERIMENT")
        if not experience:
            raise SystemExit("MLflow (Databricks) : définir MLFLOW_EXPERIMENT (ex. /Users/<moi>/olive-leaf)")
        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(experience)
        print(f"[MLflow] mode Databricks | expérience : {experience}")
    else:
        dossier = Path(dossier_local or RACINE / "mlruns")
        dossier.mkdir(parents=True, exist_ok=True)
        experience = os.environ.get("MLFLOW_EXPERIMENT") or EXPERIENCE_LOCALE
        experience = experience.rstrip("/").split("/")[-1]       # un chemin Databricks n'a pas de sens en local
        mlflow.set_tracking_uri(f"sqlite:///{(dossier / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name(experience) is None:
            mlflow.create_experiment(experience, artifact_location=(dossier / "artifacts").resolve().as_uri())
        mlflow.set_experiment(experience)
        print(f"[MLflow] mode local (DATABRICKS_HOST/TOKEN absents) | {dossier} | expérience : {experience}")
    return mode


def infos_git() -> dict:
    """Commit courant et état du dépôt ('inconnu' hors dépôt Git, ex. Kaggle)."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=RACINE, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": str(bool(git("status", "--porcelain", "--untracked-files=no")))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": os.environ.get("GIT_COMMIT", "inconnu"), "git_dirty": "inconnu"}


@contextmanager
def run(nom: str, tags: dict | None = None, dossier_local: Path | None = None):
    """Configure MLflow puis ouvre un run nommé, tagué avec le commit Git."""
    import mlflow

    configurer(dossier_local)
    with mlflow.start_run(run_name=nom, tags={**infos_git(), **(tags or {})}) as r:
        yield r
