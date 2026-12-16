"""Suivi MLflow (src/tracking/mlflow_utils.py) : choix du mode et repli local, sans Databricks."""
import mlflow
import pytest

from src.tracking import mlflow_utils


@pytest.fixture
def sans_databricks(monkeypatch):
    # .env est chargé à l'import : on retire explicitement les variables Databricks
    for var in ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "MLFLOW_EXPERIMENT"):
        monkeypatch.delenv(var, raising=False)
    yield
    mlflow.set_tracking_uri(None)


def test_mode_databricks_si_hote_et_jeton(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://exemple.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "factice")
    assert mlflow_utils.mode_suivi() == "databricks"
    monkeypatch.delenv("DATABRICKS_TOKEN")
    assert mlflow_utils.mode_suivi() == "local"


def test_repli_local_journalise_un_run(sans_databricks, tmp_path):
    with mlflow_utils.run("essai", tags={"modele": "essai"}, dossier_local=tmp_path) as r:
        mlflow.log_params({"lr": 1e-4, "seed": 42})
        for epoch in (1, 2):
            mlflow.log_metrics({"f1_val": 0.5 + epoch / 10}, step=epoch)
    assert mlflow.get_tracking_uri().startswith("sqlite:")
    assert (tmp_path / "mlflow.db").exists()

    donnees = mlflow.get_run(r.info.run_id).data
    assert donnees.params == {"lr": "0.0001", "seed": "42"}
    assert donnees.metrics["f1_val"] == pytest.approx(0.7)
    assert donnees.tags["mlflow.runName"] == "essai"
    assert donnees.tags["modele"] == "essai"
    assert "git_commit" in donnees.tags and "git_dirty" in donnees.tags
