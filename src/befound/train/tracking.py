"""MLflow experiment tracking: run creation, resume-from-crash, and metric logging.

Runs are stored in a SQLite database (default ~/mlflow/mlflow.db, override with
the MLFLOW_TRACKING_URI environment variable). Each run's MLflow ID is written
to ``<run folder>/mlflow_run_id.txt`` so that relaunching from a checkpoint
(``model.start_epoch > 0``) continues the same MLflow run instead of starting a
new one.

View results with:
    mlflow ui --backend-store-uri sqlite:///$HOME/mlflow/mlflow.db --port 5000
"""

import os
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

RUN_ID_FILE = "mlflow_run_id.txt"
DEFAULT_ROOT = Path.home() / "mlflow"
MAX_PARAM_LEN = 6000  # MLflow's limit on a param value's length


def flatten_config(config, prefix=""):
    """Flatten nested config dict into {"model.latent_dim": ..., ...} params."""
    flat = {}
    for k, v in config.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten_config(v, prefix=f"{key}."))
        else:
            flat[key] = str(v)[:MAX_PARAM_LEN]
    return flat


def _set_tracking_uri():
    if "MLFLOW_TRACKING_URI" not in os.environ:
        DEFAULT_ROOT.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{DEFAULT_ROOT / 'mlflow.db'}")
    return mlflow.get_tracking_uri()


def _get_or_create_experiment(project):
    client = MlflowClient()
    experiment = client.get_experiment_by_name(project)
    if experiment is None:
        # Keep artifacts next to the default database rather than in the
        # current working directory (MLflow's default for SQLite backends)
        artifact_location = None
        if "MLFLOW_TRACKING_URI" not in os.environ:
            artifact_location = (DEFAULT_ROOT / "artifacts").as_uri()
        try:
            client.create_experiment(project, artifact_location=artifact_location)
        except MlflowException:
            # Another job created it at the same time
            pass
    return mlflow.set_experiment(project)


def _last_logged_step(run_id):
    """Highest step logged to any metric of this run (0 if none)."""
    client = MlflowClient()
    run = client.get_run(run_id)
    last = 0
    for key in run.data.metrics.keys():
        history = client.get_metric_history(run_id, key)
        if history:
            last = max(last, max(m.step for m in history))
    return last


def start_run(config, project, name, new_run=False):
    """Start (or resume) the MLflow run for this model folder.

    Resumes the run recorded in ``<config["out_path"]>/mlflow_run_id.txt`` when
    that file exists, ``config["model"]["start_epoch"] > 0``, ``new_run`` is
    False, and ``config["model"]["load_model"]`` is unset or the same folder
    as ``config["out_path"]``. Otherwise starts a new run and records its ID.

    Returns
    -------
    run : mlflow.ActiveRun
        Use as a context manager, or call ``mlflow.end_run()`` when done.
    last_logged_epoch : int
        On resume, the last epoch already logged before the crash. Epochs up to
        and including it are not logged again (see ``log_metrics``).
    """
    print("MLflow tracking URI: {}".format(_set_tracking_uri()))
    experiment = _get_or_create_experiment(project)

    id_file = Path(config["out_path"]) / RUN_ID_FILE
    start_epoch = config["model"].get("start_epoch") or 0

    # Loading weights from a different model folder (e.g. fine-tuning) is a
    # new experiment, not a continuation of this folder's run
    load_model = config["model"].get("load_model")
    if (
        load_model is not None
        and Path(load_model).resolve() != Path(config["out_path"]).resolve()
    ):
        if not new_run:
            print(
                "load_model ({}) differs from out_path ({}) -- starting a new "
                "MLflow run".format(load_model, config["out_path"])
            )
        new_run = True

    run_id = None
    if (not new_run) and start_epoch > 0 and id_file.exists():
        run_id = id_file.read_text().strip()
        try:
            MlflowClient().get_run(run_id)
        except MlflowException:
            print(
                "MLflow run {} from {} not found in this tracking store -- "
                "starting a new run".format(run_id, id_file)
            )
            run_id = None

    if run_id is not None:
        last_logged_epoch = _last_logged_step(run_id)
        run = mlflow.start_run(run_id=run_id)
        print(
            "Resuming MLflow run {} from epoch {} (epochs <= {} already logged)".format(
                run_id, start_epoch, last_logged_epoch
            )
        )
        resumes = run.data.tags.get("resumed_from_epochs")
        mlflow.set_tag(
            "resumed_from_epochs",
            str(start_epoch) if resumes is None else f"{resumes},{start_epoch}",
        )
    else:
        last_logged_epoch = 0
        run = mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name)
        id_file.write_text(run.info.run_id)
        print("Started MLflow run {} (ID saved to {})".format(run.info.run_id, id_file))
        mlflow.log_params(flatten_config(config))
        config_file = Path(config["out_path"]) / "model_config.yaml"
        if config_file.exists():
            mlflow.log_artifact(str(config_file))
        mlflow.set_tag("out_path", config["out_path"])

    if "SLURM_JOB_ID" in os.environ:
        mlflow.set_tag("slurm_job_id", os.environ["SLURM_JOB_ID"])

    return run, last_logged_epoch


def log_metrics(metrics, epoch, last_logged_epoch=0):
    """Log a dict of scalar metrics at ``epoch``.

    No-op if there is no active MLflow run (e.g. training from a notebook) or
    if ``epoch <= last_logged_epoch``: after resuming from a checkpoint, the
    epochs between the checkpoint and the crash were already logged, and MLflow
    would otherwise store a second value at those steps.
    """
    if mlflow.active_run() is None or epoch <= last_logged_epoch:
        return
    scalars = {}
    for k, v in metrics.items():
        try:
            scalars[k] = float(v)
        except (TypeError, ValueError):
            pass
    mlflow.log_metrics(scalars, step=epoch)
