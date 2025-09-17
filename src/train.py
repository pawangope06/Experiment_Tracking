import mlflow
import mlflow.xgboost
import hydra
from omegaconf import DictConfig
import matplotlib.pyplot as plt
import joblib

from src.data import load_data
from src.preprocess import load_and_preprocess
from src.evaluate import evaluate_regression

import xgboost as xgb


@hydra.main(config_path="../configs", config_name="config", version_base="1.2")
def main(cfg: DictConfig):
    # Load dataset
    data = load_data(cfg.dataset.path)

    # Preprocess
    X_train, X_test, y_train, y_test = load_and_preprocess(
        data,
        test_size=cfg.training.test_size,
        random_state=cfg.training.random_state
    )

    with mlflow.start_run(run_name=cfg.model.name):
        # XGBoost model
        model = xgb.XGBRegressor(**cfg.model.params)
        mlflow.xgboost.autolog()

        # Train
        model.fit(X_train, y_train)

        # Predict
        preds = model.predict(X_test)

        # Evaluate
        metrics = evaluate_regression(y_test, preds)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        print(f"Model: {cfg.model.name}")
        print("Evaluation metrics:", metrics)

        # Save prediction plot
        plt.scatter(range(len(preds)), preds, c="blue", label="Predictions")
        plt.title("Prediction Distribution")
        plt.legend()
        plot_path = "prediction_plot.png"
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)

        # Save model
        joblib.dump(model, "models/model.pkl")
        mlflow.log_artifact("models/model.pkl")


if __name__ == "__main__":
    main()
