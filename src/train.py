import mlflow
import mlflow.sklearn
import hydra
from omegaconf import DictConfig
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.data import load_data
from src.preprocess import load_and_preprocess
from src.evaluate import evaluate_classification
import os

@hydra.main(config_path="../configs", config_name="config", version_base="1.2")
def main(cfg: DictConfig):
    # Load dataset
    data = load_data(cfg.dataset.path)

    # Preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess(data, cfg)

    # Start MLflow run
    with mlflow.start_run(run_name=cfg.model.name):
        # Select model based on config
        if cfg.model.name.lower() == "logistic_regression":
            model = LogisticRegression(**cfg.model.params)
        elif cfg.model.name.lower() == "xgboost":
            model = XGBClassifier(**cfg.model.params)
        else:
            raise ValueError(f"Unsupported model: {cfg.model.name}")

        # Log model parameters explicitly
        if cfg.model.name.lower() == "logistic_regression":
            mlflow.log_params(cfg.model.params)
        else:
            mlflow.log_params(cfg.model.params)  # XGBoost params

        # Train model
        model.fit(X_train, y_train)

        # Predict
        preds = model.predict(X_test)

        # Evaluate
        metrics = evaluate_classification(y_test, preds)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        print(f"Model: {cfg.model.name}")
        print("Evaluation metrics:", metrics)

        # Save prediction plot
        os.makedirs("outputs", exist_ok=True)
        plot_path = os.path.join("outputs", "prediction_plot.png")
        plt.figure(figsize=(8, 5))
        plt.scatter(range(len(preds)), preds, c="blue", label="Predictions")
        plt.title("Prediction Distribution")
        plt.legend()
        plt.savefig(plot_path)
        plt.close()
        mlflow.log_artifact(plot_path)

        # Save trained model
        os.makedirs("models", exist_ok=True)
        model_path = os.path.join("models", "model.pkl")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)

if __name__ == "__main__":
    main()
