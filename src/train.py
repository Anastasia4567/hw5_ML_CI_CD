import os
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def main():
    # 1. Загружаем датасет
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # 2. Делим на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Параметры модели (то, что залогируем в MLflow)
    n_estimators = 100
    max_depth = 5
    random_state = 42

       # 4. Настраиваем локальный эксперимент MLflow
    # Локальная папка для экспериментов (MLflow сам будет использовать ./mlruns по умолчанию)
    os.makedirs("mlruns", exist_ok=True)
    mlflow.set_experiment("hw5_breast_cancer_experiment")


    with mlflow.start_run(run_name="baseline_random_forest"):
        # 5. Логируем гиперпараметры
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # 6. Обучаем модель
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )
        clf.fit(X_train, y_train)

        # 7. Считаем метрику
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # 8. Логируем метрики
        mlflow.log_metric("accuracy", acc)

        # 9. Сохраняем модель как артефакт
        os.makedirs("models", exist_ok=True)
        model_path = os.path.join("models", "rf_breast_cancer.pkl")
        mlflow.sklearn.save_model(clf, model_path)
        mlflow.log_artifact(model_path, artifact_path="models")

        print(f"Accuracy: {acc:.4f}")
        print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
