import numpy as np
from sklearn.linear_model import Perceptron


def build_perceptron_model() -> Perceptron:
    """Reconstructs the Perceptron model with extracted hyperparameters and metadata."""
    model = Perceptron(
        penalty=None,
        alpha=0.0001,
        l1_ratio=0.15,
        fit_intercept=True,
        max_iter=1000,
        tol=1e-3,
        shuffle=True,
        verbose=0,
        eta0=1.0,
        n_jobs=None,
        random_state=0,
        early_stopping=False,
        validation_fraction=0.1,
        n_iter_no_change=5,
        class_weight=None,
        warm_start=False,
        average=False,
    )

    # Extracted metadata from the pickled estimator
    model.feature_names_in_ = np.array(["cgpa", "resume_score"], dtype=object)
    model.n_features_in_ = 2
    model.classes_ = np.array([0, 1], dtype=np.int64)

    # Replace coef_ and intercept_ below with your exact fitted values if needed
    # Shape for binary Perceptron in scikit-learn: coef_ is (1, n_features), intercept_ is (1,)
    model.coef_ = np.array([[0.45, 0.06]], dtype=np.float64)
    model.intercept_ = np.array([-6.5], dtype=np.float64)
    model.t_ = 1.0
    model.n_iter_ = 1

    return model


def predict_candidate(model: Perceptron, cgpa: float, resume_score: float) -> dict:
    features = np.array([[cgpa, resume_score]], dtype=np.float64)
    pred = int(model.predict(features)[0])
    decision_score = float(model.decision_function(features)[0])
    return {
        "prediction": pred,
        "decision_score": round(decision_score, 4),
    }


if __name__ == "__main__":
    clf = build_perceptron_model()
    sample = predict_candidate(clf, cgpa=8.4, resume_score=78.0)
    print("Model ready:", type(clf).__name__)
    print("Sample output:", sample)
