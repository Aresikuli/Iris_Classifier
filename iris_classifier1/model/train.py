from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import os
import joblib

# Create model directory if it doesn't exist
os.makedirs(os.path.dirname(__file__), exist_ok=True)
MODEL_FILE = os.path.join(os.path.dirname(__file__), "iris_model.joblib")

def train_model():
    """Train and save the model."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train the model
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X_train, y_train)
    
    # Save the model and test data
    import joblib
    joblib.dump((pipeline, X_test, y_test, iris), MODEL_FILE)
    return pipeline, X_test, y_test, iris


if __name__ == "__main__":
    train_model()