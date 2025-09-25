import streamlit as st
import pandas as pd
import os
from sklearn.metrics import confusion_matrix, classification_report
import joblib

# Constants
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_FILE = os.path.join(MODEL_DIR, "iris_model.joblib")

def load_model():
    if not os.path.exists(MODEL_FILE):
        st.error("Model not found. Please run 'python model/train.py' first.")
        st.stop()
    return joblib.load(MODEL_FILE)

def get_user_input():
    st.sidebar.header("Iris Flower Measurements")
    sepal_length = st.sidebar.slider('Sepal Length (cm)', 4.0, 8.0, 5.8)
    sepal_width = st.sidebar.slider('Sepal Width (cm)', 2.0, 4.5, 3.0)
    petal_length = st.sidebar.slider('Petal Length (cm)', 1.0, 7.0, 3.8)
    petal_width = st.sidebar.slider('Petal Width (cm)', 0.1, 2.5, 1.2)
    
    return {
        'sepal length (cm)': sepal_length,
        'sepal width (cm)': sepal_width,
        'petal length (cm)': petal_length,
        'petal width (cm)': petal_width
    }

def main():
    st.title("🌺 Iris Flower Classifier")
    
    model, X_test, y_test, iris = load_model()
    
    user_input = get_user_input()
    
    st.subheader("Your Input:")
    st.write(pd.DataFrame([user_input]))
    
    input_data = [[
        user_input['sepal length (cm)'],
        user_input['sepal width (cm)'],
        user_input['petal length (cm)'],
        user_input['petal width (cm)']
    ]]
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    st.subheader("Prediction:")
    st.write(f"**{iris.target_names[prediction]}**")
    
    st.subheader("Prediction Probability:")
    prob_df = pd.DataFrame({
        'Species': iris.target_names,
        'Probability': probability * 100
    })
    st.bar_chart(prob_df.set_index('Species'))
    
    with st.expander("Model Performance"):
        st.subheader("Confusion Matrix")
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        st.write(cm)
        
        st.subheader("Classification Report")
        st.code(classification_report(y_test, y_pred))

if __name__ == "__main__":
    from sklearn.metrics import confusion_matrix, classification_report
    main()