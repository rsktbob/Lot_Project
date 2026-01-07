import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# CRISP-DM Steps
st.set_page_config(layout="wide")

st.title("Simple Linear Regression App")

st.markdown("This app follows the CRISP-DM methodology to solve a simple linear regression problem.")

# 1. Business Understanding
st.header("1. Business Understanding")
st.markdown("The goal of this project is to understand the relationship between two variables, `x` and `y`, by fitting a linear model of the form `y = ax + b`. We will generate synthetic data and allow users to see how changes in the data generation process affect the regression model.")

# Sidebar for user inputs
st.sidebar.header("Data Generation Parameters")
a = st.sidebar.slider("Slope (a)", -10.0, 10.0, 2.5, 0.1)
noise = st.sidebar.slider("Noise", 0.0, 100.0, 10.0, 0.5)
num_points = st.sidebar.slider("Number of Points", 50, 1000, 200, 10)

# 2. Data Understanding
st.header("2. Data Understanding")
st.markdown("We generate synthetic data based on the parameters you provide.")

# Generate data
np.random.seed(42)
X = np.random.rand(num_points, 1) * 10
y = a * X + np.random.randn(num_points, 1) * noise

df = pd.DataFrame({"X": X.flatten(), "y": y.flatten()})

st.subheader("Raw Data")
st.write(df.head())

st.subheader("Data Visualization")
fig, ax = plt.subplots()
ax.scatter(df["X"], df["y"], label="Generated Data")
ax.set_xlabel("X")
ax.set_ylabel("y")
ax.legend()
st.pyplot(fig)

# 3. Data Preparation
st.header("3. Data Preparation")
st.markdown("The data is generated in a clean format, so no further preparation is needed for this simple case.")

# 4. Modeling
st.header("4. Modeling")
st.markdown("We use a simple linear regression model from scikit-learn to fit the data.")

model = LinearRegression()
model.fit(X, y)

st.subheader("Model Coefficients")
st.write(f"Intercept (b): {model.intercept_[0]:.2f}")
st.write(f"Coefficient (a): {model.coef_[0][0]:.2f}")

# 5. Evaluation
st.header("5. Evaluation")
st.markdown("We evaluate the model by visualizing the regression line against the original data.")

st.subheader("Regression Plot")
fig, ax = plt.subplots()
ax.scatter(df["X"], df["y"], label="Generated Data")
ax.plot(X, model.predict(X), color='red', linewidth=2, label="Regression Line")
ax.set_xlabel("X")
ax.set_ylabel("y")
ax.legend()
st.pyplot(fig)

st.subheader("Model Performance")
st.write(f"R-squared: {model.score(X, y):.2f}")


# 6. Deployment
st.header("6. Deployment")
st.markdown("This Streamlit application itself serves as the deployment of the model, allowing users to interact with it in real-time.")