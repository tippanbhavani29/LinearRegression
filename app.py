import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(page_title="Linear Regression", layout="centered")

st.title("Linear Regression: Tip Prediction")
st.write("Predict **Tip Amount** from **Total Bill** using Linear Regression.")

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    return sns.load_dataset("tips")

df = load_data()

# --------------------------------------------------
# Dataset preview
# --------------------------------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# --------------------------------------------------
# Feature and target
# --------------------------------------------------
X = df[["total_bill"]]
y = df["tip"]

# --------------------------------------------------
# Train-test split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Feature scaling
# --------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------------
# Train model
# --------------------------------------------------
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# --------------------------------------------------
# Predictions
# --------------------------------------------------
y_pred = model.predict(X_test_scaled)

# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

adjusted_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)

# --------------------------------------------------
# Display metrics
# --------------------------------------------------
st.subheader("Model Performance")
st.write(f"**MAE:** {mae:.2f}")
st.write(f"**MSE:** {mse:.2f}")
st.write(f"**R² Score:** {r2:.2f}")
st.write(f"**Adjusted R²:** {adjusted_r2:.2f}")

# --------------------------------------------------
# Model parameters
# --------------------------------------------------
st.subheader("Model Parameters")
st.write(f"**Coefficient (Slope):** {model.coef_[0]:.4f}")
st.write(f"**Intercept:** {model.intercept_:.4f}")

# --------------------------------------------------
# Visualization
# --------------------------------------------------
st.subheader("Total Bill vs Tip Amount")

fig, ax = plt.subplots()
ax.scatter(df["total_bill"], df["tip"], alpha=0.6)
ax.plot(
    df["total_bill"],
    model.predict(scaler.transform(X)),
    color="red"
)
ax.set_xlabel("Total Bill")
ax.set_ylabel("Tip Amount")

st.pyplot(fig)

# --------------------------------------------------
# User prediction
# --------------------------------------------------
st.subheader("Predict Tip Amount")

bill_amount = st.slider(
    "Select Total Bill",
    float(df["total_bill"].min()),
    float(df["total_bill"].max()),
    30.0
)

# Keep feature name consistent to avoid warnings
bill_df = pd.DataFrame([[bill_amount]], columns=["total_bill"])

predicted_tip = model.predict(
    scaler.transform(bill_df)
)[0]

st.write(f"### Predicted Tip: ${predicted_tip:.2f}")
