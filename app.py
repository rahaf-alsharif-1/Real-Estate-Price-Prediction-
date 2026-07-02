import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.linear_model import LinearRegression

# --- 1. CONFIGURATION & FORMATTING ---
# Set page title and layout for the web app
st.set_page_config(page_title="Saudi Real Estate AI", layout="wide")

# Fix pandas scientific notation to display clean float numbers with commas
pd.set_option("display.float_format", lambda x: "%,.2f".format(x))


# --- 2. GENERATE SYNTHETIC DATASET ---
@st.cache_data  # Cache data so it doesn't regenerate on every user click
def load_data():
    np.random.seed(42)
    num_houses = 100
    house_sizes = np.random.randint(150, 600, num_houses)
    rooms = np.random.randint(2, 7, num_houses)
    age_years = np.random.randint(0, 20, num_houses)

    # Balanced price calculation formula
    house_prices = (
        (house_sizes * 4000)
        + (rooms * 50000)
        - (age_years * 8000)
        + np.random.normal(100000, 50000, num_houses)
    )

    return pd.DataFrame(
        {
            "Size_sqm": house_sizes,
            "Rooms": rooms,
            "Age_years": age_years,
            "Price_SAR": house_prices,
        }
    )


df = load_data()

# --- 3. TRAIN AI MODEL ---
X = df[["Size_sqm", "Rooms", "Age_years"]]
y = df["Price_SAR"]
model = LinearRegression()
model.fit(X, y)

# --- 4. STREAMLIT WEB INTERFACE ---
st.title("🏡 Saudi Real Estate Analytics & AI Prediction Platform")
st.markdown("---")

# Create two main tabs: Dashboard and AI Prediction Website
tab1, tab2 = st.tabs(["📊 Data Dashboard", "🤖 AI Price Predictor"])

# ==================== TAB 1: DASHBOARD ====================
with tab1:
    st.header("Exploratory Data Analysis Dashboard")

    # Metrics Section
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Properties Analyzed", len(df))
    col2.metric("Avg Property Price", f"{df['Price_SAR'].mean():,.0f} SAR")
    col3.metric("Avg Property Size", f"{df['Size_sqm'].mean():,.0f} sqm")

    st.markdown("### Dataset Sample & Quick Insights")
    d_col1, d_col2 = st.columns([1, 1])

    with d_col1:
        st.subheader("First 5 Rows of the Dataset")
        # Format prices beautifully in the view table
        formatted_df = df.copy()
        formatted_df["Price_SAR"] = formatted_df["Price_SAR"].apply(
            lambda x: f"{x:,.2f}"
        )
        st.dataframe(formatted_df.head(), use_container_width=True)

    with d_col2:
        st.subheader("Basic Statistical Summary")
        st.dataframe(df.describe().T, use_container_width=True)

    st.markdown("---")
    st.subheader("Visual Analytics")

    # Plot Relationship
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.set_theme(style="darkgrid")
    sns.scatterplot(
        x="Size_sqm", y="Price_SAR", data=df, color="chocolate", s=100, ax=ax
    )
    ax.set_title("Relationship Between House Size and Price", fontweight="bold")
    ax.set_xlabel("Size (sqm)")
    ax.set_ylabel("Price (SAR)")

    # Format Y-axis with regular numbers/commas instead of scientific notation
    ax.get_yaxis().set_major_formatter(
        plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x)))
    )

    st.pyplot(fig)

# ==================== TAB 2: AI INTERACTIVE WEBSITE ====================
with tab2:
    st.header("Predict Your Property Value Using AI")
    st.write(
        "Enter the property specifications below, and our trained Machine Learning model will estimate its market price instantly."
    )

    col_input1, col_input2, col_input3 = st.columns(3)

    with col_input1:
        user_size = st.number_input(
            "Property Size (in sqm):",
            min_value=150,
            max_value=600,
            value=350,
            step=10,
        )

    with col_input2:
        user_rooms = st.slider("Number of Rooms:", min_value=2, max_value=6, value=5)

    with col_input3:
        user_age = st.slider(
            "Age of the Property (in Years):", min_value=0, max_value=20, value=2
        )

    st.markdown("### Prediction Results")

    # Trigger prediction based on user interaction
    if st.button("Calculate Estimated Market Price 🚀", type="primary"):
        user_data = pd.DataFrame(
            [[user_size, user_rooms, user_age]],
            columns=["Size_sqm", "Rooms", "Age_years"],
        )
        prediction = model.predict(user_data)[0]

        # Display output in a beautiful prominent visual box
        st.success(
            f"### 🎉 Estimated Price: **{prediction:,.2f} SAR**"
        )
        st.info(
            f"**Specification Summary:** Size: {user_size} sqm | Rooms: {user_rooms} | Age: {user_age} years old."
        )