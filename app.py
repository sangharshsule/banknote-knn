import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="Banknote Authentication", page_icon="💵")
st.title("Banknote Authentication using KNN")
st.write("Enter the four image measurements of a banknote to check whether it is genuine or forged.")

COLUMNS = ["variance", "skewness", "curtosis", "entropy", "class"]

@st.cache_data
def load_data():
    return pd.read_csv("data_banknote_authentication.txt", header=None, names=COLUMNS)

df = load_data()
X = df.drop("class", axis=1).values
y = df["class"].values

k = st.sidebar.select_slider("K (number of neighbours)", options=[1, 3, 5, 7, 9, 11], value=5)

@st.cache_resource
def train_model(k):
    scaler = StandardScaler().fit(X)
    model = KNeighborsClassifier(n_neighbors=k).fit(scaler.transform(X), y)
    return scaler, model

scaler, model = train_model(k)

col1, col2 = st.columns(2)
variance = col1.number_input("Variance", value=float(round(df["variance"].mean(), 2)))
skewness = col2.number_input("Skewness", value=float(round(df["skewness"].mean(), 2)))
curtosis = col1.number_input("Curtosis", value=float(round(df["curtosis"].mean(), 2)))
entropy = col2.number_input("Entropy", value=float(round(df["entropy"].mean(), 2)))

if st.button("Predict"):
    new_note = scaler.transform(np.array([[variance, skewness, curtosis, entropy]]))
    prediction = model.predict(new_note)[0]
    if prediction == 0:
        st.success("Genuine banknote")
    else:
        st.error("Forged banknote")