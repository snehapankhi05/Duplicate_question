import streamlit as st
import pickle
import pandas as pd
import nltk
from features import query_point_creator

# download stopwords if not present
nltk.download('stopwords')

# load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
cv = pickle.load(open("cv.pkl", "rb"))

st.title("Quora Duplicate Question Detector")

st.write("Enter two questions to check whether they are duplicates.")

q1 = st.text_input("Enter Question 1")
q2 = st.text_input("Enter Question 2")

if st.button("Check Duplicate"):

    if q1 and q2:

        features = query_point_creator(q1,q2,cv)

        prediction = model.predict(features)[0]

        if prediction == 1:
            result = "Duplicate"
            st.success("These questions are Duplicate")
        else:
            result = "Not Duplicate"
            st.error("These questions are Not Duplicate")

        # save history
        history = pd.read_csv("history.csv")

        new_row = {
            "question1": q1,
            "question2": q2,
            "prediction": result
        }

        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

        history.to_csv("history.csv", index=False)

st.subheader("Prediction History")

history = pd.read_csv("history.csv")

st.dataframe(history)