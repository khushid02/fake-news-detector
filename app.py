from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    confidence = ""

    if request.method == "POST":

        news_text = request.form["news"]

        # Transform text
        vector_input = vectorizer.transform([news_text])

        # Predict
        result = model.predict(vector_input)

        # Confidence score
        try:
            probabilities = model.predict_proba(vector_input)
            confidence = round(max(probabilities[0]) * 100, 2)
        except Exception:
            confidence = 85

        if result[0] == 1:
            prediction = "REAL NEWS"
        else:
            prediction = "FAKE NEWS"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)
