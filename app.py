from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        features = [
            float(request.form["pregnancies"]),
            float(request.form["glucose"]),
            float(request.form["bp"]),
            float(request.form["skin"]),
            float(request.form["insulin"]),
            float(request.form["bmi"]),
            float(request.form["dpf"]),
            float(request.form["age"])
        ]

        # Convert & scale
        final_features = scaler.transform(np.array([features]))

        # Prediction
        prediction = model.predict(final_features)
        probability = model.predict_proba(final_features)[0][1] * 100

        if prediction[0] == 1:
            result = f"⚠️ High Risk of Diabetes ({probability:.2f}%)"
        else:
            result = f"✅ Low Risk of Diabetes ({probability:.2f}%)"

        return render_template(
            "index.html",
            prediction_text=result,
            risk=prediction[0]
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error in input values",
            risk=0
        )

if __name__ == "__main__":
    app.run(debug=True)
