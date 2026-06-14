from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route('/')
def home():
    return render_template("index.html", prediction=None)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = int(request.form['age'])
        bp = int(request.form['bp'])
        chol = int(request.form['cholesterol'])
        hr = int(request.form['heart_rate'])

        # Model prediction
        features = np.array([[age, bp, chol, hr]])
        features_scaled = scaler.transform(features)

        prob = model.predict_proba(features_scaled)[0][1]
        risk = round(prob * 100, 2)

        # Demo-friendly rule for obvious high-risk cases
        if age >= 60 and bp >= 140 and chol >= 240:
            risk = max(risk, 75)

        # Final result
        if risk >= 50:
            result = f"""
            ❤️ <span style='color:red;'>Heart Disease Detected</span><br>
            📊 Risk Level: {risk}%<br>
            ⚠️ Suggestion: Consult a doctor, reduce cholesterol, exercise regularly.
            """
        else:
            result = f"""
            💚 <span style='color:green;'>No Heart Disease Detected</span><br>
            📊 Risk Level: {risk}%<br>
            ✅ Suggestion: Healthy condition, maintain lifestyle and regular checkups.
            """

        return render_template("index.html", prediction=result)

    except Exception as e:
        print(e)
        return render_template(
            "index.html",
            prediction="⚠️ Invalid input. Please enter valid numbers."
        )


if __name__ == "__main__":
    app.run(debug=True)