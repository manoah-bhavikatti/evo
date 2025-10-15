from flask import Flask, request, render_template
import numpy as np
import joblib

# Initialize the Flask application
app = Flask(__name__)

# Load the trained model (prefer raw model; no calibration)
model = None
try:
    # prefer raw model now
    model = joblib.load('evobagging_model.pkl')
    print("Raw model loaded: evobagging_model.pkl")
except Exception:
    print("Error: No model file found. Please run train_model.py first.")
    model = None

# No external calibrator is required when using CalibratedClassifierCV

@app.route('/', methods=['GET', 'POST'])
def predict_diabetes():
    prediction_text = ""
    probability = None
    prob_positive = None
    prob_negative = None
    risk_label = None
    model_version = None
    prob_percent = None
    prob_negative_percent = None
    if request.method == 'POST':
        if model is None:
            prediction_text = "Model is not loaded. Cannot make predictions."
        else:
            try:
                # Get form data
                features = [float(x) for x in request.form.values()]
                
                # Reshape for a single prediction
                final_features = np.array(features).reshape(1, -1)
                
                # Make prediction
                prediction = model.predict(final_features)

                # Compute probability from the model
                probability = None
                try:
                    prob = None
                    if hasattr(model, 'predict_proba'):
                        prob = model.predict_proba(final_features)[0][1]
                    probability = float(prob) if prob is not None else None
                except Exception:
                    probability = None

                # Debug: Log raw probabilities when available
                try:
                    if hasattr(model, 'predict_proba'):
                        print("Raw probabilities:", model.predict_proba(final_features))
                except Exception:
                    pass

                # Compute complementary probability and risk label for UI
                if probability is not None:
                    prob_positive = float(probability)
                    prob_negative = float(1.0 - prob_positive)
                    prob_percent = float(prob_positive * 100.0)
                    prob_negative_percent = float(prob_negative * 100.0)
                    # Simple risk banding; adjust thresholds as needed
                    if prob_positive >= 0.60:
                        risk_label = "High"
                    elif prob_positive >= 0.30:
                        risk_label = "Typical"
                    else:
                        risk_label = "Low"

                # Get the result text
                output = "Diabetic" if prediction[0] == 1 else "Not Diabetic"
                prediction_text = f'Prediction: {output}'
                # model version if set as attribute
                model_version = getattr(model, 'version', None)

            except Exception as e:
                prediction_text = f"An error occurred: {e}"

    # Render the HTML page
    return render_template(
        'index.html',
        prediction_text=prediction_text,
        probability=probability,
        prob_positive=prob_positive,
        prob_negative=prob_negative,
        prob_percent=prob_percent,
        prob_negative_percent=prob_negative_percent,
        risk_label=risk_label,
        model_version=model_version,
    )

if __name__ == '__main__':
    # Note: Use a production-ready server like Gunicorn or Waitress for deployment
    app.run(debug=True)