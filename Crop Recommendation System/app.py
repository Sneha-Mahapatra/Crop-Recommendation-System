from flask import Flask, request, render_template
import numpy as np
import pickle
import os

app = Flask(__name__)

# Load artifacts
model_path = os.path.join('model', 'rf_model.pkl')
scaler_path = os.path.join('model', 'scaler.pkl')
le_path = os.path.join('model', 'label_encoder.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)

with open(le_path, 'rb') as f:
    le = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract features from form
        # Adjust field names to match your HTML form input names
        N = float(request.form['nitrogen'])
        P = float(request.form['phosphorus'])
        K = float(request.form['potassium'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Prepare input array
        features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        features_scaled = scaler.transform(features)

        # Predict
        pred_enc = model.predict(features_scaled)
        pred_label = le.inverse_transform(pred_enc)[0]

        return render_template('index.html', prediction_text=f"Recommended Crop: {pred_label}")

    except Exception as e:
        return render_template('index.html', prediction_text="Error occurred: " + str(e))


if __name__ == '__main__':
    app.run(debug=True)
