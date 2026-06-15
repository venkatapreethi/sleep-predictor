from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("sleep_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input
        sleep = float(request.form['sleep'])
        stress = float(request.form['stress'])
        screen = float(request.form['screen'])
        exercise = float(request.form['exercise'])

        # Prediction
        data = np.array([[sleep, stress, screen, exercise]])
        prediction = model.predict(data)[0]

        # Tips
        if screen > 120:
            tip = "Reduce screen time 📱"
        elif stress > 7:
            tip = "Try meditation 🧘"
        elif sleep < 6:
            tip = "Sleep more 😴"
        else:
            tip = "Great routine 👍"

        # Convert to %
        sleep_p = int((sleep / 10) * 100)
        stress_p = int((stress / 10) * 100)
        screen_p = int((screen / 300) * 100)
        exercise_p = int((exercise / 60) * 100)

        return render_template("result.html",
                               result=prediction,
                               tip=tip,
                               sleep=sleep,
                               stress=stress,
                               screen=screen,
                               exercise=exercise,
                               sleep_p=sleep_p,
                               stress_p=stress_p,
                               screen_p=screen_p,
                               exercise_p=exercise_p)

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)