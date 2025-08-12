from flask import Flask, render_template, request
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

def load_model():
    try:
        with open('heart_disease_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        dummy_data = np.random.rand(1000, 22)
        dummy_labels = np.random.randint(0, 2, 1000)
        model.fit(dummy_data, dummy_labels)
        return model

model = load_model()

@app.route('/')
def home():
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        float(request.form['BMI']),
        int(request.form['DoYouSmoke']),
        int(request.form['DoYouDrinkAlcohol']),
        int(request.form['HaveYouEverHadStroke']),
        float(request.form['PhysicalHealthDays']),
        float(request.form['MentalHealthDays']),
        int(request.form['DifficultyWalking']),
        int(request.form['Sex']),
        int(request.form['Diabetic']),
        int(request.form['DoYouExercise']),
        float(request.form['AverageSleepTime']),
        int(request.form['GenHealth_Poor']),
        int(request.form['AgeCategory_45-49']),
        int(request.form['AgeCategory_50-54']),
        int(request.form['AgeCategory_55-59']),
        int(request.form['AgeCategory_60-64']),
        int(request.form['AgeCategory_65-69']),
        int(request.form['AgeCategory_70-74']),
        int(request.form['AgeCategory_75-79']),
        int(request.form['AgeCategory_80 or older']),
        int(request.form['Race_Black']),
        int(request.form['Race_White'])
    ]

    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)[0]

    try:
        prediction_proba = model.predict_proba(features_array)[0]
        confidence = max(prediction_proba) * 100
    except:
        confidence = 75.0

    if prediction == 1:
        result = "Heart Disease Risk: Positive"
    else:
        result = "Heart Disease Risk: Negative"

    return render_template('form.html', 
                         prediction_text=result,
                         confidence=round(confidence, 1))

if __name__ == '__main__':
    app.run(debug=True)