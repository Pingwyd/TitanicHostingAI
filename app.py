from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained Titanic survival prediction model
survival_model_file_path = os.path.join(os.path.dirname(__file__), 'model', 'titanic_survival_model.pkl')
titanic_survival_classifier = joblib.load(survival_model_file_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    survival_prediction = None
    if request.method == 'POST':
        try:
            # Get passenger feature data from form
            passenger_class = int(request.form['pclass'])
            passenger_sex = request.form['sex']
            passenger_age = float(request.form['age'])
            ticket_fare = float(request.form['fare'])
            embarkation_port = request.form['embarked']
            
            # Create DataFrame with passenger features for model prediction
            passenger_features_data = pd.DataFrame({
                'Pclass': [passenger_class],
                'Sex': [passenger_sex],
                'Age': [passenger_age],
                'Fare': [ticket_fare],
                'Embarked': [embarkation_port]
            })
            
            # Predict survival outcome
            survival_prediction_value = titanic_survival_classifier.predict(passenger_features_data)[0]
            survival_prediction = "Survived" if survival_prediction_value == 1 else "Did Not Survive"
            
        except Exception as e:
            survival_prediction = f"Error: {str(e)}"

    return render_template('index.html', prediction=survival_prediction)

if __name__ == '__main__':
    app.run(debug=True)
