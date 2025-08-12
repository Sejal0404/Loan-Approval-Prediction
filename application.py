from flask import Flask, request, render_template
import pickle
import pandas as pd
import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Suppress scikit-learn version mismatch warnings
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

app = Flask(__name__)

# Load trained model
model = pickle.load(open("Model/best_loan_model1.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_result = None

    if request.method == "POST":
        try:
            # Collect form data
            Gender = request.form['Gender']
            Married = request.form['Married']
            Dependents = request.form['Dependents']
            Education = request.form['Education']
            Self_Employed = request.form['Self_Employed']
            ApplicantIncome = float(request.form['ApplicantIncome'])
            CoapplicantIncome = float(request.form['CoapplicantIncome'])
            LoanAmount = float(request.form['LoanAmount'])
            Loan_Amount_Term = float(request.form['Loan_Amount_Term'])
            Credit_History = float(request.form['Credit_History'])
            Property_Area = request.form['Property_Area']

            # Create dataframe in same order as training

            Total_Income = ApplicantIncome + CoapplicantIncome

            new_data = pd.DataFrame([[Gender, Married, Dependents, Education, Self_Employed,
                                    ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
                                    Credit_History, Property_Area,Total_Income]],
                                    columns=['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                                            'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
                                            'Credit_History', 'Property_Area','Total_Income'])

            # Predict
            prediction = model.predict(new_data)
            prediction_result = 'Loan Approved' if prediction[0] == 1 else 'Loan Rejected'
        except Exception as e:
            prediction_result = f"Error: {str(e)}"

    return render_template("loan_form.html", prediction_result=prediction_result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
