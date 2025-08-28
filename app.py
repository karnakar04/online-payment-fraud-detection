from flask import Flask, render_template, request
import numpy as np
import joblib

model = joblib.load('model.joblib')

app = Flask(__name__)

# Define a mapping for transaction types to numerical values
transaction_type_map = {
    'PAYMENT': 0,
    'TRANSFER': 1,
    'CASH_OUT': 2,
    'DEBIT': 3,
    'CASH_IN': 4
}

@app.route('/')
def main():
    return render_template('index.html')

@app.route('/prediction', methods=['POST'])
def prediction():
    trans_type = request.form['type']
    amount = request.form['amount']
    oldbalanceOrg = request.form['oldbalanceOrg']
    newbalanceOrig = request.form['newbalanceOrig']

    # Convert transaction type to numerical value using the mapping
    if trans_type in transaction_type_map:
        trans_type_num = transaction_type_map[trans_type]
    else:
        # Handle unknown transaction types gracefully
        trans_type_num = -1  # Or use a default value

    # Create input array for prediction
    arr = np.array([[trans_type_num, float(amount), float(oldbalanceOrg), float(newbalanceOrig)]])

    # Make prediction using the model
    pred = model.predict(arr)

    # Pass prediction result to index.html for rendering
    return render_template('index.html', prediction_text=pred[0])

if __name__ == '__main__':
    app.run(debug=True)
