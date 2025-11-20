from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load trained regression model (price prediction model)
car_model = pickle.load(open('dtc_trained_model.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'GET':
        return render_template("car_price.html")

    elif request.method == 'POST':
        brand = int(request.form["brand"])
        model_year = int(request.form["model_year"])
        size = float(request.form["size"])
        fuel_type = int(request.form["fuel_type"])
        transmission = float(request.form["transmission"])
        mileage = int(request.form["mileage"])
        class1 = int(request.form["class1"])
        # Prediction for price
        prediction = car_model.predict([[brand, model_year, size, fuel_type, transmission, mileage, class1]])

        price = round(float(prediction[0]), 2)

        return render_template('predict_result.html', pred=price)


if __name__ == '__main__':
    app.run(debug=True)
