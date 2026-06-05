from pathlib import Path

from flask import Flask, render_template, request

from house_price_model import MODEL_FILE, load_model, predict_price, train_model

app = Flask(__name__)


def get_model():
    if not MODEL_FILE.exists():
        train_model()
    return load_model(MODEL_FILE)


MODEL = get_model()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            sample = {
                "area": int(request.form["area"]),
                "bedrooms": int(request.form["bedrooms"]),
                "bathrooms": int(request.form["bathrooms"]),
                "stories": int(request.form["stories"]),
                "mainroad": request.form["mainroad"],
                "guestroom": request.form["guestroom"],
                "basement": request.form["basement"],
                "hotwaterheating": request.form["hotwaterheating"],
                "airconditioning": request.form["airconditioning"],
                "parking": int(request.form["parking"]),
                "prefarea": request.form["prefarea"],
                "furnishingstatus": request.form["furnishingstatus"],
            }

            price = predict_price(MODEL, sample)
            prediction = f"₹ {price:,.2f}"
        except ValueError:
            error = "Please enter valid numeric values for area, bedrooms, bathrooms, stories, and parking."

    return render_template("index.html", prediction=prediction, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
