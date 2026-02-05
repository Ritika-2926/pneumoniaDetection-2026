from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)

model = tf.keras.models.load_model("saved_model/cnn_pneumonia_model")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (150, 150))
    img = img / 255.0
    img = img.reshape(1, 150, 150, 3)

    prediction = model.predict(img)[0][0]
    result = "PNEUMONIA" if prediction > 0.5 else "NORMAL"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
