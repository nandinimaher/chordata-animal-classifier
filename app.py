import json
import os
import uuid

import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from tensorflow.keras.utils import load_img, img_to_array


app = Flask(__name__)


MODEL_PATH = "chordata_transfer_model.keras"
CLASS_NAMES_PATH = "class_names.json"
UPLOAD_FOLDER = "static/uploads"

IMAGE_HEIGHT = 180
IMAGE_WIDTH = 180

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Load trained transfer-learning model
model = tf.keras.models.load_model(MODEL_PATH)


# Load category names
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)


def allowed_file(filename):
    """
    Check whether the uploaded file has a supported extension.
    """

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def predict_animal(image_path):
    """
    Prepare the image and predict its Chordata category.
    """

    image = load_img(
        image_path,
        target_size=(IMAGE_HEIGHT, IMAGE_WIDTH)
    )

    image_array = img_to_array(image)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index] * 100
    )

    probabilities = {
        class_name: round(float(probability * 100), 2)
        for class_name, probability in zip(
            class_names,
            predictions
        )
    }

    return predicted_class, confidence, probabilities


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    probabilities = None
    uploaded_image = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Please select an image."

        else:
            image_file = request.files["image"]

            if image_file.filename == "":
                error = "Please select an image."

            elif not allowed_file(image_file.filename):
                error = (
                    "Invalid file format. "
                    "Please upload JPG, JPEG or PNG."
                )

            else:
                extension = image_file.filename.rsplit(
                    ".",
                    1
                )[1].lower()

                unique_filename = (
                    f"{uuid.uuid4().hex}.{extension}"
                )

                image_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    unique_filename
                )

                image_file.save(image_path)

                try:
                    (
                        prediction,
                        confidence,
                        probabilities
                    ) = predict_animal(image_path)

                    uploaded_image = (
                        f"uploads/{unique_filename}"
                    )

                except Exception as exception:
                    error = (
                        f"Prediction failed: {exception}"
                    )

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        probabilities=probabilities,
        uploaded_image=uploaded_image,
        error=error
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )