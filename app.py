import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.layers import Dense

st.set_page_config(page_title="Potato Leaf Disease Classifier", page_icon="🍃")


class PatchedDense(Dense):
    @classmethod
    def from_config(cls, config
                    ):

        config.pop('quantization_config', None)

        # Initializer ke naye format (unsupported callable) ko purane format meinbadlein
        for key in ['kernel_initializer', 'bias_initializer']:
            if key in config and isinstance(config[key], dict) and 'class_name' in config[key]:
                config[key] = config[key]['class_name']

        return super().from_config(config)



@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        'model.h5',
        custom_objects={'Dense': PatchedDense}
    )
    return model


# 4. Model ko initialize karein
model = load_model()

# --- Iske neeche aapka baaki ka purana code (image upload, prediction) aayega ---

# Define class names (must match your model's output classes)
class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']

# Define image dimensions (must match your model's input size)
IMG_HEIGHT = 256
IMG_WIDTH = 256

# Prediction function (adapted from your notebook)
def predict(model, img):
    # Ensure img is a NumPy array
    if isinstance(img, Image.Image):
        img_array = np.array(img)
    elif isinstance(img, np.ndarray):
        img_array = img
    else:
        st.error("Unsupported image format.")
        return "Error", 0.0

    # Resize the image to the model's expected input size
    img_resized = tf.image.resize(img_array, (IMG_HEIGHT, IMG_WIDTH))
    # Expand dimensions to create a batch of 1 image
    img_batch = tf.expand_dims(img_resized, 0)

    # Make prediction
    prediction = model.predict(img_batch)

    # Get predicted class and confidence
    predicted_class_index = np.argmax(prediction[0])
    predicted_class = class_names[predicted_class_index]
    confidence = round(100 * np.max(prediction[0]), 2)

    return predicted_class, confidence

# Streamlit UI
st.title("Potato Leaf Disease Classifier :leaf:")
st.markdown("Upload an image of a potato leaf to predict if it has Early Blight, Late Blight, or is Healthy.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Make prediction
    predicted_class, confidence = predict(model, image)

    # Display results
    if predicted_class != "Error":
        st.success(f"Prediction: {predicted_class}")
        st.info(f"Confidence: {confidence}%")
    else:
        st.error("Prediction failed due to an image processing error.")
else:
    st.info("Please upload an image to get a prediction.")

st.markdown("---")
st.markdown("Developed using TensorFlow and Streamlit.")
