from time import perf_counter

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app.config import load_settings
from app.inference.base import PredictionResult
from app.inference.factory import create_predictor


st.set_page_config(
    page_title="Aerial Image Classifier",
    page_icon=":satellite:",
    layout="wide",
)


@st.cache_resource
def load_predictor():
    settings = load_settings()
    predictor = create_predictor(settings)
    return settings, predictor


def create_display_image(
    image: Image.Image,
    max_width: int = 700,
    max_height: int = 420,
) -> Image.Image:
    """
    Create a smaller copy for the UI only.

    The original image is still passed to the model for inference.
    """
    display_image = image.copy()
    display_image.thumbnail((max_width, max_height))
    return display_image


def reset_prediction() -> None:
    """
    Clear the previous result when a different image is uploaded.
    """
    st.session_state.prediction = None
    st.session_state.inference_time_ms = None


def show_prediction_result(
    prediction: PredictionResult,
    inference_time_ms: float,
    device: str,
) -> None:
    st.subheader("Prediction result")

    readable_class = prediction.predicted_class.replace("_", " ").title()

    st.success(f"**{readable_class}**")

    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:
        st.metric(
            label="Confidence",
            value=f"{prediction.confidence:.2%}",
        )

    with metric_col2:
        st.metric(
            label="Inference time",
            value=f"{inference_time_ms:.1f} ms",
        )

    st.caption(f"Inference device: `{device.upper()}`")

    st.divider()
    st.subheader("Class confidence scores")

    sorted_scores = sorted(
        prediction.scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    for class_name, score in sorted_scores:
        readable_name = class_name.replace("_", " ").title()

        label_col, score_col = st.columns([3, 1])

        with label_col:
            st.write(f"**{readable_name}**")

        with score_col:
            st.write(f"{score:.2%}")

        st.progress(
            min(max(float(score), 0.0), 1.0)
        )


def main() -> None:
    st.title("Aerial Image Classifier")

    st.write(
        "Upload an aerial image to classify it into one of the "
        "trained categories."
    )

    try:
        settings, predictor = load_predictor()
    except Exception as error:
        st.error(f"Unable to load the model: {error}")
        st.stop()

    if "prediction" not in st.session_state:
        st.session_state.prediction = None

    if "inference_time_ms" not in st.session_state:
        st.session_state.inference_time_ms = None

    with st.sidebar:
        st.header("Deployment configuration")
        st.write(f"**Backend:** `{settings.model_backend}`")
        st.write(f"**Device:** `{settings.model_device}`")
        st.write(
            f"**Model input size:** "
            f"`{settings.model_image_size} x "
            f"{settings.model_image_size}`"
        )
        st.write(f"**Model:** `{settings.model_path.name}`")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        on_change=reset_prediction,
        key="uploaded_image",
    )

    if uploaded_file is None:
        st.info(
            "Upload a JPG, JPEG, PNG, or WEBP image to begin."
        )
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except UnidentifiedImageError:
        st.error("The uploaded file is not a valid image.")
        return
    except Exception as error:
        st.error(f"Unable to open the image: {error}")
        return

    display_image = create_display_image(image)

    image_column, result_column = st.columns(
        [1.65, 1],
        gap="large",
        vertical_alignment="top",
    )

    with image_column:
        st.subheader("Uploaded image")

        st.image(
            display_image,
            caption=(
                f"{uploaded_file.name} - "
                f"Original size: {image.width} x {image.height}px"
            ),
            width="stretch",
        )

    with result_column:
        st.subheader("Run classification")

        predict_clicked = st.button(
            "Predict image",
            type="primary",
            width="stretch",
        )

        if predict_clicked:
            try:
                with st.spinner("Running inference..."):
                    start_time = perf_counter()

                    prediction = predictor.predict(image)

                    elapsed_ms = (
                        perf_counter() - start_time
                    ) * 1000

                st.session_state.prediction = prediction
                st.session_state.inference_time_ms = elapsed_ms

            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.session_state.prediction = None
                st.session_state.inference_time_ms = None

        if st.session_state.prediction is not None:
            show_prediction_result(
                prediction=st.session_state.prediction,
                inference_time_ms=(
                    st.session_state.inference_time_ms
                ),
                device=settings.model_device,
            )
        else:
            st.info(
                "Select **Predict image** to classify the "
                "uploaded image."
            )


if __name__ == "__main__":
    main()