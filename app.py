
import time
import hashlib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from modules import enhancement as enh
from modules import frequency as freq
from modules import compression as comp
from modules import segmentation as seg
from modules import features as feat
from modules import classification as clf
from modules import restoration as rest
from modules import evaluation as ev


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Intelligent Image Restoration System",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# MILKY PURPLE THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #FAF7FD;
    color: #352747;
}

[data-testid="stSidebar"] {
    background-color: #EEE5F8;
}

[data-testid="stSidebar"] label {
    color: #533779;
}

h1, h2, h3 {
    color: #63428B !important;
}

[data-testid="stMetric"] {
    background: #F1E9FA;
    border: 1px solid #E2D4F3;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #704BA0;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #9875C5;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #7953A5;
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(
        120deg, #EDE2F9, #F8F3FC
    );
    padding: 30px;
    border-radius: 20px;
    border: 1px solid #E2D4F3;
    margin-bottom: 25px;
}

.hero h1 {
    margin: 0;
    font-size: 34px;
}

.hero p {
    color: #7953A5;
    margin-top: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def read_image(uploaded_file):

    if uploaded_file is None:
        return None

    data = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data, cv2.IMREAD_COLOR
    )

    if image is None:
        return None

    return cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )


def compare_images(
    original,
    processed,
    title="Processed Image",
    native_size=False
):

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            original,
            caption="Original Image",
            width="content" if native_size else "stretch",
            output_format="PNG"
        )

    with col2:

        st.image(
            processed,
            caption=title,
            width="content" if native_size else "stretch",
            output_format="PNG"
        )


def download_image(
    image,
    filename="processed_image.png"
):

    if image.ndim == 3:

        encoded_image = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

    else:

        encoded_image = image

    success, buffer = cv2.imencode(
        ".png", encoded_image
    )

    if success:

        st.download_button(
            "Download Image",
            data=buffer.tobytes(),
            file_name=filename,
            mime="image/png"
        )


def show_features(features):

    df = pd.DataFrame({
        "Feature": list(features.keys()),
        "Value": list(features.values())
    })

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    return df


def download_csv(df, filename):

    st.download_button(
        "Download CSV Report",
        data=df.to_csv(index=False),
        file_name=filename,
        mime="text/csv"
    )


def show_histograms(original, processed):

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4)
    )

    for ax, image, title in zip(
        axes,
        [original, processed],
        ["Original Histogram",
         "Processed Histogram"]
    ):

        if image.ndim == 2:

            ax.hist(
                image.ravel(),
                bins=256,
                color="purple"
            )

        else:

            for index, color in enumerate(
                ["red", "green", "blue"]
            ):

                histogram = cv2.calcHist(
                    [image],
                    [index],
                    None,
                    [256],
                    [0, 256]
                )

                ax.plot(
                    histogram,
                    color=color
                )

        ax.set_title(title)
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")
        ax.set_xlim(0, 255)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


def format_value(value, decimals=4):

    if value is None:
        return "N/A"

    if np.isposinf(value):
        return "Infinity"

    if np.isneginf(value):
        return "-Infinity"

    return f"{value:.{decimals}f}"


def show_quality(reference, processed):

    metrics = ev.evaluate_image_quality(
        reference, processed
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MSE",
        format_value(metrics["MSE"])
    )

    c2.metric(
        "PSNR",
        format_value(metrics["PSNR"]) + " dB"
    )

    c3.metric(
        "SSIM",
        format_value(metrics["SSIM"])
    )

    return metrics


def show_restoration_evaluation(
    reference,
    blurred,
    restored
):

    metrics = ev.evaluate_restoration(
        reference, blurred, restored
    )

    df = pd.DataFrame({

        "Metric": [
            "MSE",
            "PSNR",
            "SSIM"
        ],

        "Before": [
            metrics["before"]["MSE"],
            metrics["before"]["PSNR"],
            metrics["before"]["SSIM"]
        ],

        "After": [
            metrics["after"]["MSE"],
            metrics["after"]["PSNR"],
            metrics["after"]["SSIM"]
        ]
    })

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MSE Reduction",
        format_value(
            metrics["MSE Reduction"]
        )
    )

    c2.metric(
        "PSNR Improvement",
        format_value(
            metrics["PSNR Improvement"]
        ) + " dB"
    )

    c3.metric(
        "SSIM Improvement",
        format_value(
            metrics["SSIM Improvement"]
        )
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    if (
        metrics["after"]["MSE"]
        <= metrics["before"]["MSE"]
        and metrics["after"]["SSIM"]
        >= metrics["before"]["SSIM"]
    ):

        st.success(
            "Restoration maintained or improved "
            "the measured image quality."
        )

    else:

        st.warning(
            "Some image quality metrics decreased. "
            "Try another restoration candidate."
        )

    download_csv(
        df,
        "restoration_evaluation.csv"
    )


def save_processed(image):

    st.session_state["processed_image"] = (
        image.copy()
    )


def candidate_image(
    image,
    blur_type,
    parameters
):

    if blur_type == "motion_blur":

        return rest.restore_motion_blur(
            image,
            kernel_size=int(
                parameters["kernel_size"]
            ),
            angle=float(
                parameters["angle"]
            ),
            balance=float(
                parameters["balance"]
            )
        )

    return rest.restore_gaussian_blur(
        image,
        kernel_size=int(
            parameters["kernel_size"]
        ),
        sigma=float(
            parameters["sigma"]
        ),
        balance=float(
            parameters["balance"]
        )
    )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Image Restoration")

st.sidebar.caption(
    "DSC4019 | Digital Image Processing"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Image Enhancement",
        "Frequency Analysis",
        "Image Compression",
        "Segmentation & Morphology",
        "Feature Extraction",
        "AI Blur Classification",
        "Image Restoration",
        "Performance Evaluation"
    ]
)

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload Input Image",
    type=["jpg", "jpeg", "png"]
)

image = read_image(uploaded_file)

if uploaded_file is not None:

    if image is None:

        st.sidebar.error(
            "Unable to read the image."
        )

        st.stop()

    image_id = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    if st.session_state.get(
        "image_id"
    ) != image_id:

        for key in [
            "processed_image",
            "classification_result",
            "adaptive_result",
            "manual_result",
            "optimization_result"
        ]:

            st.session_state.pop(
                key, None
            )

        st.session_state["image_id"] = image_id

    st.sidebar.image(
        image,
        caption="Input Image",
        use_container_width=True
    )

    st.sidebar.success(
        "Image uploaded successfully"
    )

else:

    st.session_state.pop(
        "image_id", None
    )

st.sidebar.divider()

if clf.is_model_available():

    st.sidebar.success(
        "AI Model Available"
    )

else:

    st.sidebar.warning(
        "AI Model Not Available"
    )

st.sidebar.caption(
    "Intelligent Image Restoration System"
)


# ==========================================
# PAGE 1: HOME
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Intelligent Image Restoration System</h1>
        <p>
        AI-powered blur detection, image enhancement,
        restoration and performance analysis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    st.write(
        "An integrated Digital Image Processing "
        "application combining traditional image "
        "processing techniques with machine learning "
        "for blur classification and restoration."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Application Pages", 9)

    c2.metric("Dataset Images", 300)

    c3.metric("Extracted Features", 28)

    model_metrics = clf.load_model_metrics()

    accuracy = (
        model_metrics.get("accuracy")
        if model_metrics else None
    )

    if accuracy is not None:

        accuracy = float(accuracy)

        if accuracy <= 1:
            accuracy *= 100

        c4.metric(
            "Model Test Accuracy",
            f"{accuracy:.2f}%"
        )

    else:

        c4.metric(
            "AI Model",
            "Available"
            if clf.is_model_available()
            else "Not trained"
        )

    st.caption(
        "Model accuracy is measured on the "
        "synthetic held-out test dataset."
    )

    st.divider()

    st.subheader("System Modules")

    modules = [
        (
            "Image Enhancement",
            "Brightness, contrast, histogram "
            "equalization, filtering and sharpening."
        ),
        (
            "Frequency Analysis",
            "Fourier Transform, frequency filtering "
            "and frequency-domain sharpening."
        ),
        (
            "Image Compression",
            "JPEG compression and quality analysis."
        ),
        (
            "Segmentation & Morphology",
            "Thresholding, edge detection and "
            "morphological operations."
        ),
        (
            "Feature Extraction",
            "Shape, texture, colour and blur features."
        ),
        (
            "AI Blur Classification",
            "Random Forest classification of sharp, "
            "Gaussian blur and motion blur images."
        ),
        (
            "Image Restoration",
            "Wiener deconvolution, Richardson-Lucy "
            "and adaptive restoration."
        ),
        (
            "Performance Evaluation",
            "Image quality, classification metrics "
            "and computational performance."
        )
    ]

    for index in range(0, len(modules), 2):

        columns = st.columns(2)

        for column, item in zip(
            columns, modules[index:index + 2]
        ):

            with column:

                with st.container(border=True):

                    st.subheader(item[0])

                    st.write(item[1])

    if image is not None:

        st.divider()

        st.subheader("Uploaded Image Information")

        height, width = image.shape[:2]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Width", f"{width} px")

        c2.metric("Height", f"{height} px")

        c3.metric("Channels", image.shape[2])

        c4.metric(
            "File Size",
            f"{uploaded_file.size / 1024:.2f} KB"
        )

        compare_images(
            image,
            seg.convert_grayscale(image),
            "Grayscale Image"
        )

    else:

        st.info(
            "Upload an image using the sidebar "
            "to begin processing."
        )


# ==========================================
# REQUIRE IMAGE FOR PROCESSING PAGES
# ==========================================

elif image is None and page != "Performance Evaluation":

    st.title(page)

    st.info(
        "Please upload an image using the sidebar."
    )


# ==========================================
# PAGE 2: IMAGE ENHANCEMENT
# ==========================================

elif page == "Image Enhancement":

    st.title("Image Enhancement")

    st.caption(
        "Improve image contrast, brightness "
        "and visual appearance."
    )

    technique = st.selectbox(
        "Enhancement Technique",
        [
            "Brightness and Contrast",
            "Histogram Equalization",
            "CLAHE",
            "Gaussian Filter",
            "Median Filter",
            "Sharpening"
        ]
    )

    if technique == "Brightness and Contrast":

        brightness = st.slider(
            "Brightness", -100, 100, 0
        )

        contrast = st.slider(
            "Contrast", 0.1, 3.0, 1.0
        )

        start = time.perf_counter()

        processed = enh.adjust_brightness_contrast(
            image, brightness, contrast
        )

    elif technique == "Histogram Equalization":

        start = time.perf_counter()

        processed = enh.histogram_equalization(
            image
        )

    elif technique == "CLAHE":

        start = time.perf_counter()

        processed = enh.apply_clahe(image)

    elif technique == "Gaussian Filter":

        kernel = st.slider(
            "Kernel Size", 3, 31, 5, step=2
        )

        start = time.perf_counter()

        processed = enh.gaussian_filter(
            image, kernel
        )

    elif technique == "Median Filter":

        kernel = st.slider(
            "Kernel Size", 3, 31, 5, step=2
        )

        start = time.perf_counter()

        processed = enh.median_filter(
            image, kernel
        )

    else:

        strength = st.slider(
            "Sharpening Strength",
            0.0, 3.0, 1.0
        )

        start = time.perf_counter()

        processed = enh.sharpen_image(
            image, strength
        )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    compare_images(image, processed)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Sharpness",
        f"{enh.calculate_sharpness(image):.2f}"
    )

    c2.metric(
        "Processed Sharpness",
        f"{enh.calculate_sharpness(processed):.2f}"
    )

    c3.metric(
        "Processing Time",
        f"{elapsed:.2f} ms"
    )

    st.subheader("Histogram Comparison")

    show_histograms(image, processed)

    save_processed(processed)

    download_image(
        processed,
        "enhanced_image.png"
    )


# ==========================================
# PAGE 3: FREQUENCY ANALYSIS
# ==========================================

elif page == "Frequency Analysis":

    st.title("Frequency Domain Analysis")

    st.caption(
        "Analyze images using the "
        "Fast Fourier Transform."
    )

    spectrum = freq.calculate_fft(image)

    compare_images(
        image,
        spectrum,
        "Fourier Magnitude Spectrum"
    )

    technique = st.selectbox(
        "Frequency Technique",
        [
            "Low Pass Filter",
            "High Pass Filter",
            "Frequency Sharpening"
        ]
    )

    cutoff = st.slider(
        "Cutoff Frequency",
        5, 150, 30
    )

    if technique == "Frequency Sharpening":

        strength = st.slider(
            "Sharpening Strength",
            0.1, 3.0, 1.0
        )

        start = time.perf_counter()

        processed = freq.frequency_sharpen(
            image, cutoff, strength
        )

    else:

        filter_type = (
            "Low Pass"
            if technique == "Low Pass Filter"
            else "High Pass"
        )

        start = time.perf_counter()

        processed = freq.frequency_filter(
            image, cutoff, filter_type
        )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    st.subheader("Frequency Filtering Result")

    compare_images(image, processed)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Sharpness",
        f"{rest.calculate_sharpness(image):.2f}"
    )

    c2.metric(
        "Processed Sharpness",
        f"{rest.calculate_sharpness(processed):.2f}"
    )

    c3.metric(
        "Processing Time",
        f"{elapsed:.2f} ms"
    )

    st.image(
        freq.calculate_fft(processed),
        caption="Processed Frequency Spectrum",
        use_container_width=True
    )

    save_processed(processed)

    download_image(
        processed,
        "frequency_result.png"
    )


# ==========================================
# PAGE 4: IMAGE COMPRESSION
# ==========================================

elif page == "Image Compression":

    st.title("Image Compression")

    st.caption(
        "JPEG compression with image "
        "quality assessment."
    )

    quality = st.slider(
        "JPEG Quality", 5, 100, 75
    )

    start = time.perf_counter()

    compressed, encoded = comp.compress_image(
        image, quality
    )

    jpeg_bytes = (
        encoded.tobytes()
        if hasattr(encoded, "tobytes")
        else bytes(encoded)
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    original_size = uploaded_file.size

    compressed_size = len(jpeg_bytes)

    ratio = original_size / compressed_size

    reduction = (
        1 - compressed_size / original_size
    ) * 100

    compare_images(
        image,
        compressed,
        "Compressed Image"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Input File Size",
        f"{original_size / 1024:.2f} KB"
    )

    c2.metric(
        "JPEG File Size",
        f"{compressed_size / 1024:.2f} KB"
    )

    c3.metric(
        "Compression Ratio",
        f"{ratio:.2f}:1"
    )

    c4.metric(
        "Size Reduction",
        f"{reduction:.2f}%"
    )

    st.caption(
        "Compression ratio compares the uploaded "
        "file size with the encoded JPEG file size."
    )

    st.subheader("Compression Quality")

    show_quality(image, compressed)

    st.metric(
        "Processing Time",
        f"{elapsed:.2f} ms"
    )

    size_df = pd.DataFrame({
        "Image": ["Original", "Compressed"],
        "Size (KB)": [
            original_size / 1024,
            compressed_size / 1024
        ]
    })

    st.bar_chart(
        size_df.set_index("Image")
    )

    save_processed(compressed)

    st.download_button(
        "Download Compressed JPEG",
        data=jpeg_bytes,
        file_name="compressed_image.jpg",
        mime="image/jpeg"
    )


# ==========================================
# PAGE 5: SEGMENTATION & MORPHOLOGY
# ==========================================

elif page == "Segmentation & Morphology":

    st.title("Segmentation & Morphology")

    category = st.selectbox(
        "Processing Category",
        [
            "Thresholding",
            "Edge Detection",
            "Morphological Operations"
        ]
    )

    if category == "Thresholding":

        technique = st.selectbox(
            "Thresholding Technique",
            [
                "Binary Threshold",
                "Otsu Threshold",
                "Adaptive Threshold"
            ]
        )

        if technique == "Binary Threshold":

            threshold = st.slider(
                "Threshold Value",
                0, 255, 127
            )

            start = time.perf_counter()

            processed = seg.binary_threshold(
                image, threshold
            )

        elif technique == "Otsu Threshold":

            start = time.perf_counter()

            processed, threshold = (
                seg.otsu_threshold(image)
            )

            st.info(
                f"Calculated threshold: {threshold}"
            )

        else:

            start = time.perf_counter()

            processed = seg.adaptive_threshold(
                image
            )

    elif category == "Edge Detection":

        technique = st.selectbox(
            "Edge Detection Technique",
            ["Canny", "Sobel"]
        )

        if technique == "Canny":

            low, high = st.slider(
                "Canny Thresholds",
                0, 255, (50, 150)
            )

            start = time.perf_counter()

            processed = seg.canny_edge(
                image, low, high
            )

        else:

            start = time.perf_counter()

            processed = seg.sobel_edge(image)

    else:

        operation = st.selectbox(
            "Morphological Operation",
            [
                "Erosion",
                "Dilation",
                "Opening",
                "Closing",
                "Morphological Gradient"
            ]
        )

        kernel_size = st.slider(
            "Kernel Size",
            3, 21, 3, step=2
        )

        iterations = st.slider(
            "Iterations", 1, 10, 1
        )

        start = time.perf_counter()

        processed = seg.morphological_operation(
            image,
            operation,
            kernel_size,
            iterations
        )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    compare_images(image, processed)

    nonzero = np.count_nonzero(processed)

    coverage = (
        nonzero / processed.size
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Non-zero Pixels",
        f"{nonzero:,}"
    )

    c2.metric(
        "Pixel Coverage",
        f"{coverage:.2f}%"
    )

    c3.metric(
        "Processing Time",
        f"{elapsed:.2f} ms"
    )

    save_processed(processed)

    download_image(
        processed,
        "segmentation_result.png"
    )


# ==========================================
# PAGE 6: FEATURE EXTRACTION
# ==========================================

elif page == "Feature Extraction":

    st.title("Image Feature Extraction")

    category = st.selectbox(
        "Feature Category",
        [
            "Shape Features",
            "Texture Features",
            "Colour Features",
            "Blur Features",
            "All Features"
        ]
    )

    start = time.perf_counter()

    if category == "Shape Features":

        features, overlay = (
            feat.extract_shape_features(image)
        )

        compare_images(
            image, overlay,
            "Detected Contours"
        )

    elif category == "Texture Features":

        features = feat.extract_texture_features(
            image
        )

        lbp_image, histogram = (
            feat.extract_lbp(image)
        )

        compare_images(
            image,
            lbp_image,
            "Local Binary Pattern"
        )

        st.subheader("LBP Histogram")

        st.bar_chart(
            pd.DataFrame({
                "Frequency": histogram
            })
        )

        features.update({
            f"LBP_{i}": float(value)
            for i, value in enumerate(histogram)
        })

    elif category == "Colour Features":

        features = feat.extract_colour_features(
            image
        )

        show_histograms(image, image)

    elif category == "Blur Features":

        features = feat.extract_blur_features(
            image
        )

        compare_images(
            image,
            seg.canny_edge(image),
            "Edge Information"
        )

    else:

        features = feat.extract_all_features(
            image
        )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    c1, c2 = st.columns(2)

    c1.metric(
        "Extracted Features",
        len(features)
    )

    c2.metric(
        "Elapsed Time",
        f"{elapsed:.2f} ms"
    )

    df = show_features(features)

    download_csv(
        df,
        "extracted_features.csv"
    )


# ==========================================
# PAGE 7: AI BLUR CLASSIFICATION
# ==========================================

elif page == "AI Blur Classification":

    st.title("AI Blur Classification")

    st.caption(
        "Random Forest machine learning classifier"
    )

    if not clf.is_model_available():

        st.error(
            "Trained model not found. "
            "Run train_model.py first."
        )

    else:

        if st.button(
            "Analyze Image",
            type="primary"
        ):

            with st.spinner(
                "Extracting features and "
                "classifying image..."
            ):

                st.session_state[
                    "classification_result"
                ] = clf.predict_blur(image)

        result = st.session_state.get(
            "classification_result"
        )

        if result is not None:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Detected Image Type",
                result["display_name"]
            )

            c2.metric(
                "Model Confidence",
                f"{result['confidence']:.2f}%"
            )

            c3.metric(
                "Classification Time",
                f"{result['processing_time']:.2f} ms"
            )

            st.caption(
                "Confidence is the model's estimated "
                "class probability, not a guarantee."
            )

            st.subheader("Class Probabilities")

            for label, probability in (
                result["probabilities"].items()
            ):

                st.write(
                    f"{label}: {probability:.2f}%"
                )

                st.progress(
                    min(
                        1.0,
                        max(0.0, probability / 100)
                    )
                )

            st.subheader(
                "Recommended Restoration"
            )

            st.info(
                clf.recommend_restoration(
                    result["prediction"]
                )
            )

            with st.expander(
                "View Extracted Features"
            ):

                df = show_features(
                    result["features"]
                )

                download_csv(
                    df,
                    "classification_features.csv"
                )


# ==========================================
# PAGE 8: IMAGE RESTORATION
# ==========================================

elif page == "Image Restoration":

    st.title("Intelligent Image Restoration")

    st.caption(
        "AI-assisted and traditional "
        "image restoration techniques."
    )

    mode = st.selectbox(
        "Restoration Mode",
        [
            "Automatic Restoration",
            "Manual Restoration",
            "Candidate Comparison",
            "Reference-Based Optimization"
        ]
    )

    # --------------------------------------
    # AUTOMATIC RESTORATION
    # --------------------------------------

    if mode == "Automatic Restoration":

        st.info(
            "The system detects blur type and "
            "searches for restoration parameters."
        )

        if not clf.is_model_available():

            st.error("Trained model not found.")

        elif st.button(
            "Restore Image",
            type="primary"
        ):

            with st.spinner(
                "Classifying image and evaluating "
                "restoration candidates..."
            ):

                result = rest.automatic_restore(
                    image,
                    adaptive=True
                )

                st.session_state[
                    "adaptive_result"
                ] = result

        result = st.session_state.get(
            "adaptive_result"
        )

        if result is not None:

            restored = result["image"]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Blur Type",
                result["display_name"]
            )

            c2.metric(
                "Confidence",
                f"{result['confidence']:.2f}%"
            )

            c3.metric(
                "Total Time",
                f"{result['processing_time'] / 1000:.2f} s"
            )

            st.write(
                "**Restoration Method:**",
                result["method"]
            )

            if np.array_equal(image, restored):
                st.warning(
                    "The input was kept unchanged. Try Manual Restoration "
                    "if the blur type or strength was estimated incorrectly."
                )

            height, width = restored.shape[:2]
            native = st.checkbox(
                f"View at original size ({width} × {height} pixels)",
                help="Avoid enlarging small images. Larger images still fit the available space.",
                key="restoration_native_size",
            )
            compare_images(image, restored, "Automatic Restoration", native_size=native)

            c1, c2 = st.columns(2)

            c1.metric(
                "Original Sharpness",
                f"{result['original_sharpness']:.2f}"
            )

            c2.metric(
                "Restored Sharpness",
                f"{result['restored_sharpness']:.2f}"
            )

            if result["parameters"]:

                st.subheader(
                    "Estimated Parameters"
                )

                st.json(result["parameters"])

            if result["candidates"]:

                with st.expander(
                    "Wiener candidates before refinement"
                ):

                    st.dataframe(
                        pd.DataFrame(
                            result["candidates"]
                        ),
                        use_container_width=True
                    )

                if result["parameters"].get("multiscale") and st.checkbox("Compare with initial Wiener result"):
                    previous = candidate_image(
                        image, result["blur_type"], result["candidates"][0]
                    )
                    left, right = st.columns(2)
                    left.image(previous, caption="Initial Wiener result", use_container_width=True)
                    right.image(restored, caption="Refined result", use_container_width=True)

            save_processed(restored)

            download_image(
                restored,
                "automatic_restoration.png"
            )

    # --------------------------------------
    # MANUAL RESTORATION
    # --------------------------------------

    elif mode == "Manual Restoration":

        method = st.selectbox(
            "Restoration Algorithm",
            [
                "Motion Wiener Deconvolution",
                "Gaussian Wiener Deconvolution",
                "Richardson-Lucy Restoration",
                "Unsharp Masking"
            ]
        )

        if method == "Unsharp Masking":

            strength = st.slider(
                "Sharpening Strength",
                0.1, 3.0, 1.0
            )

        else:

            kernel_size = st.slider(
                "Kernel Size",
                3, 51, 15, step=2
            )

            if method == (
                "Richardson-Lucy Restoration"
            ):

                kernel_type = st.selectbox(
                    "Blur Kernel",
                    ["Motion", "Gaussian"]
                )

            else:

                kernel_type = (
                    "Motion"
                    if method.startswith("Motion")
                    else "Gaussian"
                )

            if kernel_type == "Motion":

                angle = st.slider(
                    "Motion Angle",
                    0, 179, 0
                )

                kernel = rest.motion_kernel(
                    kernel_size, angle
                )

            else:

                sigma = st.slider(
                    "Gaussian Sigma",
                    0.5, 10.0, 2.0
                )

                kernel = rest.gaussian_kernel(
                    kernel_size, sigma
                )

            if method == (
                "Richardson-Lucy Restoration"
            ):

                iterations = st.slider(
                    "Iterations",
                    1, 50, 15
                )

            else:

                balance = st.slider(
                    "Wiener Balance",
                    0.001, 0.100, 0.010,
                    step=0.001,
                    format="%.3f"
                )

        if st.button(
            "Apply Restoration",
            type="primary"
        ):

            start = time.perf_counter()

            with st.spinner(
                "Restoring image..."
            ):

                if method == "Unsharp Masking":

                    restored = rest.unsharp_mask(
                        image, strength
                    )

                elif method == (
                    "Richardson-Lucy Restoration"
                ):

                    restored = (
                        rest.richardson_lucy_restore(
                            image,
                            kernel,
                            iterations
                        )
                    )

                else:

                    restored = (
                        rest.wiener_deconvolution(
                            image,
                            kernel,
                            balance
                        )
                    )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            st.session_state[
                "manual_result"
            ] = {
                "image": restored,
                "time": elapsed,
                "method": method
            }

        result = st.session_state.get(
            "manual_result"
        )

        if result is not None:

            restored = result["image"]

            st.write(
                "**Applied Method:**",
                result["method"]
            )

            compare_images(
                image,
                restored,
                "Manual Restoration"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Original Sharpness",
                f"{rest.calculate_sharpness(image):.2f}"
            )

            c2.metric(
                "Restored Sharpness",
                f"{rest.calculate_sharpness(restored):.2f}"
            )

            c3.metric(
                "Processing Time",
                f"{result['time']:.2f} ms"
            )

            save_processed(restored)

            download_image(
                restored,
                "manual_restoration.png"
            )

    # --------------------------------------
    # CANDIDATE COMPARISON
    # --------------------------------------

    elif mode == "Candidate Comparison":

        st.subheader(
            "Compare Restoration Candidates"
        )

        if not clf.is_model_available():

            st.error("Trained model not found.")

        elif st.button(
            "Generate Candidates",
            type="primary"
        ):

            with st.spinner(
                "Searching restoration candidates..."
            ):

                st.session_state[
                    "adaptive_result"
                ] = rest.automatic_restore(
                    image,
                    adaptive=True
                )

        result = st.session_state.get(
            "adaptive_result"
        )

        if result is not None:

            candidates = result["candidates"]

            if not candidates:

                st.info(
                    "No blur restoration "
                    "candidates are available."
                )

            else:

                st.image(
                    image,
                    caption="Original Image",
                    width=400
                )

                st.dataframe(
                    pd.DataFrame(candidates),
                    use_container_width=True
                )

                st.caption("These are the initial Wiener candidates. Automatic Restoration "
                           "adds noise control and refinement to the selected result.")
                count = min(3, len(candidates))

                columns = st.columns(count)

                for index in range(count):

                    parameters = candidates[index]

                    # Trained candidates already use native pixel units.

                    preview_scale = 1.0 if "native_pixels" in parameters else min(
                        1.0,
                        384.0 / max(image.shape[:2])
                    )

                    full_parameters = (
                        parameters.copy()
                    )

                    size = max(
                        3,
                        round(
                            parameters["kernel_size"]
                            / preview_scale
                        )
                    )

                    if size % 2 == 0:
                        size += 1

                    max_size = min(image.shape[:2])

                    if max_size % 2 == 0:
                        max_size -= 1

                    full_parameters["kernel_size"] = (
                        min(size, max(3, max_size))
                    )

                    if "sigma" in full_parameters:

                        full_parameters["sigma"] /= (
                            preview_scale
                        )

                    restored = candidate_image(
                        image,
                        result["blur_type"],
                        full_parameters
                    )

                    with columns[index]:

                        st.subheader(
                            f"Candidate {index + 1}"
                        )

                        st.image(
                            restored,
                            use_container_width=True
                        )

                        st.write(
                            "Kernel Size:",
                            full_parameters[
                                "kernel_size"
                            ]
                        )

                        if "angle" in parameters:

                            st.write(
                                "Angle:",
                                parameters["angle"]
                            )

                        if "sigma" in full_parameters:

                            st.write(
                                "Sigma:",
                                round(
                                    full_parameters[
                                        "sigma"
                                    ], 2
                                )
                            )

                        st.write(
                            "Balance:",
                            parameters["balance"]
                        )

                        st.write(
                            "Predicted SSIM gain:" if "native_pixels" in parameters else "Heuristic score:",
                            round(
                                parameters["score"], 4
                            )
                        )

                        if st.button(
                            f"Select Candidate {index + 1}",
                            key=f"candidate_{index}"
                        ):

                            save_processed(restored)

                            st.success(
                                "Candidate selected "
                                "for evaluation."
                            )

                        success, buffer = (
                            cv2.imencode(
                                ".png",
                                cv2.cvtColor(
                                    restored,
                                    cv2.COLOR_RGB2BGR
                                )
                            )
                        )

                        if success:

                            st.download_button(
                                "Download",
                                data=buffer.tobytes(),
                                file_name=(
                                    f"candidate_{index + 1}.png"
                                ),
                                mime="image/png",
                                key=f"download_candidate_{index}"
                            )

                st.caption(
                    "Scores are estimates. Use a matching sharp reference "
                    "to measure actual quality."
                )

    # --------------------------------------
    # REFERENCE-BASED OPTIMIZATION
    # --------------------------------------

    else:

        st.subheader(
            "Reference-Based Optimization"
        )

        st.info(
            "Upload the matching sharp image "
            "to optimize restoration parameters "
            "using measured image quality."
        )

        reference_file = st.file_uploader(
            "Upload Sharp Reference",
            type=["jpg", "jpeg", "png"],
            key="optimization_reference"
        )

        reference = read_image(reference_file)

        blur_type = st.selectbox(
            "Blur Type",
            ["Motion Blur", "Gaussian Blur"]
        )

        objective = st.selectbox(
            "Optimization Objective",
            ["SSIM", "PSNR"]
        )

        if reference is not None:

            if reference.shape != image.shape:

                st.error(
                    "Reference and input images "
                    "must have identical dimensions."
                )

            else:

                st.image(
                    reference,
                    caption="Sharp Reference",
                    width=350
                )

                if st.button(
                    "Optimize Restoration",
                    type="primary"
                ):

                    start = time.perf_counter()

                    sizes = [7, 11, 15, 21, 25]

                    balances = [
                        0.005, 0.01, 0.03, 0.05
                    ]

                    combinations = []

                    if blur_type == "Motion Blur":

                        for size in sizes:

                            for angle in range(
                                0, 180, 15
                            ):

                                for balance in balances:

                                    combinations.append({
                                        "kernel_size": size,
                                        "angle": angle,
                                        "balance": balance
                                    })

                        raw_type = "motion_blur"

                    else:

                        for size in sizes:

                            for sigma in [
                                1.5, 2.5, 3.5, 4.5
                            ]:

                                for balance in balances:

                                    combinations.append({
                                        "kernel_size": size,
                                        "sigma": sigma,
                                        "balance": balance
                                    })

                        raw_type = "gaussian_blur"

                    baseline = (
                        ev.calculate_ssim(
                            reference, image
                        )
                        if objective == "SSIM"
                        else ev.calculate_psnr(
                            reference, image
                        )
                    )

                    best_score = baseline

                    best_image = image.copy()

                    best_parameters = None

                    records = []

                    progress = st.progress(0.0)

                    status = st.empty()

                    total = len(combinations)

                    for index, parameters in enumerate(
                        combinations
                    ):

                        restored = candidate_image(
                            image,
                            raw_type,
                            parameters
                        )

                        psnr = ev.calculate_psnr(
                            reference, restored
                        )

                        ssim = ev.calculate_ssim(
                            reference, restored
                        )

                        mse = ev.calculate_mse(
                            reference, restored
                        )

                        score = (
                            ssim
                            if objective == "SSIM"
                            else psnr
                        )

                        records.append({
                            **parameters,
                            "MSE": mse,
                            "PSNR": psnr,
                            "SSIM": ssim
                        })

                        if score > best_score:

                            best_score = score

                            best_image = restored.copy()

                            best_parameters = (
                                parameters.copy()
                            )

                        progress.progress(
                            (index + 1) / total
                        )

                        status.write(
                            f"Testing {index + 1}"
                            f" / {total} combinations"
                        )

                    elapsed = (
                        time.perf_counter() - start
                    )

                    st.session_state[
                        "optimization_result"
                    ] = {
                        "image": best_image,
                        "parameters": best_parameters,
                        "records": records,
                        "objective": objective,
                        "time": elapsed,
                        "reference_id": hashlib.sha256(
                            reference_file.getvalue()
                        ).hexdigest()
                    }

                result = st.session_state.get(
                    "optimization_result"
                )

                reference_id = hashlib.sha256(
                    reference_file.getvalue()
                ).hexdigest()

                if (
                    result is not None
                    and result["reference_id"]
                    == reference_id
                ):

                    restored = result["image"]

                    compare_images(
                        image,
                        restored,
                        "Optimized Restoration"
                    )

                    if result["parameters"] is None:

                        st.warning(
                            "No candidate improved "
                            "the selected metric. "
                            "Original image retained."
                        )

                    else:

                        st.success(
                            "Optimization completed."
                        )

                        st.json(
                            result["parameters"]
                        )

                    st.metric(
                        "Optimization Time",
                        f"{result['time']:.2f} s"
                    )

                    st.write(
                        "Optimization Objective:",
                        result["objective"]
                    )

                    show_restoration_evaluation(
                        reference,
                        image,
                        restored
                    )

                    df = pd.DataFrame(
                        result["records"]
                    ).sort_values(
                        result["objective"],
                        ascending=False
                    )

                    st.subheader(
                        "Top Optimization Results"
                    )

                    st.dataframe(
                        df.head(10),
                        use_container_width=True
                    )

                    download_csv(
                        df,
                        "optimization_results.csv"
                    )

                    save_processed(restored)

                    download_image(
                        restored,
                        "optimized_restoration.png"
                    )

                    st.caption(
                        "This experiment uses a known "
                        "sharp reference and does not "
                        "measure blind restoration "
                        "performance."
                    )


# ==========================================
# PAGE 9: PERFORMANCE EVALUATION
# ==========================================

elif page == "Performance Evaluation":

    st.title("Performance Evaluation")

    tab1, tab2, tab3 = st.tabs([
        "Image Quality",
        "Model Performance",
        "Computational Performance"
    ])

    # --------------------------------------
    # IMAGE QUALITY
    # --------------------------------------

    with tab1:

        st.subheader(
            "Image Quality Assessment"
        )

        reference_file = st.file_uploader(
            "Upload Sharp Reference Image",
            type=["jpg", "jpeg", "png"],
            key="evaluation_reference"
        )

        processed_file = st.file_uploader(
            "Upload Processed Image (Optional)",
            type=["jpg", "jpeg", "png"],
            key="evaluation_processed"
        )

        reference = read_image(reference_file)

        processed = read_image(processed_file)

        if processed is None and image is not None:

            processed = st.session_state.get(
                "processed_image"
            )

        if processed is not None:

            st.image(
                processed,
                caption="Image Selected for Evaluation",
                width=400
            )

            st.subheader(
                "Reference-Free Measurements"
            )

            measurements = (
                ev.evaluate_single_image(
                    processed
                )
            )

            columns = st.columns(3)

            for column, item in zip(
                columns, measurements.items()
            ):

                column.metric(
                    item[0],
                    format_value(item[1])
                )

            if reference is not None:

                if reference.shape != processed.shape:

                    st.error(
                        "Reference and processed "
                        "images must have the same "
                        "dimensions."
                    )

                else:

                    st.subheader(
                        "Reference-Based Measurements"
                    )

                    compare_images(
                        reference,
                        processed,
                        "Processed Image"
                    )

                    if (
                        image is not None
                        and image.shape
                        == reference.shape
                    ):

                        show_restoration_evaluation(
                            reference,
                            image,
                            processed
                        )

                    else:

                        metrics = show_quality(
                            reference,
                            processed
                        )

                        df = show_features(metrics)

                        download_csv(
                            df,
                            "image_quality_report.csv"
                        )

            else:

                st.info(
                    "Upload a matching sharp reference "
                    "to calculate PSNR, SSIM and MSE."
                )

        else:

            st.info(
                "Process an image in another module "
                "or upload a processed image here."
            )

    # --------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------

    with tab2:

        st.subheader(
            "Random Forest Model Performance"
        )

        metrics = clf.load_model_metrics()

        if metrics is None:

            st.warning(
                "Model metrics file not found."
            )

        else:

            c1, c2, c3, c4 = st.columns(4)

            for column, name in zip(
                [c1, c2, c3, c4],
                [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1_score"
                ]
            ):

                value = metrics.get(name)

                if value is None and name == "f1_score":

                    value = metrics.get("f1")

                if isinstance(
                    value, (int, float)
                ):

                    percentage = (
                        value * 100
                        if value <= 1
                        else value
                    )

                    column.metric(
                        name.replace(
                            "_", " "
                        ).title(),
                        f"{percentage:.2f}%"
                    )

            st.caption(
                "Results are from the synthetic "
                "held-out dataset, not arbitrary "
                "real-world images."
            )

            if "confusion_matrix" in metrics:

                st.subheader(
                    "Confusion Matrix"
                )

                matrix = np.array(
                    metrics["confusion_matrix"]
                )

                labels = [
                    "Sharp",
                    "Gaussian Blur",
                    "Motion Blur"
                ]

                if matrix.shape == (3, 3):

                    fig, ax = plt.subplots(
                        figsize=(6, 5)
                    )

                    im = ax.imshow(
                        matrix,
                        cmap="Purples"
                    )

                    ax.set_xticks(
                        range(3), labels,
                        rotation=20
                    )

                    ax.set_yticks(
                        range(3), labels
                    )

                    ax.set_xlabel(
                        "Predicted Class"
                    )

                    ax.set_ylabel(
                        "Actual Class"
                    )

                    for i in range(3):

                        for j in range(3):

                            ax.text(
                                j, i,
                                str(matrix[i, j]),
                                ha="center",
                                va="center",
                                color=(
                                    "white"
                                    if matrix[i, j]
                                    > matrix.max() / 2
                                    else "black"
                                )
                            )

                    fig.colorbar(im)

                    fig.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

            importance = (
                clf.load_feature_importance()
            )

            if importance is not None:

                st.subheader(
                    "Feature Importance"
                )

                st.bar_chart(
                    importance.head(10).set_index(
                        "Feature"
                    )["Importance"]
                )

                st.dataframe(
                    importance,
                    use_container_width=True
                )

            with st.expander(
                "Complete Model Metrics"
            ):

                st.json(metrics)

    # --------------------------------------
    # COMPUTATIONAL PERFORMANCE
    # --------------------------------------

    with tab3:

        st.subheader(
            "Computational Performance"
        )

        if image is None:

            st.info(
                "Upload an input image to "
                "run the processing benchmark."
            )

        elif st.button(
            "Run Performance Benchmark"
        ):

            operations = [
                (
                    "Gaussian Filtering",
                    lambda: enh.gaussian_filter(
                        image, 5
                    )
                ),
                (
                    "Histogram Equalization",
                    lambda: enh.histogram_equalization(
                        image
                    )
                ),
                (
                    "Fourier Transform",
                    lambda: freq.calculate_fft(
                        image
                    )
                ),
                (
                    "JPEG Compression",
                    lambda: comp.compress_image(
                        image, 75
                    )
                ),
                (
                    "Canny Edge Detection",
                    lambda: seg.canny_edge(
                        image, 50, 150
                    )
                ),
                (
                    "Feature Extraction",
                    lambda: feat.extract_all_features(
                        image
                    )
                ),
                (
                    "Wiener Restoration",
                    lambda: rest.restore_motion_blur(
                        image, 15, 0, 0.01
                    )
                )
            ]

            if clf.is_model_available():

                operations.append((
                    "AI Classification",
                    lambda: clf.predict_blur(
                        image
                    )
                ))

            results = []

            with st.spinner(
                "Running benchmark..."
            ):

                for name, operation in operations:

                    start = time.perf_counter()

                    operation()

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000

                    results.append({
                        "Operation": name,
                        "Time (ms)": elapsed
                    })

            df = pd.DataFrame(results)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                df.set_index("Operation")
            )

            st.caption(
                "These are single-run timings "
                "on the current input image. "
                "Model loading and hardware "
                "may affect the results."
            )

            download_csv(
                df,
                "computational_performance.csv"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="
    text-align: center;
    color: #7953A5;
    font-size: 13px;
    padding: 15px;
">
    Intelligent Image Restoration System
    <br>
    DSC4019 — Digital Image Processing
    <br>
    Python | OpenCV | Scikit-learn | Streamlit
</div>
""", unsafe_allow_html=True)
