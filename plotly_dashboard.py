import time
import hashlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from modules import restoration as rest
from modules import classification as clf
from modules import evaluation as ev


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Intelligent Image Restoration",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# MILKY PURPLE THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #FAF7FD;
}

[data-testid="stSidebar"] {
    background-color: #EEE5F8;
}

h1, h2, h3 {
    color: #63428B !important;
}

[data-testid="stMetric"] {
    background-color: #F1E9FA;
    border: 1px solid #E2D4F3;
    padding: 16px;
    border-radius: 12px;
}

.hero {
    background: linear-gradient(
        120deg, #EDE2F9, #F8F3FC
    );
    padding: 25px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.stDownloadButton > button {
    background-color: #9875C5;
    color: white;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>Intelligent Image Restoration Dashboard</h1>
    <p>
        AI Blur Detection | Image Restoration |
        Interactive Performance Analytics
    </p>
    <p>
        Python · OpenCV · Scikit-learn · Plotly · Streamlit
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def read_image(uploaded_file):

    data = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return None

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def to_gray(image):

    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )


def chart_style(fig, title, height=380):

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=height,
        paper_bgcolor="#FAF7FD",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#63428B"),
        margin=dict(
            l=40,
            r=25,
            t=60,
            b=40
        )
    )

    return fig


def format_number(value):

    if value is None:
        return "N/A"

    if np.isinf(value):
        return "Infinity"

    return f"{value:.4f}"


def download_image(image):

    output = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    success, encoded = cv2.imencode(
        ".png",
        output
    )

    if success:

        st.download_button(
            "Download Restored Image",
            data=encoded.tobytes(),
            file_name="restored_image.png",
            mime="image/png"
        )


# ==========================================
# INTERACTIVE RGB HISTOGRAM
# ==========================================

def create_histogram(image, title):

    fig = go.Figure()

    channels = [
        ("Red", "#E74C3C"),
        ("Green", "#27AE60"),
        ("Blue", "#3498DB")
    ]

    for index, (name, color) in enumerate(
        channels
    ):

        histogram = cv2.calcHist(
            [image],
            [index],
            None,
            [256],
            [0, 256]
        ).flatten()

        fig.add_trace(
            go.Scatter(
                x=np.arange(256),
                y=histogram,
                mode="lines",
                name=name,
                line=dict(
                    color=color,
                    width=2
                )
            )
        )

    fig.update_xaxes(
        title="Pixel Intensity",
        range=[0, 255]
    )

    fig.update_yaxes(
        title="Pixel Count"
    )

    return chart_style(
        fig,
        title
    )


# ==========================================
# COMPARISON CHART
# ==========================================

def comparison_chart(
    before,
    after,
    title,
    axis_title
):

    values = [
        float(before) if np.isfinite(before) else None,
        float(after) if np.isfinite(after) else None
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Before", "After"],
                y=values,
                marker_color=[
                    "#C8B6E2",
                    "#9875C5"
                ],
                text=[
                    format_number(before),
                    format_number(after)
                ],
                textposition="auto"
            )
        ]
    )

    fig.update_yaxes(
        title=axis_title
    )

    return chart_style(
        fig,
        title
    )


# ==========================================
# BLUR CLASSIFICATION CHART
# ==========================================

def probability_chart(probabilities):

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(probabilities.keys()),
                y=list(probabilities.values()),
                marker_color=[
                    "#BDA5DF",
                    "#9875C5",
                    "#704BA0"
                ],
                text=[
                    f"{value:.2f}%"
                    for value in probabilities.values()
                ],
                textposition="auto"
            )
        ]
    )

    fig.update_yaxes(
        title="Confidence (%)",
        range=[0, 100]
    )

    return chart_style(
        fig,
        "AI Blur Classification"
    )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Restoration Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload Blurred Image",
    type=["jpg", "jpeg", "png"]
)

reference_file = st.sidebar.file_uploader(
    "Upload Sharp Reference (Optional)",
    type=["jpg", "jpeg", "png"],
    key="reference_image"
)

st.sidebar.divider()

mode = st.sidebar.selectbox(
    "Restoration Mode",
    [
        "Automatic AI Restoration",
        "Motion Blur Restoration",
        "Gaussian Blur Restoration",
        "Richardson-Lucy Restoration",
        "Advanced Sharpening",
        "Candidate Comparison"
    ]
)

if clf.is_model_available():

    st.sidebar.success(
        "AI Model Available"
    )

else:

    st.sidebar.warning(
        "AI Model Not Found"
    )


# ==========================================
# INITIAL SCREEN
# ==========================================

if uploaded_file is None:

    st.info(
        "Upload a blurred image to begin restoration."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Restoration Modes",
        6
    )

    c2.metric(
        "Visualization",
        "Plotly"
    )

    c3.metric(
        "AI Model",
        "Random Forest"
    )

    st.stop()


# ==========================================
# READ IMAGE
# ==========================================

image = read_image(uploaded_file)

if image is None:

    st.error("Invalid image.")

    st.stop()

height, width = image.shape[:2]

image_hash = hashlib.sha256(
    uploaded_file.getvalue()
).hexdigest()

if st.session_state.get(
    "restoration_image_hash"
) != image_hash:

    st.session_state[
        "restoration_image_hash"
    ] = image_hash

    st.session_state.pop(
        "plotly_restoration_result",
        None
    )

    st.session_state.pop(
        "plotly_classification",
        None
    )

st.sidebar.write(
    f"Resolution: {width} × {height}"
)

st.sidebar.write(
    f"Size: {uploaded_file.size / 1024:.2f} KB"
)


# ==========================================
# CLASSIFICATION
# ==========================================

if (
    "plotly_classification"
    not in st.session_state
    and clf.is_model_available()
):

    try:

        with st.spinner(
            "Analyzing image blur..."
        ):

            st.session_state[
                "plotly_classification"
            ] = clf.predict_blur(image)

    except Exception as error:

        st.warning(
            f"Classification failed: {error}"
        )

classification = st.session_state.get(
    "plotly_classification"
)


# ==========================================
# MANUAL PARAMETERS
# ==========================================

kernel_size = 15
angle = 30
sigma = 2.5
balance = 0.01
iterations = 20
strength = 1.5
blur_type = "Motion"

if mode in [
    "Motion Blur Restoration",
    "Gaussian Blur Restoration",
    "Richardson-Lucy Restoration"
]:

    kernel_size = st.sidebar.slider(
        "Kernel Size",
        3, 51, 15,
        step=2
    )

if mode == "Richardson-Lucy Restoration":

    blur_type = st.sidebar.radio(
        "Blur Type",
        ["Motion", "Gaussian"]
    )

if (
    mode == "Motion Blur Restoration"
    or (
        mode == "Richardson-Lucy Restoration"
        and blur_type == "Motion"
    )
):

    angle = st.sidebar.slider(
        "Motion Angle",
        0, 179, 30
    )

if (
    mode == "Gaussian Blur Restoration"
    or (
        mode == "Richardson-Lucy Restoration"
        and blur_type == "Gaussian"
    )
):

    sigma = st.sidebar.slider(
        "Gaussian Sigma",
        0.5, 10.0, 2.5,
        step=0.5
    )

if mode in [
    "Motion Blur Restoration",
    "Gaussian Blur Restoration"
]:

    balance = st.sidebar.slider(
        "Noise Regularization",
        0.001, 0.100, 0.010,
        step=0.001,
        format="%.3f"
    )

if mode == "Richardson-Lucy Restoration":

    iterations = st.sidebar.slider(
        "Iterations",
        5, 50, 20,
        step=5
    )

if mode == "Advanced Sharpening":

    strength = st.sidebar.slider(
        "Sharpening Strength",
        0.0, 4.0, 1.5,
        step=0.1
    )


# ==========================================
# RESTORE IMAGE
# ==========================================

if st.sidebar.button(
    "Restore Image",
    type="primary",
    width="stretch"
):

    try:

        with st.spinner(
            "Restoring image. Please wait..."
        ):

            start = time.perf_counter()

            parameters = {}
            candidates = []

            if mode in [
                "Automatic AI Restoration",
                "Candidate Comparison"
            ]:

                result = rest.automatic_restore(
                    image,
                    adaptive=True
                )

                restored = result["image"]

                method = result["method"]

                parameters = result.get(
                    "parameters",
                    {}
                )

                candidates = result.get(
                    "candidates",
                    []
                )

            elif mode == "Motion Blur Restoration":

                restored = rest.restore_motion_blur(
                    image,
                    kernel_size=kernel_size,
                    angle=angle,
                    balance=balance
                )

                method = "Motion Wiener Deconvolution"

                parameters = {
                    "Kernel Size": kernel_size,
                    "Angle": angle,
                    "Balance": balance
                }

            elif mode == "Gaussian Blur Restoration":

                restored = rest.restore_gaussian_blur(
                    image,
                    kernel_size=kernel_size,
                    sigma=sigma,
                    balance=balance
                )

                method = "Gaussian Wiener Deconvolution"

                parameters = {
                    "Kernel Size": kernel_size,
                    "Sigma": sigma,
                    "Balance": balance
                }

            elif mode == "Richardson-Lucy Restoration":

                if blur_type == "Motion":

                    kernel = rest.motion_kernel(
                        kernel_size,
                        angle
                    )

                else:

                    kernel = rest.gaussian_kernel(
                        kernel_size,
                        sigma
                    )

                restored = rest.richardson_lucy_restore(
                    image,
                    kernel,
                    iterations=iterations
                )

                method = (
                    f"{blur_type} Richardson-Lucy"
                )

                parameters = {
                    "Kernel Size": kernel_size,
                    "Iterations": iterations,
                    "Angle": angle,
                    "Sigma": sigma
                }

            else:

                restored = rest.unsharp_mask(
                    image,
                    strength=strength
                )

                method = "Unsharp Masking"

                parameters = {
                    "Strength": strength
                }

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            st.session_state[
                "plotly_restoration_result"
            ] = {
                "image": restored,
                "method": method,
                "parameters": parameters,
                "processing_time": elapsed,
                "candidates": candidates,
                "mode": mode
            }

    except Exception as error:

        st.error(
            f"Restoration failed: {error}"
        )


# ==========================================
# AI CLASSIFICATION OVERVIEW
# ==========================================

if classification is not None:

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Detected Image Type",
        classification["display_name"]
    )

    c2.metric(
        "AI Confidence",
        f"{classification['confidence']:.2f}%"
    )

    c3.metric(
        "Original Sharpness",
        f"{rest.calculate_sharpness(image):.2f}"
    )

else:

    st.info(
        "AI classification is unavailable. "
        "Manual restoration can still be used."
    )


# ==========================================
# RESTORATION RESULT
# ==========================================

result = st.session_state.get(
    "plotly_restoration_result"
)

if result is None:

    st.image(
        image,
        caption="Uploaded Image",
        width="stretch"
    )

    st.info(
        "Select a restoration mode and click Restore Image."
    )

    st.stop()

restored = result["image"]

original_sharpness = rest.calculate_sharpness(
    image
)

restored_sharpness = rest.calculate_sharpness(
    restored
)

st.caption(
    f"Displayed result: {result['method']}. "
    "Click Restore Image again after changing parameters."
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Restoration Method",
    result["method"]
)

c2.metric(
    "Processing Time",
    f"{result['processing_time']:.2f} ms"
)

c3.metric(
    "Restored Sharpness",
    f"{restored_sharpness:.2f}",
    delta=(
        f"{restored_sharpness - original_sharpness:.2f}"
    )
)


# ==========================================
# DASHBOARD TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Image Comparison",
    "AI Classification",
    "Histogram Analysis",
    "Performance Evaluation",
    "Pixel Analysis"
])


# ==========================================
# TAB 1: IMAGE COMPARISON
# ==========================================

with tab1:

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Original Blurred Image")

        st.image(
            image,
            width="stretch"
        )

    with c2:

        st.subheader("Restored Image")

        st.image(
            restored,
            width="stretch"
        )

    st.subheader("Restoration Parameters")

    st.json(
        result["parameters"]
    )

    if np.array_equal(image, restored):

        st.warning(
            "The restoration algorithm returned an "
            "unchanged image. Try manual restoration "
            "or compare alternative parameters."
        )

    download_image(restored)

    if (
        result["mode"] == "Candidate Comparison"
        and result["candidates"]
    ):

        st.subheader("Alternative Restoration Candidates")

        st.caption(
            "These candidates are ranked using an "
            "estimated quality score, not actual "
            "reference-based restoration accuracy."
        )

        candidates = result["candidates"][:3]

        columns = st.columns(len(candidates))

        scale = min(
            1.0,
            384 / max(image.shape[:2])
        )

        for index, candidate in enumerate(
            candidates
        ):

            size = max(
                3,
                int(round(
                    candidate["kernel_size"] / scale
                ))
            )

            if size % 2 == 0:
                size += 1

            max_size = min(image.shape[:2])

            if max_size % 2 == 0:
                max_size -= 1

            if max_size < 3:
                continue

            size = min(size, max_size)

            if "angle" in candidate:

                alternative = rest.restore_motion_blur(
                    image,
                    kernel_size=size,
                    angle=candidate["angle"],
                    balance=candidate["balance"]
                )

            else:

                alternative = rest.restore_gaussian_blur(
                    image,
                    kernel_size=size,
                    sigma=candidate["sigma"] / scale,
                    balance=candidate["balance"]
                )

            with columns[index]:

                st.markdown(
                    f"**Candidate {index + 1}**"
                )

                st.image(
                    alternative,
                    width="stretch"
                )

                st.json({
                    **candidate,
                    "full_image_kernel_size": size
                })

                if st.button(
                    "Select Candidate",
                    key=f"candidate_{index}"
                ):

                    st.session_state[
                        "plotly_restoration_result"
                    ]["image"] = alternative

                    st.session_state[
                        "plotly_restoration_result"
                    ]["parameters"] = {
                        **candidate,
                        "full_image_kernel_size": size
                    }

                    st.session_state[
                        "plotly_restoration_result"
                    ]["method"] = (
                        f"Selected Wiener Candidate {index + 1}"
                    )

                    st.rerun()


# ==========================================
# TAB 2: AI CLASSIFICATION
# ==========================================

with tab2:

    if classification is not None:

        st.plotly_chart(
            probability_chart(
                classification["probabilities"]
            ),
            width="stretch"
        )

        st.info(
            clf.recommend_restoration(
                classification["prediction"]
            )
        )

        st.caption(
            "Classification confidence represents "
            "the predicted blur type, not the "
            "accuracy of the restored image."
        )

    else:

        st.warning(
            "AI classification is unavailable."
        )

    model_metrics = clf.load_model_metrics()

    if model_metrics:

        st.subheader("Trained Model Performance")

        st.json(model_metrics)

    importance = clf.load_feature_importance()

    if importance is not None:

        st.subheader("Feature Importance")

        top_features = importance.head(15)

        fig = go.Figure(
            go.Bar(
                x=top_features["Importance"],
                y=top_features["Feature"],
                orientation="h",
                marker_color="#9875C5"
            )
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            chart_style(
                fig,
                "Top 15 Classification Features",
                500
            ),
            width="stretch"
        )


# ==========================================
# TAB 3: HISTOGRAM ANALYSIS
# ==========================================

with tab3:

    c1, c2 = st.columns(2)

    with c1:

        st.plotly_chart(
            create_histogram(
                image,
                "Original RGB Histogram"
            ),
            width="stretch"
        )

    with c2:

        st.plotly_chart(
            create_histogram(
                restored,
                "Restored RGB Histogram"
            ),
            width="stretch"
        )

    st.caption(
        "Hover over the charts to inspect pixel counts. "
        "Click the legend to show or hide colour channels."
    )


# ==========================================
# TAB 4: PERFORMANCE EVALUATION
# ==========================================

with tab4:

    original_metrics = ev.evaluate_single_image(
        image
    )

    restored_metrics = ev.evaluate_single_image(
        restored
    )

    c1, c2 = st.columns(2)

    with c1:

        st.plotly_chart(
            comparison_chart(
                original_metrics["Sharpness"],
                restored_metrics["Sharpness"],
                "Sharpness Comparison",
                "Laplacian Variance"
            ),
            width="stretch"
        )

    with c2:

        st.plotly_chart(
            comparison_chart(
                original_metrics["Entropy"],
                restored_metrics["Entropy"],
                "Entropy Comparison",
                "Entropy (bits)"
            ),
            width="stretch"
        )

    st.plotly_chart(
        comparison_chart(
            original_metrics["Edge Density"],
            restored_metrics["Edge Density"],
            "Edge Density Comparison",
            "Edge Pixel Fraction"
        ),
        width="stretch"
    )

    report = pd.DataFrame({
        "Metric": list(original_metrics.keys()),
        "Original": list(original_metrics.values()),
        "Restored": [
            restored_metrics[key]
            for key in original_metrics
        ]
    })

    st.dataframe(
        report,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Increased sharpness or edge density alone "
        "does not prove that lost image details "
        "were recovered."
    )

    st.download_button(
        "Download Image Metrics",
        data=report.to_csv(index=False),
        file_name="restoration_metrics.csv",
        mime="text/csv"
    )

    # ======================================
    # REFERENCE-BASED EVALUATION
    # ======================================

    st.subheader("Reference-Based Evaluation")

    if reference_file is None:

        st.info(
            "Upload the matching sharp reference "
            "image to calculate actual restoration "
            "PSNR, SSIM and MSE."
        )

    else:

        reference = read_image(reference_file)

        if reference is None:

            st.error(
                "Unable to read reference image."
            )

        elif reference.shape != image.shape:

            st.error(
                "The reference and blurred image "
                "must have the same dimensions."
            )

        else:

            evaluation = ev.evaluate_restoration(
                reference,
                image,
                restored
            )

            before = evaluation["before"]

            after = evaluation["after"]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Restored PSNR",
                format_number(after["PSNR"])
            )

            c2.metric(
                "Restored SSIM",
                format_number(after["SSIM"])
            )

            c3.metric(
                "Restored MSE",
                format_number(after["MSE"])
            )

            c1, c2, c3 = st.columns(3)

            with c1:

                st.plotly_chart(
                    comparison_chart(
                        before["PSNR"],
                        after["PSNR"],
                        "PSNR Comparison",
                        "PSNR (dB)"
                    ),
                    width="stretch"
                )

            with c2:

                st.plotly_chart(
                    comparison_chart(
                        before["SSIM"],
                        after["SSIM"],
                        "SSIM Comparison",
                        "SSIM"
                    ),
                    width="stretch"
                )

            with c3:

                st.plotly_chart(
                    comparison_chart(
                        before["MSE"],
                        after["MSE"],
                        "MSE Comparison",
                        "Mean Squared Error"
                    ),
                    width="stretch"
                )

            if (
                after["SSIM"] > before["SSIM"]
                and after["MSE"] < before["MSE"]
            ):

                st.success(
                    "Restoration improved both "
                    "structural similarity and "
                    "pixel reconstruction error."
                )

            else:

                st.warning(
                    "Restoration did not improve "
                    "both reference-based metrics. "
                    "Try different restoration parameters."
                )

            reference_report = pd.DataFrame({
                "Metric": ["PSNR", "SSIM", "MSE"],
                "Before": [
                    before["PSNR"],
                    before["SSIM"],
                    before["MSE"]
                ],
                "After": [
                    after["PSNR"],
                    after["SSIM"],
                    after["MSE"]
                ]
            })

            st.dataframe(
                reference_report,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download Evaluation Report",
                data=reference_report.to_csv(
                    index=False
                ),
                file_name="reference_evaluation.csv",
                mime="text/csv"
            )


# ==========================================
# TAB 5: INTERACTIVE PIXEL ANALYSIS
# ==========================================

with tab5:

    selected = st.radio(
        "Select Image",
        ["Original", "Restored"],
        horizontal=True
    )

    selected_image = (
        image
        if selected == "Original"
        else restored
    )

    gray = to_gray(
        selected_image
    )

    resolution = st.slider(
        "Visualization Resolution",
        32, 256, 128,
        step=32
    )

    color_scale = st.selectbox(
        "Colour Scale",
        [
            "Purples",
            "Viridis",
            "Plasma",
            "Inferno",
            "Gray"
        ]
    )

    h, w = gray.shape

    scale = min(
        1.0,
        resolution / max(h, w)
    )

    preview = cv2.resize(
        gray,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        ),
        interpolation=cv2.INTER_AREA
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = go.Figure(
            go.Heatmap(
                z=preview,
                colorscale=color_scale,
                zmin=0,
                zmax=255
            )
        )

        fig.update_yaxes(
            autorange="reversed",
            scaleanchor="x"
        )

        st.plotly_chart(
            chart_style(
                fig,
                "2D Intensity Heatmap",
                500
            ),
            width="stretch"
        )

    with c2:

        fig = go.Figure(
            go.Surface(
                z=preview,
                colorscale=color_scale,
                cmin=0,
                cmax=255
            )
        )

        fig.update_layout(
            scene=dict(
                xaxis_title="X Coordinate",
                yaxis_title="Y Coordinate",
                zaxis_title="Intensity",
                zaxis=dict(
                    range=[0, 255]
                ),
                yaxis=dict(
                    autorange="reversed"
                )
            )
        )

        st.plotly_chart(
            chart_style(
                fig,
                "3D Intensity Surface",
                500
            ),
            width="stretch"
        )

    st.caption(
        "These visualizations represent grayscale "
        "pixel intensity, not physical image depth."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#7953A5;
    padding:15px;
">
    Intelligent Image Restoration System
    <br>
    DSC4019 — Digital Image Processing
    <br>
    Powered by Python, OpenCV, Plotly and Streamlit
</div>
""", unsafe_allow_html=True)