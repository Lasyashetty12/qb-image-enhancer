import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
import streamlit.components.v1 as components
import base64

from streamlit_paste_button import paste_image_button

st.set_page_config(
    page_title="Diagram Clarity Enhancer",
    page_icon="🖼️",
    layout="wide"
)

st.title("Diagram Clarity Enhancer")
st.caption("Upload, drag and drop, or paste a diagram. Enhance black text/lines and blue diagram lines.")

def enhance_diagram(
    pil_image,
    keep_blue=False,
    black_threshold=220,
    blue_saturation=150,
    blue_value=30,
    adaptive=False,
    remove_speckles=True,
):

    # 1. Convert image
    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # 2. Detect blue lines automatically
    lower_blue = np.array([85, blue_saturation, blue_value])
    upper_blue = np.array([140, 255, 255])

    blue_mask = cv2.inRange(
        hsv, lower_blue, upper_blue
    )

    # 3. Gentle edge-preserving noise reduction
    smooth = cv2.bilateralFilter(
        gray, 5, 25, 25
    )

    # 4. Automatically estimate image contrast
    p2, p98 = np.percentile(smooth, (2, 98))

    if p98 - p2 < 10:
        p2, p98 = np.percentile(smooth, (0.5, 99.5))

    normalized = np.clip(
        (smooth.astype(np.float32) - p2)
        * 255.0 / max(p98 - p2, 1),
        0, 255
    )

    normalized = normalized.astype(np.uint8)

    # 5. Mild local contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(normalized)

    # 6. Automatically darken foreground details
    # Smooth tonal curve: avoids abrupt black/white breaks
    x = contrast.astype(np.float32) / 255.0

    gamma = 1.30
    output = 255.0 * np.power(x, gamma)

    output = np.clip(output, 0, 255).astype(np.uint8)

    # 7. Very gentle sharpening
    blurred = cv2.GaussianBlur(
        output, (0, 0), 0.8
    )

    output = cv2.addWeighted(
        output, 1.15,
        blurred, -0.15, 0
    )

    output = np.clip(output, 0, 255).astype(np.uint8)

    # 8. Apply the foreground controls
    black_mask = output < black_threshold

    if adaptive:
        block_size = 21
        adaptive_constant = int(round(12 - (black_threshold - 40) * 6 / 180))
        adaptive_mask = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            max(adaptive_constant, 2),
        )
        black_mask |= adaptive_mask > 0

    if remove_speckles:
        black_mask = cv2.morphologyEx(
            black_mask.astype(np.uint8),
            cv2.MORPH_OPEN,
            np.ones((2, 2), np.uint8),
        ).astype(bool)

    # Do not darken detected blue lines with the black-line mask.
    black_mask[blue_mask > 0] = False

    # 9. Convert blue lines to black or preserve blue
    if keep_blue:
        final = cv2.cvtColor(
            output, cv2.COLOR_GRAY2RGB
        )
        final[black_mask] = [0, 0, 0]
        final[blue_mask > 0] = [0, 75, 190]
        return Image.fromarray(final)

    output[black_mask | (blue_mask > 0)] = 0

    return Image.fromarray(output)


def to_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Input: upload/drag-drop OR clipboard paste.
st.subheader("1. Add an image")
upload_col, paste_col = st.columns([1.2, 1])

with upload_col:
    uploaded_file = st.file_uploader(
        "Upload or drag and drop",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="You can drag an image file directly into this box.",
        key="diagram_upload"
    )

with paste_col:
    st.write("Paste from clipboard")
    paste_result = paste_image_button(
        "📋 Paste image",
        key="diagram_clipboard",
        errors="raise"
    )

# Keep the latest selected image in session state.
if uploaded_file is not None:
    st.session_state["source_image"] = Image.open(uploaded_file).convert("RGB")
    st.session_state["source_name"] = uploaded_file.name

if paste_result.image_data is not None:
    st.session_state["source_image"] = paste_result.image_data.convert("RGB")
    st.session_state["source_name"] = "pasted_image"

source_image = st.session_state.get("source_image")

with st.sidebar:
    st.header("Enhancement settings")
    black_threshold = st.slider("Black-line sensitivity", 40, 220, 220)
    blue_saturation = st.slider("Blue colour sensitivity", 10, 150, 150)
    blue_value = st.slider("Blue brightness minimum", 10, 150, 30)
    keep_blue = st.toggle("Keep blue lines blue", value=False)
    adaptive = st.toggle("Adaptive thresholding", value=False)
    remove_speckles = st.toggle("Remove small speckles", value=True)

if source_image is not None:
    st.success(f"Image ready: {st.session_state.get('source_name', 'image')}")

    enhanced_image = enhance_diagram(
        source_image,
        black_threshold=black_threshold,
        blue_saturation=blue_saturation,
        blue_value=blue_value,
        keep_blue=keep_blue,
        adaptive=adaptive,
        remove_speckles=remove_speckles
    )

    st.subheader("2. Compare results")
    original_col, enhanced_col = st.columns(2)

    with original_col:
        st.markdown("**Original image**")
        st.image(source_image, use_container_width=True)

    with enhanced_col:
        st.markdown("**Enhanced image**")
        st.image(enhanced_image, use_container_width=True)

    png_data = to_png_bytes(enhanced_image)

    st.subheader("3. Copy or download")
    copy_col, download_col = st.columns(2)

    with copy_col:
        encoded_image = base64.b64encode(png_data).decode("ascii")
        components.html(
            f"""
            <button id="copy-enhanced-image" style="
                width:100%; padding:12px; border:0; border-radius:8px;
                background:#166534; color:white; font-size:15px;
                font-weight:600; cursor:pointer;">
                📋 Copy enhanced image
            </button>
            <div id="copy-status" style="font:13px system-ui; margin-top:7px;"></div>
            <script>
              const encoded = "{encoded_image}";
              document.getElementById("copy-enhanced-image").addEventListener("click", async () => {{
                const status = document.getElementById("copy-status");
                try {{
                  const binary = atob(encoded);
                  const bytes = new Uint8Array(binary.length);
                  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                  const blob = new Blob([bytes], {{type: "image/png"}});
                  await navigator.clipboard.write([
                    new ClipboardItem({{"image/png": blob}})
                  ]);
                  status.textContent = "Copied! Paste the image wherever you need it.";
                  status.style.color = "#15803d";
                }} catch (error) {{
                  status.textContent = "Copy is blocked by this browser. Use Download PNG instead.";
                  status.style.color = "#b45309";
                }}
              }});
            </script>
            """,
            height=65
        )

    with download_col:
        st.download_button(
            "⬇️ Download enhanced PNG",
            data=png_data,
            file_name="enhanced_diagram.png",
            mime="image/png",
            use_container_width=True
        )

    if st.button("Clear image", use_container_width=True):
        st.session_state.pop("source_image", None)
        st.session_state.pop("source_name", None)
        st.rerun()

else:
    st.info("Upload an image or copy an image first, then click **Paste image**.")
    st.caption(
        "Clipboard paste requires a browser that supports the Clipboard API. "
        "It generally works on localhost and HTTPS sites in supported browsers."
    )