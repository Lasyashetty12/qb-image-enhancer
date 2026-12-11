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


def remove_small_components(mask, min_area):
    """Drop connected blobs smaller than min_area, without eroding thin strokes."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def enhance_diagram(
    pil_image,
    black_threshold=220,
    blue_saturation=35,
    blue_value=30,
    keep_blue=False,
    adaptive=False,
    remove_speckles=True,
    scale=2,
    min_component_area=15,
    close_kernel=3,
):
    """Create a high-contrast image retaining dark strokes and blue strokes,
    without breaking thin lines."""
    rgb = np.array(pil_image.convert("RGB"))

    # Upscale first so thin strokes are thicker and gaps are relatively smaller.
    if scale > 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Dark text and lines.
    black_mask = cv2.inRange(gray, 0, black_threshold)

    # Blue lines.
    lower_blue = np.array([85, blue_saturation, blue_value], dtype=np.uint8)
    upper_blue = np.array([140, 255, 255], dtype=np.uint8)
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Optional adaptive threshold (block size must be odd and scales with upscaling).
    if adaptive:
        block = 31 * scale | 1
        local_mask = cv2.adaptiveThreshold(
            cv2.medianBlur(gray, 3),
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            9
        )
        black_mask = cv2.bitwise_or(black_mask, local_mask)

    # Close small gaps inside strokes (this reconnects the broken bonds).
    close_k = np.ones((close_kernel, close_kernel), np.uint8)
    black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, close_k)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, close_k)

    # Remove specks by blob size. Unlike MORPH_OPEN, this does not erode thin lines.
    if remove_speckles:
        black_mask = remove_small_components(black_mask, min_component_area)
        blue_mask = remove_small_components(blue_mask, min_component_area)

    if keep_blue:
        output = np.full((*gray.shape, 3), 255, dtype=np.uint8)
        output[black_mask > 0] = [0, 0, 0]
        output[blue_mask > 0] = [0, 90, 220]
        return Image.fromarray(output)

    combined = cv2.bitwise_or(black_mask, blue_mask)
    output = np.full(gray.shape, 255, dtype=np.uint8)
    output[combined > 0] = 0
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
    scale = st.slider("Upscale factor (fixes broken lines)", 1, 4, 2)
    close_kernel = st.slider("Gap-closing strength", 1, 7, 3, step=2)
    min_component_area = st.slider("Minimum speck size (px)", 1, 100, 50)

if source_image is not None:
    st.success(f"Image ready: {st.session_state.get('source_name', 'image')}")

    enhanced_image = enhance_diagram(
        source_image,
        black_threshold=black_threshold,
        blue_saturation=blue_saturation,
        blue_value=blue_value,
        keep_blue=keep_blue,
        adaptive=adaptive,
        remove_speckles=remove_speckles,
        scale=scale,
        min_component_area=min_component_area,
        close_kernel=close_kernel,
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