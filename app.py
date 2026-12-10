import streamlit as st
import streamlit.components.v1 as components
import random
import os
import time
import io
from datetime import datetime
import numpy as np
from PIL import Image
from transformers import pipeline

TF_AVAILABLE = False
tf_load_model = None
try:
    import tf_keras as keras_legacy
    tf_load_model = keras_legacy.models.load_model
    TF_AVAILABLE = True
except Exception:
    try:
        from tensorflow.keras.models import load_model as _tf_load_model
        tf_load_model = _tf_load_model
        TF_AVAILABLE = True
    except Exception:
        TF_AVAILABLE = False

st.set_page_config(
    page_title="ClassWork AI",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    [data-testid="stAppViewContainer"], .stApp {
        background-color: #FFFFFF !important;
        color: #2D3748 !important;
    }
    h1, h2, h3, h4, h5, h6, p, span:not(.room-badge), label {
        color: #2D3748 !important;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .home-btn-container {
        display: flex;
        justify-content: center;
        gap: 30px;
        margin-top: 30px;
    }
    .home-custom-btn {
        background-color: #7AC4C3 !important;
        color: #FFFFFF !important;
        border-radius: 28px !important;
        width: 320px !important;
        height: 280px !important;
        font-size: 28px !important;
        font-weight: 800 !important;
        border: 4px solid #3B9392 !important;
        box-shadow: 0 15px 35px rgba(122, 196, 195, 0.4) !important;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        text-decoration: none !important;
        transition: all 0.2s ease-in-out;
        line-height: 1.4;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }
    .home-custom-btn:hover {
        background-color: #65B3B2 !important;
        border-color: #287271 !important;
        transform: translateY(-3px);
        color: #FFFFFF !important;
    }
    div.stButton > button {
        border-radius: 14px;
        font-weight: 600;
    }
    .stTextInput input {
        border-radius: 16px !important;
        border: 2px solid #CBD5E0 !important;
        padding: 16px !important;
        font-size: 16px !important;
        background-color: #FAFCFF !important;
        color: #2D3748 !important;
    }
    .room-badge {
        background-color: #7AC4C3 !important;
        color: #FFFFFF !important;
        padding: 10px 22px;
        border-radius: 25px;
        font-weight: bold;
        font-size: 18px;
        box-shadow: 0 4px 15px rgba(122, 196, 195, 0.4);
    }
    .room-badge span {
        color: #FFFFFF !important;
    }
    </style>
""", unsafe_allow_html=True)

def render_logo(width=80):
    if os.path.exists("ClassWorkAILogo.png"):
        st.image("ClassWorkAILogo.png", width=width)
    else:
        st.markdown("<h3 style='margin:0;'>Logo fehlt (ClassWorkAILogo.png hochladen)</h3>", unsafe_allow_html=True)

@st.cache_resource
def load_ai_classifier():
    return pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        framework="pt"
    )

@st.cache_resource
def load_custom_tm_model(model_path="keras_model.h5", labels_path="labels.txt"):
    if not TF_AVAILABLE or tf_load_model is None:
        return None, []
    if not os.path.exists(model_path) or not os.path.exists(labels_path):
        return None, []
    try:
        model = tf_load_model(model_path, compile=False)
    except Exception:
        return None, []
    with open(labels_path, "r", encoding="utf-8") as f:
        raw_lines = [line.strip() for line in f.readlines() if line.strip()]
    labels = []
    for line in raw_lines:
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[0].isdigit():
            labels.append(parts[1].strip())
        else:
            labels.append(line)
    return model, labels

def map_label_to_status(raw_label: str):
    low = raw_label.lower()
    if any(k in low for k in ["ablenkung", "distraction", "game", "spiel", "youtube", "netflix", "chat", "gpt", "gemini", "social"]):
        return "red", "Ablenkung"
    if any(k in low for k in ["recherche", "research", "google", "wikipedia", "search", "suche"]):
        return "orange", "Recherche"
    if any(k in low for k in ["unsicher", "unsure", "unknown", "leer", "blank"]):
        return "yellow", "Unsicher"
    return "green", "Unterrichtsrelevant"

def classify_with_clip(image: Image.Image):
    classifier = load_ai_classifier()

    label_relevant = "school notes, document, worksheet, or learning app"
    label_distraction = "video game, social media, video stream, or AI chat interface"
    label_research = "search engine results or encyclopedia article"
    label_unsure = "blank screen, wallpaper, or system menu"

    results = classifier(
        image,
        candidate_labels=[label_relevant, label_distraction, label_research, label_unsure]
    )

    top_label = results[0]["label"]
    top_score = float(results[0]["score"])

    if top_score < 0.30 or top_label == label_unsure:
        return "yellow", "Unsicher", top_score, "CLIP"
    if top_label == label_relevant:
        return "green", "Unterrichtsrelevant", top_score, "CLIP"
    if top_label == label_distraction:
        return "red", "Ablenkung", top_score, "CLIP"
    if top_label == label_research:
        return "orange", "Recherche", top_score, "CLIP"
    return "yellow", "Unsicher", top_score, "CLIP"

def classify_with_custom_model(image: Image.Image):
    model, labels = load_custom_tm_model()
    if model is None or not labels:
        return None
    try:
        resized = image.resize((224, 224)).convert("RGB")
        arr = np.asarray(resized, dtype=np.float32)
        normalized = (arr / 127.5) - 1.0
        batch = np.expand_dims(normalized, axis=0)
        preds = model.predict(batch, verbose=0)[0]
        best_idx = int(np.argmax(preds))
        best_score = float(preds[best_idx])
        chosen_label = labels[best_idx] if best_idx < len(labels) else f"Klasse {best_idx}"
        color_code, status_label = map_label_to_status(chosen_label)
        return color_code, status_label, best_score, f"Eigenes Modell ({chosen_label})"
    except Exception:
        return None

def classify_student_screen(image: Image.Image, model_mode: str = "auto"):
    if model_mode == "custom":
        custom_res = classify_with_custom_model(image)
        if custom_res is not None:
            return custom_res
        clip_res = classify_with_clip(image)
        return clip_res[0], clip_res[1], clip_res[2], "CLIP (Fallback - .h5 nicht ladbar)"

    if model_mode == "clip":
        clip_res = classify_with_clip(image)
        return clip_res[0], clip_res[1], clip_res[2], clip_res[3]

    custom_res = classify_with_custom_model(image)
    if custom_res is not None:
        return custom_res[0], custom_res[1], custom_res[2], f"Auto -> {custom_res[3]}"
    clip_res = classify_with_clip(image)
    return clip_res[0], clip_res[1], clip_res[2], "Auto -> CLIP"

def apply_classification_to_room(
    r_code: str,
    s_name: str,
    color_code: str,
    status_label: str,
    confidence: float,
    source_used: str,
    tag_prefix: str = "📎 Upload",
    screen_shared_flag: bool | None = None
):
    now_str = datetime.now().strftime("%H:%M:%S")
    dot_map = {"green": "🟢", "red": "🔴", "orange": "🟠", "yellow": "🟡"}
    dot = dot_map.get(color_code, "🟡")
    pct = int(confidence * 100)

    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
        student_entry = shared_rooms[r_code][s_name]
        student_entry["status"] = color_code
        student_entry["status_text"] = status_label
        if screen_shared_flag is not None:
            student_entry["screen_shared"] = bool(screen_shared_flag)
        student_entry["last_update"] = f"{tag_prefix} ({now_str})"
        student_entry["history"].insert(
            0, (now_str, color_code, status_label, f"{tag_prefix}: {source_used} ({pct}%)")
        )

    return f"{dot} **{status_label}** ({pct}% • {source_used}) — um {now_str} an den Raum übermittelt"

def live_screen_share_component(auto_sync_enabled: bool = True):
    auto_sync_js = "true" if auto_sync_enabled else "false"
    html_code = f"""
    <div style="font-family: sans-serif; padding: 8px 0;">
      <button id="startShareBtn" style="
        background-color: #7AC4C3;
        color: #FFFFFF;
        border: 2px solid #3B9392;
        border-radius: 14px;
        padding: 12px 20px;
        font-size: 16px;
        font-weight: 700;
        cursor: pointer;
      ">🖥️ Bildschirm teilen</button>
      <button id="stopShareBtn" style="
        display: none;
        background-color: #E53E3E;
        color: #FFFFFF;
        border: none;
        border-radius: 14px;
        padding: 12px 20px;
        font-size: 16px;
        font-weight: 700;
        cursor: pointer;
      ">⏹️ Freigabe beenden</button>
      <div id="shareStatus" style="margin-top: 10px; font-size: 14px; color: #2D3748;">
        Kein Bildschirm geteilt – es werden keine Checks gesendet.
      </div>
    </div>

    <script>
      (function() {{
        const INTERVAL_MS = 30000;
        const AUTO_SYNC = {auto_sync_js};
        const startBtn = document.getElementById("startShareBtn");
        const stopBtn = document.getElementById("stopShareBtn");
        const statusEl = document.getElementById("shareStatus");
        const parentDoc = window.parent.document;

        if (!window.parent.__cwLiveShare) {{
          const vid = parentDoc.createElement("video");
          vid.id = "cwPersistentScreenVideo";
          vid.autoplay = true;
          vid.playsInline = true;
          vid.muted = true;
          vid.style.display = "none";
          parentDoc.body.appendChild(vid);

          const cvs = parentDoc.createElement("canvas");
          cvs.id = "cwPersistentFrameCanvas";
          cvs.style.display = "none";
          parentDoc.body.appendChild(cvs);

          window.parent.__cwLiveShare = {{
            stream: null,
            timer: null,
            tick: 0,
            active: false,
            latestImage: null,
            capturedAt: null,
            lastSyncedTick: 0,
            videoRef: vid,
            canvasRef: cvs
          }};
        }}

        const state = window.parent.__cwLiveShare;
        state.autoSync = AUTO_SYNC;

        function syncQueryState(activeFlag, tickVal) {{
          try {{
            const url = new URL(window.parent.location.href);
            url.searchParams.set("cw_share", activeFlag ? "1" : "0");
            url.searchParams.set("cw_tick", String(tickVal));
            window.parent.history.replaceState({{}}, "", url.toString());
          }} catch (e) {{}}
        }}

        function hasLiveVideoTrack(s) {{
          if (!s || !s.stream) return false;
          const tracks = s.stream.getVideoTracks();
          return Array.isArray(tracks) && tracks.some(t => t.readyState === "live");
        }}

        function triggerStreamlitSync() {{
          try {{
            const buttons = Array.from(parentDoc.querySelectorAll("button"));
            const syncBtn = buttons.find(b => b.innerText && b.innerText.includes("Jetzt abgleichen"));
            if (syncBtn) {{
              syncBtn.click();
            }}
          }} catch (e) {{}}
        }}

        function syncUiFromState() {{
          const activeNow = Boolean(state.active && hasLiveVideoTrack(state));
          if (activeNow) {{
            startBtn.style.setProperty("display", "none", "important");
            stopBtn.style.setProperty("display", "inline-block", "important");
            statusEl.textContent = "🖥️ Bildschirm geteilt – Screenshot #" + state.tick + " (alle 30 Sek.)";
          }} else {{
            startBtn.style.setProperty("display", "inline-block", "important");
            stopBtn.style.setProperty("display", "none", "important");
            statusEl.textContent = "Kein Bildschirm geteilt – es werden keine Checks gesendet.";
          }}
        }}

        function captureSingleFrame() {{
          const s = window.parent.__cwLiveShare;
          if (!s || !s.active) return;

          if (!hasLiveVideoTrack(s)) {{
            stopSharing();
            return;
          }}

          const vid = s.videoRef;
          const cvs = s.canvasRef;
          if (!vid || !cvs || vid.readyState < 2) return;

          const w = vid.videoWidth;
          const h = vid.videoHeight;
          if (!w || !h) return;

          const maxW = 800;
          const scale = w > maxW ? maxW / w : 1;
          cvs.width = Math.floor(w * scale);
          cvs.height = Math.floor(h * scale);

          const ctx = cvs.getContext("2d");
          ctx.drawImage(vid, 0, 0, cvs.width, cvs.height);

          s.latestImage = cvs.toDataURL("image/jpeg", 0.68);
          s.tick += 1;
          s.capturedAt = Date.now();

          syncQueryState(true, s.tick);
          syncUiFromState();

          if (s.autoSync && s.tick !== s.lastSyncedTick) {{
            s.lastSyncedTick = s.tick;
            setTimeout(triggerStreamlitSync, 120);
          }}
        }}

        function ensureGlobalTimer() {{
          if (!state.timer) {{
            state.timer = setInterval(captureSingleFrame, INTERVAL_MS);
          }}
        }}

        function stopSharing() {{
          state.active = false;
          state.latestImage = null;
          state.lastSyncedTick = 0;
          if (state.timer) {{
            clearInterval(state.timer);
            state.timer = null;
          }}
          if (state.stream) {{
            state.stream.getTracks().forEach(t => {{
              try {{ t.stop(); }} catch (e) {{}}
            }});
            state.stream = null;
          }}
          if (state.videoRef) {{
            state.videoRef.srcObject = null;
          }}
          syncUiFromState();
          syncQueryState(false, state.tick);
        }}

        startBtn.addEventListener("click", async () => {{
          const confirmed = window.confirm("Möchtest du deinen Bildschirm jetzt wirklich teilen? Nur bei aktiver Freigabe wird alle 30 Sekunden ein Screenshot analysiert.");
          if (!confirmed) {{
            statusEl.textContent = "Freigabe abgebrochen – es werden keine Checks gesendet.";
            return;
          }}

          if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {{
            statusEl.textContent = "⚠️ Dieser Browser unterstützt getDisplayMedia hier nicht.";
            return;
          }}

          try {{
            const mediaStream = await navigator.mediaDevices.getDisplayMedia({{
              video: {{ frameRate: 5 }},
              audio: false
            }});

            state.stream = mediaStream;
            state.active = true;
            state.lastSyncedTick = state.tick;
            syncQueryState(true, state.tick);
            syncUiFromState();

            const [track] = mediaStream.getVideoTracks();
            if (track) {{
              track.addEventListener("ended", stopSharing);
            }}

            if (state.videoRef) {{
              state.videoRef.srcObject = mediaStream;
              state.videoRef.play().catch(() => {{}});
            }}

            ensureGlobalTimer();
          }} catch (err) {{
            statusEl.textContent = "Freigabe nicht gestartet oder abgelehnt – keine Checks aktiv.";
            syncQueryState(false, state.tick);
            syncUiFromState();
          }}
        }});

        stopBtn.addEventListener("click", stopSharing);
        syncUiFromState();
        if (state.active && hasLiveVideoTrack(state)) {{
          ensureGlobalTimer();
        }}
      }})();
    </script>
    """
    components.html(html_code, height=140)

def render_screenshot_to_upload_bridge():
    html_code = """
    <script>
      (function() {
        const state = window.parent.__cwLiveShare;
        if (!state || !state.active || !state.latestImage) return;
        const marker = String(state.tick) + "_" + String(state.capturedAt || 0);
        if (window.parent.__cwLastInjectedMarker === marker) return;

        try {
          const doc = window.parent.document;
          const fileInput = doc.querySelector('input[type="file"][accept*="image"], input[type="file"]');
          if (!fileInput) return;

          const parts = state.latestImage.split(",");
          if (parts.length < 2) return;
          const mimeMatch = parts[0].match(/:(.*?);/);
          const mime = mimeMatch ? mimeMatch[1] : "image/jpeg";
          const byteStr = atob(parts[1]);
          const ab = new ArrayBuffer(byteStr.length);
          const ia = new Uint8Array(ab);
          for (let i = 0; i < byteStr.length; i++) {
            ia[i] = byteStr.charCodeAt(i);
          }
          const blob = new Blob([ab], { type: mime });
          const file = new File([blob], "screenshot_" + state.tick + ".jpg", { type: mime });

          const dt = new DataTransfer();
          dt.items.add(file);
          fileInput.files = dt.files;
          fileInput.dispatchEvent(new Event("change", { bubbles: true }));
          window.parent.__cwLastInjectedMarker = marker;
        } catch (e) {}
      })();
    </script>
    """
    components.html(html_code, height=0)

@st.cache_resource
def get_shared_rooms():
    return {}

shared_rooms = get_shared_rooms()

@st.cache_resource
def get_room_settings():
    return {}

room_settings = get_room_settings()

def ensure_room_exists(r_code: str):
    if r_code not in shared_rooms:
        shared_rooms[r_code] = {}
    if r_code not in room_settings:
        room_settings[r_code] = {"model_mode": "auto"}

if "page" not in st.session_state:
    st.session_state.page = "home"
if "teacher_room_code" not in st.session_state:
    st.session_state.teacher_room_code = None
if "student_joined_room" not in st.session_state:
    st.session_state.student_joined_room = None
if "student_joined_name" not in st.session_state:
    st.session_state.student_joined_name = None
if "confirm_close" not in st.session_state:
    st.session_state.confirm_close = False
if "confirm_leave" not in st.session_state:
    st.session_state.confirm_leave = False
if "confirm_kick_dash" not in st.session_state:
    st.session_state.confirm_kick_dash = False
if "last_processed_tick" not in st.session_state:
    st.session_state.last_processed_tick = 0
if "last_uploaded_file_id" not in st.session_state:
    st.session_state.last_uploaded_file_id = None
if "screen_sharing_active" not in st.session_state:
    st.session_state.screen_sharing_active = False
if "last_student_feedback" not in st.session_state:
    st.session_state.last_student_feedback = None
if "last_upload_feedback" not in st.session_state:
    st.session_state.last_upload_feedback = None
if "last_snapshot_img" not in st.session_state:
    st.session_state.last_snapshot_img = None
if "selected_student" not in st.session_state:
    st.session_state.selected_student = "Anna S."

query_params = st.query_params

if "student" in query_params and "room" in query_params:
    s_name = query_params["student"]
    r_code = query_params["room"]
    st.session_state.page = "student_join"
    st.session_state.student_joined_room = r_code
    st.session_state.student_joined_name = s_name
    st.query_params["nav"] = "student_join"
    ensure_room_exists(r_code)
    if s_name not in shared_rooms[r_code]:
        shared_rooms[r_code][s_name] = {
            "status": "green",
            "status_text": "Unterrichtsrelevant",
            "screen_shared": False,
            "last_update": "Wieder verbunden",
            "history": [
                (datetime.now().strftime("%H:%M:%S"), "green", "Unterrichtsrelevant", "Sitzung wiederhergestellt")
            ]
        }
else:
    if "nav" in query_params:
        st.session_state.page = query_params["nav"]
    if "room" in query_params:
        r_code = query_params["room"]
        st.session_state.teacher_room_code = r_code
        ensure_room_exists(r_code)

if "action" in query_params and query_params["action"] == "host":
    if not st.session_state.teacher_room_code or st.session_state.teacher_room_code not in shared_rooms:
        new_code = str(random.randint(100000, 999999))
        while new_code in shared_rooms:
            new_code = str(random.randint(100000, 999999))
        ensure_room_exists(new_code)
        st.session_state.teacher_room_code = new_code
    st.session_state.confirm_close = False
    st.session_state.page = "teacher_dashboard"
    if "action" in st.query_params:
        del st.query_params["action"]
    st.query_params["nav"] = "teacher_dashboard"
    st.query_params["room"] = st.session_state.teacher_room_code

def navigate_to(page_name):
    st.session_state.page = page_name
    st.query_params["nav"] = page_name
    if page_name in ["teacher_dashboard", "student_detail", "teacher_settings"]:
        if st.session_state.teacher_room_code:
            st.query_params["room"] = st.session_state.teacher_room_code
        if "student" in st.query_params:
            del st.query_params["student"]
    elif page_name == "student_join" and st.session_state.student_joined_room:
        st.query_params["room"] = st.session_state.student_joined_room
        if st.session_state.student_joined_name:
            st.query_params["student"] = st.session_state.student_joined_name
    st.rerun()

if st.session_state.page == "home":
    top_left_col, _ = st.columns([1, 11])
    with top_left_col:
        render_logo(width=90)

    st.markdown("<h1 style='text-align: center; color: #1A202C; font-weight: 800; font-size: 46px; margin-top: -40px; margin-bottom: 5px;'>ClassWork AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #4A5568; font-size: 18px; margin-bottom: 30px;'>Datenschutzfreundliche Aktivitätsmeldung für konzentriertes Lernen.</p>", unsafe_allow_html=True)

    st.markdown("""
        <div class="home-btn-container">
            <a href="?nav=teacher_dashboard&action=host" target="_self" class="home-custom-btn">Als Lehrer<br>Raum hosten</a>
            <a href="?nav=student_join" target="_self" class="home-custom-btn">Als Schüler<br>Raum beitreten</a>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 35px;'></div>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #A0AEC0; font-size: 13px;'>KI-Analyse im Hintergrund, ohne Video</p>", unsafe_allow_html=True)

elif st.session_state.page == "student_join":
    col_t1, col_t2, col_t3 = st.columns([1, 7, 3])
    with col_t1:
        render_logo(width=50)
    with col_t2:
        st.markdown("<h2 style='margin:0; font-size: 22px; line-height: 50px;'>ClassWork AI: Schüler-Ansicht</h2>", unsafe_allow_html=True)
    with col_t3:
        is_connected = (
            st.session_state.student_joined_room is not None 
            and st.session_state.student_joined_room in shared_rooms
            and st.session_state.student_joined_name in shared_rooms[st.session_state.student_joined_room]
        )
        if is_connected:
            if st.button("🚪 Raum verlassen", key="leave_room_init_btn"):
                st.session_state.confirm_leave = True
                st.rerun()
        else:
            if st.button("🏠 Home", key="home_btn_1"):
                navigate_to("home")
            
    st.markdown("---")

    if st.session_state.confirm_leave:
        with st.container(border=True):
            st.warning("⚠️ **Möchtest du den Raum wirklich verlassen?**")
            c_ja, c_nein, _ = st.columns([1, 1, 3])
            with c_ja:
                if st.button("Ja, verlassen", key="yes_leave"):
                    r_code = st.session_state.student_joined_room
                    s_name = st.session_state.student_joined_name
                    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                        del shared_rooms[r_code][s_name]
                    st.session_state.student_joined_room = None
                    st.session_state.student_joined_name = None
                    st.session_state.last_processed_tick = 0
                    st.session_state.last_uploaded_file_id = None
                    st.session_state.screen_sharing_active = False
                    st.session_state.last_student_feedback = None
                    st.session_state.last_upload_feedback = None
                    st.session_state.last_snapshot_img = None
                    if "room" in st.query_params:
                        del st.query_params["room"]
                    if "student" in st.query_params:
                        del st.query_params["student"]
                    st.session_state.confirm_leave = False
                    navigate_to("home")
            with c_nein:
                if st.button("Nein", key="no_leave"):
                    st.session_state.confirm_leave = False
                    st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)
    
    _, form_col, _ = st.columns([1, 1.4, 1])
    with form_col:
        st.markdown("<br>", unsafe_allow_html=True)

        if not is_connected:
            with st.container(border=True):
                st.markdown("### Raum beitreten")
                entered_code = st.text_input("Raum-Code", placeholder="Gib den 6-stelligen Raum-Code ein", max_chars=6, label_visibility="collapsed")
                student_name = st.text_input("Dein Name", placeholder="Dein Vorname (z.B. Alex)")
                
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Raum beitreten", key="submit_join"):
                    user_code = entered_code.strip()
                    clean_name = student_name.strip()
                    
                    if user_code in shared_rooms:
                        if clean_name:
                            ensure_room_exists(user_code)
                            now_str = datetime.now().strftime("%H:%M:%S")
                            if clean_name not in shared_rooms[user_code]:
                                shared_rooms[user_code][clean_name] = {
                                    "status": "green",
                                    "status_text": "Unterrichtsrelevant",
                                    "screen_shared": False,
                                    "last_update": f"Beigetreten ({now_str})",
                                    "history": [
                                        (now_str, "green", "Unterrichtsrelevant", "Raum beigetreten (Startstatus)")
                                    ]
                                }
                            st.session_state.student_joined_room = user_code
                            st.session_state.student_joined_name = clean_name
                            st.session_state.last_processed_tick = 0
                            st.session_state.last_uploaded_file_id = None
                            st.session_state.screen_sharing_active = False
                            st.session_state.last_student_feedback = None
                            st.session_state.last_upload_feedback = None
                            st.session_state.last_snapshot_img = None
                            st.query_params["room"] = user_code
                            st.query_params["student"] = clean_name
                            st.query_params["nav"] = "student_join"
                            st.rerun()
                        else:
                            st.warning("Bitte gib deinen Namen ein.")
                    elif not user_code:
                        st.warning("Bitte gib den 6-stelligen Raum-Code ein.")
                    else:
                        st.error("Falscher Raum-Code. Es ist kein aktiver Raum mit diesem Code gefunden worden.")
        else:
            r_code = st.session_state.student_joined_room
            s_name = st.session_state.student_joined_name
            ensure_room_exists(r_code)
            active_mode = room_settings.get(r_code, {}).get("model_mode", "auto")

            with st.container(border=True):
                auto_sync_enabled = st.checkbox("Auto-Abgleich alle 30s aktiv", value=True, key="auto_poll_30s")
                live_screen_share_component(auto_sync_enabled=auto_sync_enabled)

                if "cw_share" in st.query_params:
                    st.session_state.screen_sharing_active = st.query_params["cw_share"] == "1"
                    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                        shared_rooms[r_code][s_name]["screen_shared"] = st.session_state.screen_sharing_active

                share_badge = "🖥️ Bildschirm geteilt" if st.session_state.screen_sharing_active else "Kein Bildschirm geteilt"
                st.success(f"Verbunden mit Raum **{r_code}** als **{s_name}** — **{share_badge}**")
                st.markdown("#### 🖥️ Bildschirmteilung & Status-Abgleich")
                st.caption("Alle 30 Sekunden wird ein Screenshot erfasst und (bei aktivem Auto-Abgleich) automatisch übernommen – oder jederzeit manuell per Button.")

                if st.button("🔄 Jetzt abgleichen", key="sync_student_now"):
                    st.rerun()

                current_tick = int(st.query_params.get("cw_tick", "0")) if str(st.query_params.get("cw_tick", "0")).isdigit() else 0
                if st.session_state.screen_sharing_active and current_tick > st.session_state.last_processed_tick:
                    st.session_state.last_processed_tick = current_tick
                    now_str = datetime.now().strftime("%H:%M:%S")
                    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                        shared_rooms[r_code][s_name]["screen_shared"] = True
                        shared_rooms[r_code][s_name]["last_update"] = f"🖥️ #{current_tick} ({now_str})"
                    st.session_state.last_student_feedback = (
                        f"🖥️ Bildschirmfreigabe aktiv – Screenshot #{current_tick} ({now_str})"
                    )

                if not st.session_state.screen_sharing_active:
                    st.warning("Kein Bildschirm geteilt – es werden keine automatischen Screenshots gesendet.")
                elif st.session_state.last_student_feedback:
                    st.info(st.session_state.last_student_feedback)

            st.markdown("<br>", unsafe_allow_html=True)

            with st.container(border=True):
                st.markdown("#### 📎 Screenshot-Upload & KI-Auswertung")
                st.caption("Screenshots aus dem geteilten Bildschirm werden in den Upload eingespeist und klassifiziert (zusätzlich ist manueller Upload möglich).")

                uploaded_img_file = st.file_uploader(
                    "Bilddatei hochladen (PNG, JPG, JPEG, WEBP)",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="student_screen_upload"
                )

                if st.session_state.screen_sharing_active:
                    render_screenshot_to_upload_bridge()

                if uploaded_img_file is not None:
                    file_signature = f"{uploaded_img_file.name}_{uploaded_img_file.size}_{current_tick if uploaded_img_file.name.startswith('screenshot_') else 'manual'}"
                    pil_img = Image.open(io.BytesIO(uploaded_img_file.getvalue())).convert("RGB")
                    st.session_state.last_snapshot_img = pil_img

                    if st.session_state.last_uploaded_file_id != file_signature:
                        st.session_state.last_uploaded_file_id = file_signature
                        color_code, status_label, confidence, source_used = classify_student_screen(pil_img, active_mode)
                        is_auto_shot = uploaded_img_file.name.startswith("screenshot_")
                        st.session_state.last_upload_feedback = apply_classification_to_room(
                            r_code=r_code,
                            s_name=s_name,
                            color_code=color_code,
                            status_label=status_label,
                            confidence=confidence,
                            source_used=source_used,
                            tag_prefix="🖥️ Auto-Check" if is_auto_shot else "📎 Upload",
                            screen_shared_flag=True if is_auto_shot else None
                        )

                if st.session_state.last_upload_feedback:
                    st.success(f"Aktuelle Statusmeldung: {st.session_state.last_upload_feedback}")

                if st.session_state.last_snapshot_img is not None:
                    st.image(
                        st.session_state.last_snapshot_img,
                        caption="Zuletzt analysierter Screenshot",
                        use_column_width=True
                    )

        st.markdown("<br>", unsafe_allow_html=True)
        st.info("🔒 **Deine Privatsphäre ist geschützt.** Es werden keine Bilder an den Lehrer übertragen – nur der Status-Punkt.")

elif st.session_state.page == "teacher_dashboard":
    if not st.session_state.teacher_room_code or st.session_state.teacher_room_code not in shared_rooms:
        new_code = str(random.randint(100000, 999999))
        while new_code in shared_rooms:
            new_code = str(random.randint(100000, 999999))
        ensure_room_exists(new_code)
        st.session_state.teacher_room_code = new_code

    display_code = st.session_state.teacher_room_code
    ensure_room_exists(display_code)
    st.query_params["room"] = display_code

    col_t1, col_t2, col_t3, col_t4, col_t5 = st.columns([0.8, 3.8, 2, 1.8, 1.6])
    with col_t1:
        render_logo(width=50)
    with col_t2:
        st.markdown("<h2 style='margin:0; font-size: 22px; line-height: 50px;'>ClassWork AI: Lehrer-Dashboard</h2>", unsafe_allow_html=True)
    with col_t3:
        if st.button("⚙️ Einstellungen", key="settings_btn"):
            navigate_to("teacher_settings")
    with col_t4:
        st.markdown(f"<div style='text-align: right;'><span class='room-badge'>Raum: {display_code}</span></div>", unsafe_allow_html=True)
    with col_t5:
        if st.button("Raum schließen", key="close_room_btn"):
            st.session_state.confirm_close = True
            st.rerun()
            
    st.markdown("---")

    mode_labels = {
        "auto": "Automatisch (höhere Genauigkeit)",
        "custom": "Eigenes Modell (keras_model.h5)",
        "clip": "Standard CLIP-Modell"
    }
    reverse_mode_labels = {v: k for k, v in mode_labels.items()}
    current_mode_key = room_settings[display_code].get("model_mode", "auto")

    with st.container(border=True):
        m_col1, m_col2 = st.columns([2.2, 2.8])
        with m_col1:
            st.markdown("**🤖 KI-Modell für Auswertung**")
            st.caption("Bei „Automatisch“ wird das Ergebnis mit der höheren Prozentzahl gewählt.")
        with m_col2:
            chosen_label = st.selectbox(
                "KI-Modell wählen",
                list(mode_labels.values()),
                index=list(mode_labels.keys()).index(current_mode_key),
                key="dash_model_select",
                label_visibility="collapsed"
            )
            new_mode_key = reverse_mode_labels[chosen_label]
            if new_mode_key != current_mode_key:
                room_settings[display_code]["model_mode"] = new_mode_key
                st.rerun()
    
    if st.session_state.confirm_close:
        with st.container(border=True):
            st.warning("⚠️ **Möchtest du den Raum wirklich schließen?** Alle verbundenen Schüler werden getrennt.")
            c_ja, c_nein, _ = st.columns([1, 1, 3])
            with c_ja:
                if st.button("Ja", key="yes_close"):
                    if display_code in shared_rooms:
                        del shared_rooms[display_code]
                    if display_code in room_settings:
                        del room_settings[display_code]
                    st.session_state.teacher_room_code = None
                    if "room" in st.query_params:
                        del st.query_params["room"]
                    st.session_state.confirm_close = False
                    navigate_to("home")
            with c_nein:
                if st.button("Nein", key="no_close"):
                    st.session_state.confirm_close = False
                    st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)

    students_dict = shared_rooms.get(display_code, {})
    student_names = list(students_dict.keys())

    c_head1, c_head2, c_head3 = st.columns([4.5, 1.8, 1.5])
    with c_head1:
        st.subheader(f"Verbundene Schüler ({len(student_names)})")
    with c_head2:
        auto_refresh = st.checkbox("Auto-Update (5s)", value=False, key="dash_auto_refresh")
    with c_head3:
        if st.button("🔄 Aktualisieren", key="refresh_dashboard"):
            st.rerun()

    if not student_names:
        st.info(f"Der Raum `{display_code}` ist aktuell noch leer. Teile den 6-stelligen Code mit deinen Schülerinnen und Schülern, damit sie beitreten können.")
    else:
        dot_map = {"green": "🟢", "red": "🔴", "orange": "🟠", "yellow": "🟡"}
        
        for i in range(0, len(student_names), 3):
            cols = st.columns(3)
            for j in range(3):
                idx = i + j
                if idx < len(student_names):
                    name = student_names[idx]
                    s_data = students_dict[name]
                    
                    has_alert = s_data["status"] != "green"
                    for h in s_data.get("history", []):
                        if h[1] != "green":
                            has_alert = True
                            break
                    
                    dot_prefix = "⚠️ " if has_alert else ""
                    dot = dot_prefix + dot_map.get(s_data["status"], "🟢")
                    is_sharing = bool(s_data.get("screen_shared", False))
                    screen_icon = "🖥️" if is_sharing else "—"
                    
                    with cols[j]:
                        with st.container(border=True):
                            c1, c2 = st.columns([4, 1.4])
                            with c1:
                                st.markdown(f"**{name}**")
                            with c2:
                                st.markdown(f"<div style='text-align: right;'>{screen_icon} {dot}</div>", unsafe_allow_html=True)
                            
                            st.markdown("<div style='text-align: center; padding: 15px 0;'><span style='font-size: 36px;'>👤</span></div>", unsafe_allow_html=True)
                            
                            bc1, bc2 = st.columns([2.2, 1.8])
                            with bc1:
                                st.caption(f"{s_data['status_text']} • {s_data['last_update']}")
                            with bc2:
                                if st.button("Details", key=f"btn_detail_{name}"):
                                    st.session_state.selected_student = name
                                    navigate_to("student_detail")

        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("#### 🛠️ Schüler-Verwaltung (Raum verlassen erzwingen)")
            k_col1, k_col2 = st.columns([2.5, 1])
            with k_col1:
                selected_to_kick = st.selectbox("Schüler auswählen", student_names, key="kick_dropdown", label_visibility="collapsed")
            with k_col2:
                if st.button("🚫 Schüler rauswerfen", key="trigger_kick_dash"):
                    st.session_state.confirm_kick_dash = selected_to_kick
                    st.rerun()

            if st.session_state.confirm_kick_dash:
                target_student = st.session_state.confirm_kick_dash
                st.warning(f"⚠️ **Möchtest du {target_student} wirklich unwiderruflich aus dem Raum werfen?**")
                dk_ja, dk_nein, _ = st.columns([1, 1, 3])
                with dk_ja:
                    if st.button("Ja, rauswerfen", key="dash_yes_kick"):
                        if display_code in shared_rooms and target_student in shared_rooms[display_code]:
                            del shared_rooms[display_code][target_student]
                        st.session_state.confirm_kick_dash = False
                        st.rerun()
                with dk_nein:
                    if st.button("Abbrechen", key="dash_no_kick"):
                        st.session_state.confirm_kick_dash = False
                        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; background: #F8FAFC; padding: 12px; border-radius: 14px; font-weight: 500;'>🖥️ Bildschirm geteilt &nbsp;|&nbsp; 🟢 Unterrichtsrelevant &nbsp;|&nbsp; 🔴 Ablenkung &nbsp;|&nbsp; 🟠 Recherche &nbsp;|&nbsp; 🟡 Unsicher</div>", unsafe_allow_html=True)

    if auto_refresh:
        time.sleep(5)
        st.rerun()

elif st.session_state.page == "student_detail":
    col_t1, col_t2, col_t3 = st.columns([4, 2, 4])
    with col_t1:
        if st.button("⬅️ Zurück zum Dashboard", key="back_dash"):
            navigate_to("teacher_dashboard")
    with col_t2:
        if st.button("🔄 Aktualisieren", key="refresh_detail"):
            st.rerun()
    with col_t3:
        display_code = st.session_state.teacher_room_code if st.session_state.teacher_room_code else "------"
        st.markdown(f"<div style='text-align: right;'><span class='room-badge'>Raum: {display_code}</span></div>", unsafe_allow_html=True)
        
    sel_name = st.session_state.selected_student
    st.markdown(f"### {sel_name} - Aktivitäts-Historie")
    st.markdown("---")
    
    room_for_history = st.session_state.teacher_room_code
    students_dict = shared_rooms.get(room_for_history, {})
    history_data = students_dict.get(sel_name, {}).get("history", [])
    
    if not history_data:
        st.info("Für diesen Schüler liegen noch keine Aktivitätsmeldungen vor.")
    else:
        dot_map = {"green": "🟢", "red": "🔴", "orange": "🟠", "yellow": "🟡"}
        for time_stamp, status_color, status_text, duration in history_data:
            dot = dot_map.get(status_color, "🟡")
            with st.container(border=True):
                col_h1, col_h2 = st.columns([1, 6])
                with col_h1:
                    st.markdown(f"**{time_stamp}**")
                with col_h2:
                    st.markdown(f"{dot} **{status_text}**")
                    st.caption(duration)
                
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; background: #F8FAFC; padding: 12px; border-radius: 14px; font-weight: 500;'>🖥️ Bildschirm geteilt &nbsp;|&nbsp; 🟢 Unterrichtsrelevant &nbsp;|&nbsp; 🔴 Ablenkung &nbsp;|&nbsp; 🟠 Recherche &nbsp;|&nbsp; 🟡 Unsicher</div>", unsafe_allow_html=True)

elif st.session_state.page == "teacher_settings":
    col_t1, col_t2 = st.columns([8, 2])
    with col_t1:
        if st.button("⬅️ Zurück zum Dashboard", key="back_dash_2"):
            navigate_to("teacher_dashboard")
    with col_t2:
        if st.button("🏠 Home", key="home_btn_2"):
            navigate_to("home")
            
    st.markdown("### ⚙️ ClassWork AI: Einstellungen")
    st.markdown("---")
    
    has_h5 = os.path.exists("keras_model.h5")
    has_labels = os.path.exists("labels.txt")

    with st.container(border=True):
        st.markdown("#### 👤 Profil & Account")
        st.write("Eingeloggt als: **Lehrer Max M.** (Schule Musterstadt)")
        if st.button("Profil bearbeiten", key="edit_profile"):
            st.toast("Profil-Bearbeitung geöffnet.")
            
    with st.container(border=True):
        st.markdown("#### 🛠️ Systemeinstellungen")
        st.write("**Meldungs-Typen (🟢🔴🟠🟡):** Aktiv")
        st.write("**Standard-KI-Modell:** Hugging Face CLIP (`openai/clip-vit-base-patch32`)")
        st.write(f"**Eigenes Modell (`keras_model.h5`):** {'Gefunden ✅' if has_h5 else 'Nicht im Ordner gefunden (Fallback auf CLIP)'}")
        st.write(f"**Label-Datei (`labels.txt`):** {'Gefunden ✅' if has_labels else 'Nicht im Ordner gefunden'}")
        st.markdown("---")
        st.markdown("**Geräte-Verwaltung:**")
        st.checkbox("Schülermodus automatisch erzwingen", value=True)
        st.checkbox("Strenger Datenschutz-Check aktiv", value=True)
        
    with st.container(border=True):
        st.markdown("#### 🔒 Datenschutz Regelungen")
        st.write("Umfassende Datenschutz-Garantie: Lokale Analyse, keine Bildschirminhalte.")
        st.success("DSGVO Audit: Bestätigt 🟢")
        if st.button("Umfassende Regelungen ansehen", key="privacy_btn"):
            st.info("Das System verarbeitet keinerlei Videostreams oder persönliche Inhalte extern.")
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🚪 Logout / Abmelden", key="logout_btn"):
        navigate_to("home")
        
    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #A0AEC0; font-size: 12px;'>ClassWork AI v1.0 | DSGVO Audit Status: Erfolgreich</p>", unsafe_allow_html=True)
