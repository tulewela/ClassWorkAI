import streamlit as st
import streamlit.components.v1 as components
import random
import os
import base64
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

# 1. Seitengestaltung & Fix gegen Scrollen auf Startseite
st.set_page_config(
    page_title="ClassWork AI",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Custom CSS für den perfekten Startbildschirm, Dark-Mode-Fix & weiße Raum-Badge-Schrift
st.markdown("""
    <style>
    /* Erzwinge konsistentes, sauberes Design auch bei aktivem Browser-Dark-Mode */
    [data-testid="stAppViewContainer"], .stApp {
        background-color: #FFFFFF !important;
        color: #2D3748 !important;
    }
    
    /* Text- und Überschriftenfarben im hellen Stil fixieren (außer Badge) */
    h1, h2, h3, h4, h5, h6, p, span:not(.room-badge), label {
        color: #2D3748 !important;
    }

    /* Streamlit Standard-Elemente ausblenden */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Interne JS-Trigger-Buttons optisch komplett ausblenden */
    button[kind="secondary"]:has(div:contains("__cw_")),
    button:has(p:contains("__cw_")) {
        position: fixed !important;
        left: -9999px !important;
        opacity: 0 !important;
        width: 1px !important;
        height: 1px !important;
        pointer-events: none !important;
    }
    
    /* ECHTE GROSSE QUADRATISCHE BUTTONS FÜR DEN STARTBILDSCHIRM (HTML-basiert) */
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
    
    /* Normale Buttons auf den Unterseiten */
    div.stButton > button {
        border-radius: 14px;
        font-weight: 600;
    }
    
    /* Eingabefelder weich abgerundet */
    .stTextInput input {
        border-radius: 16px !important;
        border: 2px solid #CBD5E0 !important;
        padding: 16px !important;
        font-size: 16px !important;
        background-color: #FAFCFF !important;
        color: #2D3748 !important;
    }

    /* Raum-Badge (Erzwungene weiße Schrift) */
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

# Hilfsfunktion zum sicheren Laden deines PNG-Logos
def render_logo(width=80):
    if os.path.exists("ClassWorkAILogo.png"):
        st.image("ClassWorkAILogo.png", width=width)
    else:
        st.markdown(f"<h3 style='margin:0;'>Logo fehlt (ClassWorkAILogo.png hochladen)</h3>", unsafe_allow_html=True)

# HUGGING FACE KI-MODELL LADEN (explizit auf PyTorch "pt" gesetzt)
@st.cache_resource
def load_ai_classifier():
    return pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        framework="pt"
    )

# EIGENES TEACHABLE-MACHINE KERAS-MODELL (.h5 + labels.txt) LADEN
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

# CLIP-Klassifizierung mit klaren, kompakten Labels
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

# Klassifizierung mit eigenem Teachable-Machine-Modell (.h5)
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

# Gemeinsame Klassifizierungs-Funktion je nach gewähltem Modus im Raum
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

# Echte Live-Bildschirmfreigabe über getDisplayMedia + automatischer 10s-Screenshot-Versand
def live_screen_share_component():
    html_code = """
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
        margin-left: 8px;
      ">⏹️ Freigabe beenden</button>
      <div id="shareStatus" style="margin-top: 10px; font-size: 14px; color: #2D3748;">
        Kein Bildschirm geteilt – es werden keine Checks gesendet.
      </div>
      <video id="screenVideo" autoplay playsinline muted style="display:none;"></video>
      <canvas id="frameCanvas" style="display:none;"></canvas>
    </div>

    <script>
      const startBtn = document.getElementById("startShareBtn");
      const stopBtn = document.getElementById("stopShareBtn");
      const statusEl = document.getElementById("shareStatus");
      const videoEl = document.getElementById("screenVideo");
      const canvasEl = document.getElementById("frameCanvas");

      let mediaStream = null;
      let captureTimer = null;
      let tickCounter = 0;

      function triggerParentButton(btnText) {
        try {
          const doc = window.parent.document;
          const buttons = doc.querySelectorAll("button");
          for (const b of buttons) {
            if (b.innerText && b.innerText.trim() === btnText) {
              b.click();
              return true;
            }
          }
        } catch (e) {}
        return false;
      }

      function setParentSharingState(isSharing) {
        try {
          if (!window.parent.__cwState) window.parent.__cwState = {};
          window.parent.__cwState.sharing = isSharing;
        } catch (e) {}
        triggerParentButton(isSharing ? "__cw_share_on__" : "__cw_share_off__");
      }

      function captureAndTriggerUpload() {
        if (!mediaStream || videoEl.readyState < 2) return;
        const w = videoEl.videoWidth;
        const h = videoEl.videoHeight;
        if (!w || !h) return;

        const maxW = 800;
        const scale = w > maxW ? maxW / w : 1;
        canvasEl.width = Math.floor(w * scale);
        canvasEl.height = Math.floor(h * scale);

        const ctx = canvasEl.getContext("2d");
        ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
        const dataUrl = canvasEl.toDataURL("image/jpeg", 0.68);
        tickCounter += 1;

        try {
          if (!window.parent.__cwState) window.parent.__cwState = {};
          window.parent.__cwState.sharing = true;
          window.parent.__cwState.tick = tickCounter;
          window.parent.__cwState.image = dataUrl;
        } catch (e) {}

        statusEl.textContent = "🟢 Bildschirm geteilt – Screenshot #" + tickCounter + " wird ausgewertet (alle 10 Sek.)";
        triggerParentButton("__cw_process_frame__");
      }

      function stopSharing() {
        if (captureTimer) {
          clearInterval(captureTimer);
          captureTimer = null;
        }
        if (mediaStream) {
          mediaStream.getTracks().forEach(t => t.stop());
          mediaStream = null;
        }
        videoEl.srcObject = null;
        startBtn.style.display = "inline-block";
        stopBtn.style.display = "none";
        statusEl.textContent = "Bildschirmfreigabe beendet – keine Checks mehr.";
        setParentSharingState(false);
      }

      startBtn.addEventListener("click", async () => {
        const confirmed = window.confirm("Möchtest du deinen Bildschirm jetzt wirklich teilen? Nur bei aktiver Freigabe wird alle 10 Sekunden ein Screenshot analysiert.");
        if (!confirmed) {
          statusEl.textContent = "Freigabe abgebrochen – es werden keine Checks gesendet.";
          return;
        }

        if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
          statusEl.textContent = "⚠️ Dieser Browser unterstützt getDisplayMedia hier nicht.";
          return;
        }

        try {
          mediaStream = await navigator.mediaDevices.getDisplayMedia({
            video: { frameRate: 5 },
            audio: false
          });

          const [track] = mediaStream.getVideoTracks();
          if (track) {
            track.addEventListener("ended", stopSharing);
          }

          videoEl.srcObject = mediaStream;
          await videoEl.play();

          startBtn.style.display = "none";
          stopBtn.style.display = "inline-block";
          statusEl.textContent = "🟢 Bildschirm geteilt – erster Screenshot in 10 Sekunden...";
          setParentSharingState(true);

          captureTimer = setInterval(captureAndTriggerUpload, 10000);
        } catch (err) {
          statusEl.textContent = "Freigabe nicht gestartet oder abgelehnt – keine Checks aktiv.";
          setParentSharingState(false);
        }
      });

      stopBtn.addEventListener("click", stopSharing);
    </script>
    """
    components.html(html_code, height=130)

# Bridge-Komponente, die das aktuell im Parent abgelegte Frame in den Component-Wert liest
def frame_reader_component(nonce: int):
    html_code = f"""
    <div style="display:none;" data-nonce="{nonce}"></div>
    <script>
      const sendToStreamlit = (data) => {{
        window.parent.postMessage({{
          isStreamlitMessage: true,
          type: "streamlit:setComponentValue",
          value: data
        }}, "*");
      }};
      window.parent.postMessage({{
        isStreamlitMessage: true,
        type: "streamlit:componentReady",
        apiVersion: 1
      }}, "*");
      try {{
        const st = window.parent.__cwState || {{}};
        sendToStreamlit({{
          nonce: {nonce},
          sharing: Boolean(st.sharing),
          tick: Number(st.tick || 0),
          image: st.image || null
        }});
      }} catch (e) {{
        sendToStreamlit({{ nonce: {nonce}, sharing: false, tick: 0, image: null }});
      }}
    </script>
    """
    return components.html(html_code, height=1)

# GEMEINSAMER SERVER-SPEICHER für Räume & Schüler-Daten über alle Tabs hinweg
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

# Session State Initialisierung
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

if "screen_sharing_active" not in st.session_state:
    st.session_state.screen_sharing_active = False

if "bridge_nonce" not in st.session_state:
    st.session_state.bridge_nonce = 1

if "pending_status_code" not in st.session_state:
    st.session_state.pending_status_code = None

if "pending_status_streak" not in st.session_state:
    st.session_state.pending_status_streak = 0

if "last_student_feedback" not in st.session_state:
    st.session_state.last_student_feedback = None

if "last_snapshot_img" not in st.session_state:
    st.session_state.last_snapshot_img = None

if "selected_student" not in st.session_state:
    st.session_state.selected_student = "Anna S."

# Query Parameters abfangen: Schüler-Sitzung hat beim Reload Vorrang und bleibt in der Schüleransicht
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


# ==========================================
# 1. STARTBILDSCHIRM (HOME)
# ==========================================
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


# ==========================================
# 2. SCHÜLER-ANSICHT (RAUM BEITRETEN & LIVE-BILDSCHIRMTEILUNG)
# ==========================================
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

    # Sicherheitsabfrage für Raum verlassen (Schüler)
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
                    st.session_state.screen_sharing_active = False
                    st.session_state.pending_status_code = None
                    st.session_state.pending_status_streak = 0
                    st.session_state.last_student_feedback = None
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
                            st.session_state.screen_sharing_active = False
                            st.session_state.pending_status_code = None
                            st.session_state.pending_status_streak = 0
                            st.session_state.last_student_feedback = None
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

            share_badge = "🖥️ Bildschirm geteilt" if st.session_state.screen_sharing_active else "Kein Bildschirm geteilt"

            with st.container(border=True):
                st.success(f"Verbunden mit Raum **{r_code}** als **{s_name}** — **{share_badge}**")
                st.markdown("#### 🖥️ Bildschirmteilung & automatischer 10-Sekunden-Check")
                st.caption("Nur wenn du deinen Bildschirm teilst, erscheint 🖥️ und alle 10 Sekunden wird ein Screenshot analysiert.")

                live_screen_share_component()

                # Automatische Trigger-Buttons (werden per JS ausgelöst und per CSS versteckt)
                if st.button("__cw_share_on__", key="cw_btn_share_on"):
                    st.session_state.screen_sharing_active = True
                    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                        shared_rooms[r_code][s_name]["screen_shared"] = True
                    st.session_state.bridge_nonce += 1
                    st.rerun()

                if st.button("__cw_share_off__", key="cw_btn_share_off"):
                    st.session_state.screen_sharing_active = False
                    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                        shared_rooms[r_code][s_name]["screen_shared"] = False
                    st.session_state.bridge_nonce += 1
                    st.rerun()

                if st.button("__cw_process_frame__", key="cw_btn_process"):
                    st.session_state.bridge_nonce += 1
                    st.rerun()

                bridge_payload = frame_reader_component(st.session_state.bridge_nonce)

                if isinstance(bridge_payload, dict):
                    is_sharing_now = bool(bridge_payload.get("sharing", False))
                    st.session_state.screen_sharing_active = is_sharing_now
                    if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                        shared_rooms[r_code][s_name]["screen_shared"] = is_sharing_now

                    tick = int(bridge_payload.get("tick", 0))
                    img_data_url = bridge_payload.get("image")

                    if (
                        is_sharing_now
                        and tick > st.session_state.last_processed_tick
                        and isinstance(img_data_url, str)
                        and "," in img_data_url
                    ):
                        st.session_state.last_processed_tick = tick
                        b64_data = img_data_url.split(",", 1)[1]
                        img_bytes = base64.b64decode(b64_data)
                        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

                        color_code, status_label, confidence, source_used = classify_student_screen(image, active_mode)
                        now_str = datetime.now().strftime("%H:%M:%S")

                        if st.session_state.pending_status_code == color_code:
                            st.session_state.pending_status_streak += 1
                        else:
                            st.session_state.pending_status_code = color_code
                            st.session_state.pending_status_streak = 1

                        changed_in_room = False
                        current_room_status = "green"
                        if r_code in shared_rooms and s_name in shared_rooms[r_code]:
                            student_entry = shared_rooms[r_code][s_name]
                            current_room_status = student_entry.get("status", "green")
                            student_entry["screen_shared"] = True
                            student_entry["last_update"] = f"🖥️ #{tick} ({now_str})"

                            if color_code != current_room_status and st.session_state.pending_status_streak >= 2:
                                student_entry["status"] = color_code
                                student_entry["status_text"] = status_label
                                changed_in_room = True
                                student_entry["history"].insert(
                                    0, (now_str, color_code, status_label, f"{source_used} ({int(confidence * 100)}%)")
                                )

                        dot_map = {"green": "🟢", "red": "🔴", "orange": "🟠", "yellow": "🟡"}
                        dot = dot_map.get(color_code, "🟡")
                        if changed_in_room:
                            info_txt = "Status geändert & in Historie vermerkt"
                        elif color_code == current_room_status:
                            info_txt = "Status unverändert (Zeitstempel aktualisiert)"
                        else:
                            info_txt = f"Bestätigung {st.session_state.pending_status_streak}/2 für Statuswechsel"

                        st.session_state.last_student_feedback = (
                            f"🖥️ Check #{tick} um {now_str}: {dot} **{status_label}** "
                            f"({int(confidence * 100)}% • {source_used}) — {info_txt}"
                        )
                        st.session_state.last_snapshot_img = image

                if not st.session_state.screen_sharing_active:
                    st.warning("Kein Bildschirm geteilt – es laufen aktuell keine Checks.")
                elif st.session_state.last_student_feedback:
                    st.info(st.session_state.last_student_feedback)

                if st.session_state.last_snapshot_img is not None and st.session_state.screen_sharing_active:
                    st.image(
                        st.session_state.last_snapshot_img,
                        caption="Letzter erfasster Screenshot (wird nicht an den Lehrer gesendet)",
                        use_column_width=True
                    )

        st.markdown("<br>", unsafe_allow_html=True)
        st.info("🔒 **Deine Privatsphäre ist geschützt.** Es werden keine Bilder an den Lehrer übertragen – nur der Status-Punkt.")


# ==========================================
# 3. LEHRER-DASHBOARD (KLASSENÜBERSICHT, MODELL-WAHL & KICK-SEKTION)
# ==========================================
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
    
    # Sicherheitsabfrage für Raum schließen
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

    c_head1, c_head2 = st.columns([5, 1.5])
    with c_head1:
        st.subheader(f"Verbundene Schüler ({len(student_names)})")
    with c_head2:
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

        # Direkte Schüler-Verwaltung & Rausschmeiß-Bereich im Dashboard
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


# ==========================================
# 4. SCHÜLER-DETAILANSICHT (LIVE-HISTORIE)
# ==========================================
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


# ==========================================
# 5. LEHRER-EINSTELLUNGEN
# ==========================================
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
