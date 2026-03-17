"""
Ethio-Kignet Web App — Classifier + Knowledge Base + RAG
=========================================================
Upload audio to classify, explore Kignet theory, or ask questions via AI.

Launch: streamlit run app.py
"""

import json
import os
import tempfile
from dotenv import load_dotenv

load_dotenv()
import numpy as np
import torch
import torch.nn.functional as F
import plotly.graph_objects as go
from pathlib import Path
import streamlit as st
import librosa

# Import model and data utilities
from train import KignetClassifier, get_device
from prepare import (
    KignetDataset, NUM_CLASSES, CLASS_NAMES, N_MFCC,
    PROCESSED_DIR, get_metadata, SAMPLE_RATE, CLIP_DURATION,
    N_FFT, HOP_LENGTH, N_MELS, RAW_DIR
)

# ============================================================
# Page Config
# ============================================================

st.set_page_config(
    page_title="Ethio-Kignet ቅኝት Classifier",
    page_icon="🎵",
    layout="wide",
)

# ============================================================
# Custom CSS
# ============================================================

st.markdown("""
<style>
    .big-kignet {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin: 0;
        line-height: 1.2;
    }
    .big-amharic {
        font-size: 2rem;
        text-align: center;
        color: #888;
        margin: 0;
    }
    .big-meaning {
        font-size: 1.1rem;
        text-align: center;
        color: #aaa;
        font-style: italic;
    }
    .confidence-big {
        font-size: 1.8rem;
        font-weight: 700;
        text-align: center;
    }
    .scale-box {
        background: #1a1a2e;
        border-radius: 10px;
        padding: 12px 18px;
        margin: 6px 0;
        font-family: monospace;
        font-size: 1.1rem;
        letter-spacing: 2px;
    }
    .theory-card {
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    }
    .chat-user {
        background: rgba(78,205,196,0.15);
        border-radius: 12px;
        padding: 12px 16px;
        margin: 8px 0;
    }
    .chat-ai {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 12px 16px;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Kignet Info (enriched from video knowledge)
# ============================================================

KIGNET_INFO = {
    "Tizita": {
        "amharic": "ትዝታ",
        "meaning": "Nostalgia, longing",
        "color": "#FF6B6B",
        "bg_color": "rgba(255,107,107,0.15)",
        "emoji": "😢",
        "scales": {
            "Major": {"notes": "C D E G A", "degrees": "1 2 3 5 6", "mood": "warm, peaceful"},
            "Minor": {"notes": "C D Eb G Ab", "degrees": "1 2 b3 5 b6", "mood": "dark, solemn, stereotypically Ethiopian"},
        },
        "identify": "Pure pentatonic with little variation. Major uses static harmony with expressive melodies. Minor has wide major-3rd intervals appearing twice.",
        "related": "Major = Western major pentatonic. Minor is in a modal group with Bati Lydian and Ambassel Minor.",
    },
    "Bati": {
        "amharic": "ባቲ",
        "meaning": "Hope, devotion",
        "color": "#4ECDC4",
        "bg_color": "rgba(78,205,196,0.15)",
        "emoji": "🙏",
        "scales": {
            "Minor": {"notes": "C Eb F G Bb", "degrees": "1 b3 4 5 b7", "mood": "distinct Ethiopian feel"},
            "Major": {"notes": "C E F G B", "degrees": "1 3 4 5 7", "mood": "angular, bright, exotic"},
            "Lydian": {"notes": "C E F# G B", "degrees": "1 3 #4 5 7", "mood": "warm, bright, open"},
        },
        "identify": "Minor = Western minor pentatonic with Ethiopian ornamentation. Major has two wide major-3rd gaps, enforces the 'Third Way' of melodic development.",
        "related": "Minor = Western minor pentatonic. Modal group with Tizita Major, Ambassel Major.",
    },
    "Ambassel": {
        "amharic": "አምባሳል",
        "meaning": "Heroism, storytelling",
        "color": "#45B7D1",
        "bg_color": "rgba(69,183,209,0.15)",
        "emoji": "⚔️",
        "scales": {
            "Minor": {"notes": "C D F G Ab", "degrees": "1 2 4 5 b6", "mood": "open, melancholy, unresolved"},
            "Major": {"notes": "C D F G A", "degrees": "1 2 4 5 6", "mood": "rarely used"},
        },
        "identify": "No 3rd (thirdless). Focuses on tonic and 5th as chord tones. Skilled musicians navigate the missing 3rd.",
        "related": "Minor is in modal group with Tizita Minor and Bati Lydian.",
    },
    "Anchihoye": {
        "amharic": "አንቺሆዬ",
        "meaning": "Tension, dissonance",
        "color": "#F7DC6F",
        "bg_color": "rgba(247,220,111,0.15)",
        "emoji": "⚡",
        "scales": {
            "Traditional": {"notes": "C Db F Gb A", "degrees": "1 b2 4 b5 6", "mood": "tense, angular"},
            "Mode 1": {"notes": "C Db E Ab", "degrees": "1 b2 3 b6", "mood": "dissonant"},
            "Mode 2": {"notes": "C D# F# B", "degrees": "1 #2 #4 7", "mood": "augmented tension"},
        },
        "identify": "Two minor-2nd intervals and a tritone. Three wide intervals push melodies toward arpeggios. Most stereotypically Ethiopian after Tizita Minor. Non-diatonic.",
        "related": "Non-diatonic (requires harmonic minor/major). May associate with Yematibela Wef.",
    },
}

KIGNET_COLORS = [KIGNET_INFO[name]["color"] for name in CLASS_NAMES]

# ============================================================
# Load Knowledge Base
# ============================================================

@st.cache_data
def load_knowledge():
    """Load extracted video knowledge."""
    kb_path = Path(__file__).parent / "knowledge" / "kignet_knowledge.json"
    if kb_path.exists():
        with open(kb_path) as f:
            return json.load(f)
    return None


# ============================================================
# RAG Chatbot
# ============================================================

def build_rag_context():
    """Build context string from knowledge base for RAG."""
    kb = load_knowledge()
    if not kb:
        return ""

    parts = []

    # Theory
    theory = kb.get("kignet_theory", {})
    if isinstance(theory, dict):
        parts.append("=== KIGNET MUSIC THEORY ===")
        parts.append(json.dumps(theory.get("kignets", {}), indent=2, ensure_ascii=False))

        for section in ["general_theory", "cultural_context", "musician_tips"]:
            items = theory.get(section, [])
            if items:
                parts.append(f"\n=== {section.upper().replace('_', ' ')} ===")
                for item in items:
                    parts.append(f"- {item}")

    # Transcript excerpt (first 5000 chars)
    transcript = kb.get("transcript", "")
    if transcript:
        parts.append("\n=== VIDEO TRANSCRIPT (excerpt) ===")
        parts.append(transcript[:5000])

    return "\n".join(parts)


def ask_gemini(question, context, chat_history):
    """Ask Gemini a question with RAG context."""
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "⚠️ GEMINI_API_KEY not set. Please add it to your environment variables."
    client = genai.Client(api_key=api_key)

    # Build conversation
    history_text = ""
    for msg in chat_history[-6:]:  # last 6 messages for context
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    prompt = f"""You are an expert on Ethiopian music theory, specifically the Kignet (ቅኝት) modal scales.
Answer questions using the knowledge base below. Be specific with scale notes, intervals, and practical advice.
If asked about scales, always include the actual notes (e.g., C D E G A).
Keep answers concise but informative. Use Amharic terms where appropriate.

=== KNOWLEDGE BASE ===
{context}

=== CONVERSATION HISTORY ===
{history_text}

=== CURRENT QUESTION ===
{question}

Answer:"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
    )
    return response.text


# ============================================================
# Load Model & Data
# ============================================================

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = KignetClassifier()
    model_path = Path(__file__).parent / "best_model.pt"
    if model_path.exists():
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    model.eval()
    return model


@st.cache_data
def load_results():
    result_file = Path(__file__).parent / "last_result.json"
    if result_file.exists():
        with open(result_file) as f:
            return json.load(f)
    return None


@st.cache_data
def compute_predictions():
    model = load_model()
    val_ds = KignetDataset("val")
    all_preds, all_probs, all_labels = [], [], []
    with torch.no_grad():
        for i in range(len(val_ds)):
            x, y = val_ds[i]
            logits = model(x.unsqueeze(0))
            probs = F.softmax(logits, dim=1).squeeze().numpy()
            all_preds.append(logits.argmax(1).item())
            all_probs.append(probs)
            all_labels.append(y.item())
    return np.array(all_preds), np.array(all_probs), np.array(all_labels)


# ============================================================
# Audio → Prediction
# ============================================================

def extract_mfcc_clips(audio_path):
    # First check native sr to avoid division-by-zero in resample
    y_raw, sr_native = librosa.load(audio_path, sr=None)
    if sr_native == 0 or len(y_raw) == 0:
        raise ValueError(
            f"Cannot read audio file (sr={sr_native}, samples={len(y_raw)}). "
            "The file may be corrupted or in an unsupported format."
        )
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    clip_samples = int(CLIP_DURATION * sr)
    duration = len(y) / sr

    if len(y) < clip_samples:
        y = np.pad(y, (0, clip_samples - len(y)), mode='constant')

    clips = []
    for start in range(0, len(y) - clip_samples + 1, clip_samples):
        segment = y[start:start + clip_samples]
        mfcc = librosa.feature.mfcc(
            y=segment, sr=sr,
            n_mfcc=N_MFCC, n_fft=N_FFT,
            hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        clips.append((mfcc, start / sr))

    if not clips:
        mfcc = librosa.feature.mfcc(
            y=y[:clip_samples], sr=sr,
            n_mfcc=N_MFCC, n_fft=N_FFT,
            hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        clips.append((mfcc, 0.0))

    return clips, duration, y, sr


def classify_clip(model, mfcc):
    mean = mfcc.mean()
    std = mfcc.std() + 1e-8
    mfcc_norm = (mfcc - mean) / std
    x = torch.from_numpy(mfcc_norm).float().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).squeeze().numpy()
    return int(probs.argmax()), probs


def classify_full_audio(audio_path):
    model = load_model()
    clips, duration, y, sr = extract_mfcc_clips(audio_path)
    results = []
    for mfcc, start_sec in clips:
        pred, probs = classify_clip(model, mfcc)
        results.append({
            "start": start_sec,
            "end": min(start_sec + CLIP_DURATION, duration),
            "pred": pred, "pred_name": CLASS_NAMES[pred],
            "probs": probs, "mfcc": mfcc,
        })
    avg_probs = np.mean([r["probs"] for r in results], axis=0)
    overall_pred = int(avg_probs.argmax())
    return {
        "clips": results, "overall_pred": overall_pred,
        "overall_name": CLASS_NAMES[overall_pred],
        "overall_probs": avg_probs, "duration": duration,
        "waveform": y, "sr": sr,
    }


def get_library_songs():
    songs = {}
    for kignet in CLASS_NAMES:
        kignet_dir = RAW_DIR / kignet
        if kignet_dir.exists():
            files = sorted(
                list(kignet_dir.glob("*.mp3")) + list(kignet_dir.glob("*.wav")) +
                list(kignet_dir.glob("*.flac")) + list(kignet_dir.glob("*.ogg"))
            )
            songs[kignet] = files
    return songs


# ============================================================
# Display Helpers
# ============================================================

def show_result_card(pred_name, probs):
    info = KIGNET_INFO[pred_name]
    confidence = float(probs.max()) * 100
    st.markdown(
        f'<div style="background:{info["bg_color"]}; border-left: 4px solid {info["color"]}; '
        f'border-radius: 12px; padding: 24px; margin: 8px 0;">'
        f'<p class="big-kignet" style="color:{info["color"]}">{info["emoji"]} {pred_name}</p>'
        f'<p class="big-amharic">{info["amharic"]}</p>'
        f'<p class="big-meaning">{info["meaning"]}</p>'
        f'<p class="confidence-big" style="color:{info["color"]}">{confidence:.1f}% confident</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def show_probability_bars(probs):
    for i, name in enumerate(CLASS_NAMES):
        pct = float(probs[i]) * 100
        info = KIGNET_INFO[name]
        st.progress(float(probs[i]), text=f"{info['emoji']} {name} ({info['amharic']}): {pct:.1f}%")


def show_timeline(clips, duration):
    fig = go.Figure()
    for r in clips:
        info = KIGNET_INFO[r["pred_name"]]
        fig.add_trace(go.Bar(
            x=[r["end"] - r["start"]], y=["Kignet"], base=[r["start"]],
            orientation='h', marker_color=info["color"],
            name=r["pred_name"],
            text=f'{r["pred_name"]} ({info["amharic"]})',
            textposition='inside',
            hovertemplate=(
                f'{r["pred_name"]} ({info["amharic"]})<br>'
                f'{r["start"]:.1f}s – {r["end"]:.1f}s<br>'
                f'Confidence: {float(r["probs"].max())*100:.1f}%<extra></extra>'
            ),
            showlegend=False,
        ))
    fig.update_layout(
        barmode='stack', xaxis_title="Time (seconds)",
        template="plotly_dark", height=120,
        margin=dict(t=10, b=40, l=10, r=10),
        yaxis=dict(visible=False), xaxis=dict(range=[0, duration]),
    )
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# Header
# ============================================================

st.markdown(
    '<h1 style="text-align:center">🎵 Ethio-Kignet ቅኝት Classifier</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p style="text-align:center; color:#888; margin-top:-10px">'
    'Classify Ethiopian music · Explore Kignet theory · Ask the AI</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ============================================================
# Tabs
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎤 Classify Music",
    "📚 Song Library",
    "🎶 Learn Kignets",
    "💬 Ask About Kignets",
    "📊 Model Dashboard",
])

# ============================================================
# TAB 1: Classify Music
# ============================================================

with tab1:
    st.subheader("Upload an audio file to identify its Kignet")

    uploaded_file = st.file_uploader(
        "Drop an Ethiopian music file here",
        type=["mp3", "wav", "ogg", "flac", "m4a"],
        help="Supports MP3, WAV, OGG, FLAC, M4A formats",
    )

    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        try:
            st.audio(uploaded_file, format=f"audio/{suffix.lstrip('.')}")
            with st.spinner("Analyzing audio..."):
                try:
                    result = classify_full_audio(tmp_path)
                except ValueError as e:
                    st.error(str(e))
                    os.unlink(tmp_path)
                    st.stop()

            col1, col2 = st.columns([1, 1])
            with col1:
                show_result_card(result["overall_name"], result["overall_probs"])
            with col2:
                st.markdown("**Confidence breakdown:**")
                show_probability_bars(result["overall_probs"])
                st.markdown(f"**Duration:** {result['duration']:.1f}s "
                           f"({len(result['clips'])} clips analyzed)")

            # Show scale info for the detected Kignet
            detected = result["overall_name"]
            info = KIGNET_INFO[detected]
            st.markdown("---")
            st.markdown(f"### About {detected} ({info['amharic']})")
            for var_name, var_data in info["scales"].items():
                st.markdown(
                    f'<div class="scale-box">'
                    f'<b>{detected} {var_name}:</b> {var_data["notes"]} '
                    f'<span style="color:#888">({var_data["degrees"]})</span> — '
                    f'<i>{var_data["mood"]}</i></div>',
                    unsafe_allow_html=True,
                )
            st.markdown(f"**How to identify:** {info['identify']}")

            if len(result["clips"]) > 1:
                st.markdown("---")
                st.subheader("Kignet Timeline")
                show_timeline(result["clips"], result["duration"])

                with st.expander("See per-clip details"):
                    for r in result["clips"]:
                        ci = KIGNET_INFO[r["pred_name"]]
                        conf = float(r["probs"].max()) * 100
                        st.markdown(
                            f'<span style="background:{ci["bg_color"]}; color:{ci["color"]}; '
                            f'padding:4px 12px; border-radius:8px; font-weight:600;">'
                            f'{r["start"]:.1f}s–{r["end"]:.1f}s: {ci["emoji"]} {r["pred_name"]} '
                            f'({ci["amharic"]}) — {conf:.0f}%</span>',
                            unsafe_allow_html=True,
                        )
        finally:
            os.unlink(tmp_path)
    else:
        st.markdown("#### Or try a song from the library →")
        cols = st.columns(4)
        for i, name in enumerate(CLASS_NAMES):
            info = KIGNET_INFO[name]
            with cols[i]:
                first_scale = list(info["scales"].values())[0]
                st.markdown(
                    f'<div style="background:{info["bg_color"]}; border-radius:12px; '
                    f'padding:20px; text-align:center; border: 1px solid {info["color"]}30">'
                    f'<div style="font-size:2rem">{info["emoji"]}</div>'
                    f'<div style="font-size:1.2rem; font-weight:700; color:{info["color"]}">{name}</div>'
                    f'<div style="color:#888">{info["amharic"]}</div>'
                    f'<div style="font-size:0.85rem; color:#aaa; margin-top:4px">{info["meaning"]}</div>'
                    f'<div class="scale-box" style="font-size:0.8rem; margin-top:8px">{first_scale["notes"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# ============================================================
# TAB 2: Song Library
# ============================================================

with tab2:
    st.subheader("Test with songs from the training library")
    st.markdown("Pick a real song and see how the model classifies it:")

    library = get_library_songs()

    if any(len(files) > 0 for files in library.values()):
        col1, col2 = st.columns([1, 3])

        with col1:
            selected_kignet = st.radio(
                "Browse by Kignet:",
                CLASS_NAMES,
                format_func=lambda n: f"{KIGNET_INFO[n]['emoji']} {n} ({KIGNET_INFO[n]['amharic']})"
            )

        with col2:
            songs = library.get(selected_kignet, [])
            if songs:
                song_names = [f.stem for f in songs]
                selected_song_idx = st.selectbox(
                    f"Songs in {selected_kignet}:",
                    range(len(songs)),
                    format_func=lambda i: song_names[i],
                )
                song_path = songs[selected_song_idx]
                st.audio(str(song_path))

                if st.button("🔍 Classify this song", type="primary", use_container_width=True):
                    with st.spinner("Analyzing..."):
                        result = classify_full_audio(str(song_path))

                    is_correct = result["overall_name"] == selected_kignet
                    verdict = "✅ Correct!" if is_correct else f"❌ Model says {result['overall_name']}, actual is {selected_kignet}"
                    st.markdown(f"### {verdict}")

                    col_a, col_b = st.columns([1, 1])
                    with col_a:
                        show_result_card(result["overall_name"], result["overall_probs"])
                    with col_b:
                        st.markdown("**Confidence:**")
                        show_probability_bars(result["overall_probs"])
                        st.markdown(f"**Clips analyzed:** {len(result['clips'])}")
                        st.markdown(f"**Duration:** {result['duration']:.1f}s")

                    if len(result["clips"]) > 1:
                        st.markdown("---")
                        st.markdown("**Kignet Timeline:**")
                        show_timeline(result["clips"], result["duration"])
            else:
                st.info(f"No songs found for {selected_kignet}")
    else:
        st.warning("No audio files found in `data/raw/`. Add MP3/WAV files to test.")


# ============================================================
# TAB 3: Learn Kignets (Enriched with video knowledge)
# ============================================================

with tab3:
    st.subheader("The Ethiopian Kignet System (ቅኝቶች)")
    st.markdown("""
    Ethiopian music uses **pentatonic modal scales** called **Kignets** (ቅኝቶች).
    Each Kignet family (ቅኝት) has **major and minor variants** — not just four scales, but a rich system.
    """)

    # Additional scales from video
    extra_scales = {
        "Yematibela Wef": {
            "color": "#9B59B6",
            "bg_color": "rgba(155,89,182,0.15)",
            "emoji": "🌊",
            "amharic": "የማትበላ ወፍ",
            "meaning": "The bird that doesn't eat",
            "notes": "C D F G Bb",
            "degrees": "1 2 4 5 b7",
            "mood": "laid-back, fun, energetic",
            "identify": "No third. Movements from b7 or M2 back to root. A mode of the major pentatonic.",
        },
        "Shegaye": {
            "color": "#E67E22",
            "bg_color": "rgba(230,126,34,0.15)",
            "emoji": "🔮",
            "amharic": "ሸጋዬ",
            "meaning": "My beautiful one",
            "notes": "C Eb F Ab Bb",
            "degrees": "1 b3 4 b6 b7",
            "mood": "challenging, no fifth",
            "identify": "Conspicuously lacks a fifth. Very rarely used — no confirmed songs found.",
        },
    }

    # Main 4 Kignets with full scale details
    for name in CLASS_NAMES:
        info = KIGNET_INFO[name]
        st.markdown(
            f'<div class="theory-card" style="background:{info["bg_color"]}; '
            f'border-left:4px solid {info["color"]};">'
            f'<h3 style="margin:0; color:{info["color"]}">{info["emoji"]} {name} ({info["amharic"]})</h3>'
            f'<p style="color:#aaa; font-style:italic">{info["meaning"]}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Scale variants
        for var_name, var_data in info["scales"].items():
            st.markdown(
                f'<div class="scale-box">'
                f'<b>{name} {var_name}:</b> &nbsp; '
                f'<span style="color:{info["color"]}; font-size:1.2rem">{var_data["notes"]}</span>'
                f'&nbsp; <span style="color:#888">({var_data["degrees"]})</span>'
                f'&nbsp; — <i style="color:#aaa">{var_data["mood"]}</i>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown(f"**How to identify by ear:** {info['identify']}")
        st.markdown(f"**Related scales:** {info['related']}")
        st.markdown("")

    # Extra scales from video
    st.markdown("---")
    st.subheader("Additional Scales (from the modal system)")

    for name, data in extra_scales.items():
        st.markdown(
            f'<div class="theory-card" style="background:{data["bg_color"]}; '
            f'border-left:4px solid {data["color"]};">'
            f'<h3 style="margin:0; color:{data["color"]}">{data["emoji"]} {name} ({data["amharic"]})</h3>'
            f'<p style="color:#aaa; font-style:italic">{data["meaning"]}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="scale-box">'
            f'<span style="color:{data["color"]}; font-size:1.2rem">{data["notes"]}</span>'
            f'&nbsp; <span style="color:#888">({data["degrees"]})</span>'
            f'&nbsp; — <i style="color:#aaa">{data["mood"]}</i>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**Identify:** {data['identify']}")
        st.markdown("")

    # Modal relationships
    st.markdown("---")
    st.subheader("Modal Relationships")
    st.markdown("""
    The Kignets are related through **modes** — the same set of notes, but starting from a different root:

    | Modal Group | Scales (same notes, different root) |
    |---|---|
    | **Group 1** (Major Pentatonic) | Tizita Major · Bati Minor · Ambassel Major · Yematibela Wef · Shegaye |
    | **Group 2** | Tizita Minor · Bati Lydian · Ambassel Minor |
    | **Group 3** (Non-diatonic) | Anchihoye and its modes |

    This means if you learn **Tizita Major** (C D E G A), you already know **Bati Minor** (start from A: A C D E G).
    """)

    # General theory
    kb = load_knowledge()
    if kb:
        theory = kb.get("kignet_theory", {})

        with st.expander("🎓 General Music Theory Concepts"):
            for item in theory.get("general_theory", []):
                st.markdown(f"- {item}")

        with st.expander("🌍 Cultural Context — Ethio-jazz"):
            for item in theory.get("cultural_context", []):
                st.markdown(f"- {item}")

        with st.expander("🎸 Tips for Musicians"):
            for item in theory.get("musician_tips", []):
                st.markdown(f"- {item}")


# ============================================================
# TAB 4: Ask About Kignets (RAG Chatbot)
# ============================================================

with tab4:
    st.subheader("💬 Ask anything about Ethiopian Kignets")
    st.markdown("Powered by Gemini AI + knowledge extracted from video lectures on Ethiopian music theory.")

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Example questions
    if not st.session_state.chat_history:
        st.markdown("**Try asking:**")
        example_cols = st.columns(3)
        examples = [
            "What notes are in the Tizita Minor scale?",
            "How is Bati different from Ambassel?",
            "Who is Mulatu Astatke and why is he important?",
        ]
        for i, ex in enumerate(examples):
            with example_cols[i]:
                if st.button(ex, key=f"ex_{i}", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": ex})
                    st.rerun()

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-user">🧑 <b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-ai">🎵 <b>Kignet AI:</b>\n\n{msg["content"]}</div>', unsafe_allow_html=True)

    # Process pending question (from example buttons)
    if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
        last_q = st.session_state.chat_history[-1]["content"]
        with st.spinner("Thinking..."):
            try:
                context = build_rag_context()
                answer = ask_gemini(last_q, context, st.session_state.chat_history[:-1])
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")
                st.session_state.chat_history.pop()  # Remove failed question

    # Chat input
    user_input = st.chat_input("Ask about Kignets, scales, Ethiopian music theory...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Thinking..."):
            try:
                context = build_rag_context()
                answer = ask_gemini(user_input, context, st.session_state.chat_history[:-1])
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")
                st.session_state.chat_history.pop()

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()


# ============================================================
# TAB 5: Model Dashboard
# ============================================================

with tab5:
    results = load_results()
    meta = get_metadata()

    if results:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Val Accuracy", f"{results['val_accuracy']*100:.2f}%")
        with col2:
            st.metric("Model Params", f"{results['model_params']:,}")
        with col3:
            st.metric("Epochs", results['epochs'])
        with col4:
            st.metric("Training Time", f"{results['training_time_seconds']:.0f}s")

        st.markdown("---")
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader("Per-Class Accuracy")
            names = list(results['per_class'].keys())
            accs = [v * 100 for v in results['per_class'].values()]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=names, y=accs, marker_color=KIGNET_COLORS,
                text=[f"{a:.1f}%" for a in accs], textposition='outside',
            ))
            fig.update_layout(
                yaxis_title="Accuracy (%)", yaxis_range=[0, 105],
                template="plotly_dark", height=400, margin=dict(t=20, b=40),
            )
            fig.add_hline(y=95, line_dash="dash", line_color="gray",
                         annotation_text="EMIR Benchmark (95%)",
                         annotation_position="top left")
            st.plotly_chart(fig, use_container_width=True)

        with col_right:
            st.subheader("Dataset")
            st.markdown(f"""
            | Stat | Value |
            |------|-------|
            | Total samples | **{meta['total_samples']:,}** |
            | Training | **{meta['train_samples']:,}** |
            | Validation | **{meta['val_samples']:,}** |
            | Features | **{N_MFCC} MFCCs x {meta['feature_shape'][1]} steps** |
            | Clip duration | **{CLIP_DURATION}s** |
            """)

        st.subheader("Confusion Matrix")
        preds, probs, labels = compute_predictions()
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        for true, pred in zip(labels, preds):
            cm[true][pred] += 1
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm, x=CLASS_NAMES, y=CLASS_NAMES,
            colorscale="Teal", text=cm, texttemplate="%{text}",
            textfont=dict(size=16),
        ))
        fig_cm.update_layout(
            xaxis_title="Predicted", yaxis_title="True Label",
            template="plotly_dark", height=450,
            yaxis=dict(autorange="reversed"), margin=dict(t=20),
        )
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.warning("No results. Run `python train.py` first.")


# Footer
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#666; font-size:0.85rem">'
    'Ethio-Kignet · Ethiopian Musical Scale Classifier · 97.2% Accuracy · '
    'Knowledge from <a href="https://www.youtube.com/watch?v=x-_R9sycN7w" style="color:#888">Ethiopian Pentatonic Scales</a>'
    '</p>',
    unsafe_allow_html=True,
)
