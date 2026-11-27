import io
import wave
import numpy as np
import torch
import streamlit as st
from transformers import VitsModel, AutoTokenizer
from google import genai
from google.genai import types

st.set_page_config(
    page_title="Traductor Español → Mandinka",
    page_icon="🗣️",
    layout="centered",
)

st.markdown(
    """
    <style>
    div.stButton > button {
        min-height: 4.2rem;
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        border-radius: 14px !important;
    }
    textarea {
        font-size: 1.15rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "GEMINI_API_KEY" not in st.secrets:
    st.error("⚠️ Falta configurar GEMINI_API_KEY en Secrets de Streamlit.")
    st.stop()

if "texto_es" not in st.session_state:
    st.session_state.texto_es = ""
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "texto_mnk" not in st.session_state:
    st.session_state.texto_mnk = ""
if "texto_vuelta" not in st.session_state:
    st.session_state.texto_vuelta = ""


@st.cache_resource(show_spinner="⏳ Preparando voz en mandinka (solo tarda unos segundos la primera vez)...")
def cargar_voz():
    modelo = VitsModel.from_pretrained("facebook/mms-tts-mnk")
    lector = AutoTokenizer.from_pretrained("facebook/mms-tts-mnk")
    return modelo, lector


@st.cache_resource
def cargar_cliente(api_key):
    return genai.Client(api_key=api_key)


MODELOS_GEMINI = [
    ("gemini-4-hydrogen", "medium"),
    ("gemini-3.8-flash", "medium"),
    ("gemini-3.5-flash-lite", "minimal"),
]


def llamar_gemini(cliente, prompt):
    ultimo_error = ""
    for nombre_modelo, nivel in MODELOS_GEMINI:
        try:
            resp = cliente.models.generate_content(
                model=nombre_modelo,
                contents=prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level=nivel)
                ),
            )
            if resp.text:
                return resp.text.strip()
        except Exception as e:
            ultimo_error = str(e)
            continue
    raise RuntimeError(f"No se pudo completar la traducción: {ultimo_error}")


def traducir_a_mandinka(cliente, texto_es):
    instruccion = (
        "Eres un traductor experto de español (castellano) a mandinka "
        "(lengua mandinka hablada en Gambia, Senegal y Guinea-Bisáu; NO bambara ni n'ko). "
        "Antes de traducir, corrige mentalmente cualquier errata, falta de ortografía "
        "o frase confusa del texto original en español y simplifícala a un lenguaje claro, "
        "directo y sencillo (sin mostrar ese paso). "
        "Después traduce esa idea al mandinka cotidiano y natural usando únicamente el alfabeto latino estándar del mandinka. "
        "Devuelve SOLO la traducción final en mandinka, sin comillas, sin paréntesis "
        "y sin ninguna explicación adicional.\n\n"
        f"Texto original en español: {texto_es}"
    )
    return llamar_gemini(cliente, instruccion)


def traducir_de_vuelta_a_es(cliente, texto_mnk):
    instruccion = (
        "Traduce esta frase en mandinka (Gambia/Senegal) de vuelta al español (castellano) "
        "de la forma más literal y fiel posible a lo que realmente pone el texto en mandinka, "
        "sin adornar ni inventar nada que no esté ahí. "
        "Devuelve SOLO la frase en español.\n\n"
        f"Texto en mandinka: {texto_mnk}"
    )
    try:
        return llamar_gemini(cliente, instruccion)
    except Exception:
        return "No se pudo realizar la comprobación inversa en este momento."


def generar_wav_bytes(modelo, lector, texto_mnk):
    entradas = lector(texto_mnk, return_tensors="pt")
    with torch.no_grad():
        audio = modelo(**entradas).waveform
    audio_np = audio.squeeze().cpu().numpy()
    audio_int16 = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(modelo.config.sampling_rate))
        wf.writeframes(audio_int16.tobytes())
    return buffer.getvalue()


def limpiar_todo():
    st.session_state.texto_es = ""
    st.session_state.audio_bytes = None
    st.session_state.texto_mnk = ""
    st.session_state.texto_vuelta = ""


modelo_voz, lector_voz = cargar_voz()
cliente = cargar_cliente(st.secrets["GEMINI_API_KEY"])

st.markdown("## 🗣️ Castellano → Mandinka")
st.caption("Pega o escribe el texto en castellano y pulsa el botón grande para escucharlo en mandinka.")

st.text_area(
    "Texto en castellano",
    key="texto_es",
    height=130,
    placeholder="Escribe o pega aquí la frase en castellano...",
    label_visibility="collapsed",
)

pulsar_traducir = st.button("🔊  TRADUCIR Y ESCUCHAR", type="primary", width="stretch")

if pulsar_traducir:
    texto = st.session_state.texto_es.strip()
    if not texto:
        st.warning("✍️ Escribe o pega primero un texto en castellano.")
    else:
        with st.spinner("Traduciendo y preparando la voz..."):
            try:
                texto_mnk = traducir_a_mandinka(cliente, texto)
                st.session_state.texto_mnk = texto_mnk
                st.session_state.texto_vuelta = traducir_de_vuelta_a_es(cliente, texto_mnk)
                st.session_state.audio_bytes = generar_wav_bytes(
                    modelo_voz, lector_voz, texto_mnk
                )
            except Exception as e:
                st.error(f"Ha ocurrido un error: {e}")

if st.session_state.audio_bytes:
    st.audio(st.session_state.audio_bytes, format="audio/wav", autoplay=True)
    st.info("👆 Si en el móvil no suena solo, pulsa el botón ▶️ de arriba.")
    with st.expander("🔍 Comprobar qué ha traducido (español y mandinka)"):
        st.markdown("**Sentido aproximado al volver al castellano:**")
        st.write(st.session_state.texto_vuelta)
        st.markdown("**Texto generado en mandinka:**")
        st.write(st.session_state.texto_mnk)

st.button("🗑️  BORRAR", width="stretch", on_click=limpiar_todo)
