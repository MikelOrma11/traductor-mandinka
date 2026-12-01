import io
import re
import time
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
        min-height: 4rem;
        font-size: 1.2rem !important;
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

for clave, valor in {
    "texto_es": "",
    "audio_bytes": None,
    "texto_mnk": "",
    "texto_vuelta": "",
    "info_tiempo": "",
    "reproducir_auto": False,
    "aviso_idioma": "",
}.items():
    if clave not in st.session_state:
        st.session_state[clave] = valor


@st.cache_resource(show_spinner="⏳ Preparando voz en mandinka (solo la primera vez)...")
def cargar_voz():
    modelo = VitsModel.from_pretrained("facebook/mms-tts-mnk")
    lector = AutoTokenizer.from_pretrained("facebook/mms-tts-mnk")
    return modelo, lector


@st.cache_resource
def cargar_cliente(api_key):
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=12_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


MODELOS_GEMINI = [
    ("gemini-3.6-flash", "low"),
    ("gemini-3-flash-preview", "low"),
    ("gemini-4-hydrogen", "low"),
    ("gemini-3.8-flash", "low"),
]


def es_bambara(texto):
    t = texto.lower()
    if any(c in t for c in ("ɛ", "ɔ", "ɲ")):
        return True
    if re.search(r"\b(bɛ|tɛ|nka|walasa|fɛn|fɛniw|kɛ)\b", t):
        return True
    return False


def llamar_gemini(cliente, prompt):
    errores = {}
    modelos_a_probar = list(MODELOS_GEMINI)
    for intento in range(2):
        siguientes_503 = []
        for nombre_modelo, nivel in modelos_a_probar:
            try:
                resp = cliente.models.generate_content(
                    model=nombre_modelo,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_level=nivel)
                    ),
                )
                if resp.text:
                    return resp.text.strip(), nombre_modelo
            except Exception as e:
                msg = str(e)
                if "503" in msg or "UNAVAILABLE" in msg:
                    errores[nombre_modelo] = "503 saturado"
                    siguientes_503.append((nombre_modelo, nivel))
                elif "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    errores[nombre_modelo] = "429 límite cuota"
                else:
                    errores[nombre_modelo] = msg[:140]
        if not siguientes_503:
            break
        modelos_a_probar = siguientes_503
        if intento == 0:
            time.sleep(2)
    resumen = " | ".join(f"{k}: {v}" for k, v in errores.items())
    raise RuntimeError(resumen)


def traducir_a_mandinka(cliente, texto_es):
    instruccion = (
        "Eres un traductor experto de español (castellano) a MANDINKA DE SENEGAL "
        "(región de Casamance: Sédhiou, Ziguinchor, Kolda; código ISO mnk). "
        "REGLAS ESTRICTAS:\n"
        "1. Antes de traducir, corrige mentalmente erratas y simplifica a frases cortas y claras.\n"
        "2. Usa EXCLUSIVAMENTE mandinka de Senegal (Casamance) cotidiano y comprensible.\n"
        "3. NO inventes adaptaciones raras de palabras francesas o inglesas que no se entiendan "
        "(por ejemplo, nunca inventes cosas como 'kurisiyoŋo' para excursión). Cuando una palabra "
        "española no tenga traducción directa en mandinka, explícala con palabras mandinka reales "
        "y sencillas (ej. 'excursión' = viaje/paseo de la escuela; 'bañador/ropa de baño' = ropa para bañarse en el agua).\n"
        "4. Escribe siempre con la ortografía fonética del mandinka (solo a, e, i, o, u, ŋ, ñ; sin tildes francesas).\n"
        "5. PROHIBIDO usar bambara o jula: NUNCA uses las letras ɛ, ɔ, ɲ ni palabras como bɛ, tɛ, nka, walasa, fɛn, kɛ. "
        "En mandinka se dice 'be', 'te', 'bari', 'jankoo', 'feni', 'ke'.\n"
        "6. Devuelve SOLO la traducción en mandinka, sin comillas ni explicaciones.\n\n"
        f"Texto en español: {texto_es}"
    )
    texto_mnk, modelo_usado = llamar_gemini(cliente, instruccion)

    if es_bambara(texto_mnk):
        instruccion_correccion = (
            instruccion
            + "\n\nATENCIÓN: Tu intento anterior mezcló bambara (usó ɛ/ɔ/bɛ/nka). "
            "Reescríbelo OTRA VEZ únicamente en MANDINKA DE SENEGAL / CASAMANCE (be, te, bari, jankoo)."
        )
        texto_mnk, modelo_usado = llamar_gemini(cliente, instruccion_correccion)

    return texto_mnk, modelo_usado


def traducir_de_vuelta_a_es(cliente, texto_mnk):
    instruccion = (
        "Traduce esta frase en mandinka de Senegal/Gambia de vuelta al español (castellano) "
        "de la forma más literal y fiel posible a lo que pone el texto, sin inventar nada. "
        "Devuelve SOLO la frase en español.\n\n"
        f"Texto en mandinka: {texto_mnk}"
    )
    texto_es, modelo_usado = llamar_gemini(cliente, instruccion)
    return texto_es, modelo_usado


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
    st.session_state.info_tiempo = ""
    st.session_state.reproducir_auto = False
    st.session_state.aviso_idioma = ""


modelo_voz, lector_voz = cargar_voz()
cliente = cargar_cliente(st.secrets["GEMINI_API_KEY"])

st.markdown("## 🗣️ Castellano → Mandinka")
st.caption("Usa frases cortas (1 o 2 frases cada vez) para que traduzca mejor y hable más rápido.")

st.text_area(
    "Texto en castellano",
    key="texto_es",
    height=130,
    placeholder="Escribe o pega aquí 1 o 2 frases en castellano...",
    label_visibility="collapsed",
)

pulsar_traducir = st.button("🔊  TRADUCIR Y ESCUCHAR", type="primary", width="stretch")

if pulsar_traducir:
    texto = st.session_state.texto_es.strip()
    if not texto:
        st.warning("✍️ Escribe o pega primero un texto en castellano.")
    else:
        st.session_state.texto_vuelta = ""
        st.session_state.aviso_idioma = ""
        with st.spinner("Traduciendo y preparando la voz..."):
            try:
                t0 = time.time()
                texto_mnk, modelo_usado = traducir_a_mandinka(cliente, texto)
                t_trad = time.time() - t0

                if es_bambara(texto_mnk):
                    st.session_state.aviso_idioma = (
                        "⚠️ Se ha mezclado algo de bambara. Prueba a dividir el texto en frases más cortas."
                    )

                t1 = time.time()
                audio_wav = generar_wav_bytes(modelo_voz, lector_voz, texto_mnk)
                t_voz = time.time() - t1

                st.session_state.texto_mnk = texto_mnk
                st.session_state.audio_bytes = audio_wav
                st.session_state.reproducir_auto = True
                st.session_state.info_tiempo = (
                    f"⏱️ Traductor ({modelo_usado}): {t_trad:.1f} s | Voz: {t_voz:.1f} s | Total: {t_trad + t_voz:.1f} s"
                )
            except Exception as e:
                st.error(f"Ha ocurrido un error: {e}")
                if "503" in str(e):
                    st.info("💡 Los servidores de Google están saturados en este momento (error 503). Prueba de nuevo en unos segundos.")
                elif "429" in str(e):
                    st.info("💡 Se alcanzó el límite temporal o diario gratuito (20/día por modelo). Se reinicia a las 9:00 AM.")

if st.session_state.audio_bytes:
    if st.session_state.aviso_idioma:
        st.warning(st.session_state.aviso_idioma)

    st.audio(
        st.session_state.audio_bytes,
        format="audio/wav",
        autoplay=st.session_state.reproducir_auto,
    )
    st.session_state.reproducir_auto = False

    st.info("👆 Si en el móvil no suena solo, pulsa el botón ▶️ de arriba.")

    if st.session_state.info_tiempo:
        st.caption(st.session_state.info_tiempo)

    with st.expander("🔍 Comprobar qué ha traducido (para quien escribe)"):
        st.markdown("**Texto generado en mandinka:**")
        st.write(st.session_state.texto_mnk)

        if st.button("🔄 Comprobar sentido en castellano", width="stretch"):
            with st.spinner("Comprobando..."):
                try:
                    t0 = time.time()
                    vuelta, mod_vuelta = traducir_de_vuelta_a_es(
                        cliente, st.session_state.texto_mnk
                    )
                    t_comp = time.time() - t0
                    st.session_state.texto_vuelta = f"{vuelta}\n\n_({mod_vuelta}, {t_comp:.1f} s)_"
                except Exception as e:
                    st.error(f"No se pudo comprobar: {e}")

        if st.session_state.texto_vuelta:
            st.markdown("**Sentido aproximado al volver al castellano:**")
            st.write(st.session_state.texto_vuelta)

st.button("🗑️  BORRAR", width="stretch", on_click=limpiar_todo)
