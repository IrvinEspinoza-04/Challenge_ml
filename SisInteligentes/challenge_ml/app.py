from datetime import datetime
from pathlib import Path
from groq import Groq
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_mantenimiento.pkl"

ESTADOS = {
    0: "Operación Normal",
    1: "Mantenimiento Preventivo",
    2: "Fallo Crítico",
}

st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="🛠️",
    layout="wide",
)


@st.cache_resource
def cargar_modelo(ruta: Path):
    return joblib.load(ruta)


def obtener_modelo_groq(cliente: Groq) -> str:
    excluidos = ("whisper", "guard", "tts", "playai", "embed")
    modelos_activos = [
        m.id
        for m in cliente.models.list().data
        if not any(ex in m.id.lower() for ex in excluidos)
    ]
    if not modelos_activos:
        raise RuntimeError("No se encontraron modelos activos disponibles en Groq.")
    return next(
        (m for m in modelos_activos if "llama" in m.lower()),
        modelos_activos[0],
    )


def consultar_groq(
    estado: int,
    lecturas: dict[str, float],
    probabilidad_pct: float,
    maquina: str,
) -> tuple[str | None, str | None]:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        if not api_key or not str(api_key).strip():
            return None, "La clave GROQ_API_KEY está vacía en st.secrets."

        cliente = Groq(api_key=str(api_key).strip())
        modelo_id = obtener_modelo_groq(cliente)
        folio = f"OT-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        system_prompt = (
            "Eres el Jefe de Mantenimiento Industrial de una planta de manufactura "
            "automatizada. Respondes en español técnico, claro y directo."
        )

        if estado == 0:
            user_prompt = (
                f"Equipo: {maquina} | Estado predicho: 0 (Operación Normal) | "
                f"Confianza: {probabilidad_pct:.1f}%.\n"
                f"Lecturas: temperatura={lecturas['temperatura_c']} °C, "
                f"vibración={lecturas['vibracion_mms']} mm/s, "
                f"horas de operación={lecturas['horas_operacion']} hrs, "
                f"presión={lecturas['presion_psi']} PSI.\n"
                "Emite un dictamen breve de monitoreo preventivo confirmando estabilidad "
                "y qué parámetros vigilar en rondas rutinarias."
            )
        else:
            tipo_ot = "Mantenimiento Preventivo" if estado == 1 else "Fallo Crítico (Paro Inmediato)"
            user_prompt = (
                f"Folio sugerido: {folio} | Equipo: {maquina} | "
                f"Estado predicho: {estado} ({tipo_ot}) | "
                f"Confianza: {probabilidad_pct:.1f}%.\n"
                f"Lecturas: temperatura={lecturas['temperatura_c']} °C, "
                f"vibración={lecturas['vibracion_mms']} mm/s, "
                f"horas de operación={lecturas['horas_operacion']} hrs, "
                f"presión={lecturas['presion_psi']} PSI.\n"
                "Genera una Orden de Trabajo en Markdown que incluya exactamente:\n"
                "- **Folio**\n"
                "- **Diagnóstico**\n"
                "- **Acciones Técnicas** (exactamente 3 acciones numeradas y concretas)\n"
                "- **Equipo de Seguridad (EPP)** (y protocolo de bloqueo/paro si aplica)"
            )

        resp = cliente.chat.completions.create(
            model=modelo_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.25,
            max_tokens=800,
        )
        contenido = resp.choices[0].message.content
        if not contenido:
            return None, "Groq devolvió una respuesta vacía."
        return contenido, None
    except Exception as exc:
        return None, f"No se pudo generar la respuesta con Groq ({exc})."


def main() -> None:
    st.title("🛠️ Sistema Predictivo de Mantenimiento Industrial")
    st.caption("Telemetría de 4 sensores + Clasificación ML + Órdenes de Trabajo con Groq")

    if not MODEL_PATH.exists():
        st.error(f"No se encontró `{MODEL_PATH.name}`. Ejecuta primero `entrenar.py`.")
        return

    modelo = cargar_modelo(MODEL_PATH)

    with st.sidebar:
        st.header("Parámetros de Telemetría")
        maquina = st.text_input("Identificador de equipo", value="LINEA-01-BOMBA")
        temperatura = st.slider(
            "Temperatura (°C)", min_value=30.0, max_value=130.0, value=60.0, step=0.5
        )
        vibracion = st.slider(
            "Vibración (mm/s)", min_value=0.0, max_value=15.0, value=1.5, step=0.1
        )
        horas = st.number_input(
            "Horas de operación", min_value=0.0, max_value=50000.0, value=300.0, step=50.0
        )
        presion = st.slider(
            "Presión (PSI)", min_value=50.0, max_value=200.0, value=92.0, step=0.5
        )

    st.subheader("Lecturas Actuales de Sensores")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Temperatura", f"{temperatura} °C")
    col2.metric("Vibración", f"{vibracion} mm/s")
    col3.metric("Operación", f"{horas} hrs")
    col4.metric("Presión", f"{presion} PSI")

    entrada = pd.DataFrame(
        [{
            "temperatura_c": temperatura,
            "vibracion_mms": vibracion,
            "horas_operacion": horas,
            "presion_psi": presion,
        }]
    )

    pred_estado = int(modelo.predict(entrada)[0])
    clases = list(modelo.classes_)
    probs = modelo.predict_proba(entrada)[0]
    idx_clase = clases.index(pred_estado)
    prob_estado = float(probs[idx_clase]) * 100.0
    nombre_estado = ESTADOS.get(pred_estado, f"Estado {pred_estado}")

    st.subheader("Diagnóstico Predictivo")
    mensaje_estado = (
        f"**Estado {pred_estado}: {nombre_estado}** — "
        f"Probabilidad estimada: **{prob_estado:.1f}%**"
    )

    if pred_estado == 0:
        st.success(mensaje_estado)
    elif pred_estado == 1:
        st.warning(mensaje_estado)
    else:
        st.error(mensaje_estado)

    with st.expander("Ver distribución de probabilidades por clase"):
        st.json({
            f"{int(c)} - {ESTADOS.get(int(c), c)}": f"{float(p) * 100:.1f}%"
            for c, p in zip(clases, probs)
        })

    st.subheader("Dictamen / Orden de Trabajo (Groq AI)")
    lecturas = {
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion,
    }
    texto_groq, error_groq = consultar_groq(
        estado=pred_estado,
        lecturas=lecturas,
        probabilidad_pct=prob_estado,
        maquina=maquina,
    )

    if error_groq:
        st.info(
            "Diagnóstico ML disponible. No se generó respuesta de IA: "
            f"{error_groq}"
        )
    else:
        st.markdown(texto_groq)


if __name__ == "__main__":
    main()