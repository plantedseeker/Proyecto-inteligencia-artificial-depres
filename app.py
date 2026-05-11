import gradio as gr
import torch
import torch.nn.functional as F
import pandas as pd
import plotly.express as px

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from langdetect import detect
from pathlib import Path
from datetime import datetime

import re
import html

# =====================================================
# CONFIGURACIÓN
# =====================================================
BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"

# =====================================================
# CARGA DEL MODELO
# =====================================================
print("🚀 Cargando modelo...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
)

model.eval()

print("✅ Modelo cargado correctamente")

# =====================================================
# HISTORIAL
# =====================================================
history = []

# =====================================================
# PALABRAS DE RIESGO
# =====================================================
risk_patterns = [
    r"don't want to live",
    r"kill myself",
    r"suicide",
    r"i hate my life",
    r"end everything",
    r"no reason to live",
    r"i am done"
]

# =====================================================
# DETECTOR DE RIESGO
# =====================================================
def detect_risk(text):

    text = text.lower()

    # Riesgo alto
    for pattern in risk_patterns:

        if re.search(pattern, text):
            return "🔴 Riesgo emocional ALTO"

    # Riesgo medio
    negative_words = [
        "sad",
        "depressed",
        "alone",
        "empty",
        "tired",
        "hopeless"
    ]

    score = sum(word in text for word in negative_words)

    if score >= 3:
        return "🟠 Riesgo emocional MEDIO"

    return "🟢 Riesgo emocional BAJO"

# =====================================================
# RESALTADO DE PALABRAS
# =====================================================
def highlight_words(text):

    positive_words = [
        "happy",
        "love",
        "great",
        "amazing",
        "good",
        "wonderful",
        "hope"
    ]

    negative_words = [
        "sad",
        "depressed",
        "hate",
        "empty",
        "tired",
        "terrible",
        "awful"
    ]

    words = text.split()

    highlighted = []

    for word in words:

        clean = word.lower().strip(".,!?")

        # POSITIVO
        if clean in positive_words:

            highlighted.append(
                f"""
                <span style="
                    background:#22c55e;
                    padding:4px;
                    border-radius:5px;
                    color:white;
                ">
                    {html.escape(word)}
                </span>
                """
            )

        # NEGATIVO
        elif clean in negative_words:

            highlighted.append(
                f"""
                <span style="
                    background:#ef4444;
                    padding:4px;
                    border-radius:5px;
                    color:white;
                ">
                    {html.escape(word)}
                </span>
                """
            )

        else:
            highlighted.append(html.escape(word))

    return " ".join(highlighted)

# =====================================================
# FUNCIÓN PRINCIPAL
# =====================================================
def analyze_text(text):

    # Validación
    if not text.strip():

        return (
            """
            <div style='
                background:#111827;
                padding:20px;
                border-radius:15px;
                color:white;
            '>
                ⚠️ Ingresa un texto válido
            </div>
            """,
            None,
            pd.DataFrame()
        )

    # Detectar idioma
    try:
        detected_lang = detect(text)
    except:
        detected_lang = "desconocido"

    # =================================================
    # TOKENIZACIÓN
    # =================================================
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    # =================================================
    # INFERENCIA
    # =================================================
    with torch.no_grad():

        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)

    negative = probs[0][0].item()
    neutral = probs[0][1].item()
    positive = probs[0][2].item()

    prediction = torch.argmax(probs).item()

    labels = {
        0: "🔴 Negativo",
        1: "🟡 Neutral",
        2: "🟢 Positivo"
    }

    label = labels[prediction]

    confidence = probs[0][prediction].item()

    # =================================================
    # DETECTOR DE RIESGO
    # =================================================
    risk = detect_risk(text)

    # =================================================
    # TEXTO RESALTADO
    # =================================================
    highlighted_text = highlight_words(text)

    # =================================================
    # GUARDAR HISTORIAL
    # =================================================
    history.append({
        "Fecha": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "Texto": text,
        "Resultado": label,
        "Confianza": round(confidence * 100, 2)
    })

    # =================================================
    # DASHBOARD
    # =================================================
    df = pd.DataFrame({

        "Sentimiento": [
            "Negativo",
            "Neutral",
            "Positivo"
        ],

        "Probabilidad": [
            negative,
            neutral,
            positive
        ]
    })

    fig = px.pie(
        df,
        values="Probabilidad",
        names="Sentimiento",
        title="Distribución Emocional"
    )

    # =================================================
    # HTML PROFESIONAL
    # =================================================
    result_html = f"""
    <div style="
        background:#0f172a;
        color:white;
        padding:25px;
        border-radius:20px;
        font-family:Arial;
        box-shadow:0px 0px 25px rgba(0,0,0,0.4);
    ">

        <h1 style="text-align:center;">
            🧠 Plataforma IA de Análisis Emocional
        </h1>

        <hr style="border:1px solid #334155;">

        <h2>{label}</h2>

        <h3>
            Confianza:
            {confidence:.2%}
        </h3>

        <h3>{risk}</h3>

        <br>

        <h3>
            🌎 Idioma detectado:
            {detected_lang}
        </h3>

        <br>

        <h3>📝 Texto Analizado</h3>

        <div style="
            background:#1e293b;
            padding:15px;
            border-radius:12px;
            line-height:2;
        ">
            {highlighted_text}
        </div>

        <br>

        <h3>📊 Probabilidades</h3>

        <!-- NEGATIVO -->
        <div style="margin-bottom:15px;">

            Negativo:
            {negative:.2%}

            <div style="
                background:#374151;
                border-radius:10px;
                height:20px;
            ">

                <div style="
                    width:{negative * 100}%;
                    background:#ef4444;
                    height:100%;
                    border-radius:10px;
                ">
                </div>

            </div>

        </div>

        <!-- NEUTRAL -->
        <div style="margin-bottom:15px;">

            Neutral:
            {neutral:.2%}

            <div style="
                background:#374151;
                border-radius:10px;
                height:20px;
            ">

                <div style="
                    width:{neutral * 100}%;
                    background:#facc15;
                    height:100%;
                    border-radius:10px;
                ">
                </div>

            </div>

        </div>

        <!-- POSITIVO -->
        <div style="margin-bottom:15px;">

            Positivo:
            {positive:.2%}

            <div style="
                background:#374151;
                border-radius:10px;
                height:20px;
            ">

                <div style="
                    width:{positive * 100}%;
                    background:#22c55e;
                    height:100%;
                    border-radius:10px;
                ">
                </div>

            </div>

        </div>

    </div>
    """

    history_df = pd.DataFrame(history)

    return result_html, fig, history_df

# =====================================================
# EXPORTAR CSV
# =====================================================
def export_history():

    if len(history) == 0:
        return None

    df = pd.DataFrame(history)

    filename = "historial_analisis.csv"

    df.to_csv(filename, index=False)

    return filename

# =====================================================
# CSS
# =====================================================
css = """
body {

    background:
    linear-gradient(
        to right,
        #020617,
        #0f172a
    );
}

.gradio-container {

    background:
    transparent !important;
}

textarea {

    font-size:18px !important;
}

footer {

    visibility:hidden;
}
"""

# =====================================================
# INTERFAZ
# =====================================================
with gr.Blocks(css=css) as demo:

    gr.Markdown("""

    # 🚀 Plataforma Inteligente de Análisis Emocional

    ### Funciones

    - 🧠 IA basada en Transformers
    - 📊 Dashboard emocional
    - ⚠️ Detector de riesgo
    - 📁 Historial exportable
    - ✨ Interfaz moderna

    """)

    with gr.Row():

        # =============================================
        # COLUMNA IZQUIERDA
        # =============================================
        with gr.Column(scale=1):

            text_input = gr.Textbox(
                lines=8,
                label="✍️ Escribe un texto"
            )

            analyze_btn = gr.Button(
                "🔍 Analizar",
                variant="primary"
            )

            export_btn = gr.Button(
                "📁 Exportar Historial"
            )

        # =============================================
        # COLUMNA DERECHA
        # =============================================
        with gr.Column(scale=1):

            html_output = gr.HTML()

    # =============================================
    # DASHBOARD
    # =============================================
    chart_output = gr.Plot(
        label="Dashboard Emocional"
    )

    # =============================================
    # HISTORIAL
    # =============================================
    history_output = gr.Dataframe(
        label="Historial"
    )

    # =============================================
    # ARCHIVO EXPORTADO
    # =============================================
    file_output = gr.File()

    # =============================================
    # EJEMPLOS
    # =============================================
    gr.Examples(

        examples=[

            [
                "Today was amazing and I feel happy"
            ],

            [
                "I hate my life and I feel empty"
            ],

            [
                "Sometimes I feel alone and depressed"
            ],

            [
                "I love my family and friends"
            ]
        ],

        inputs=text_input
    )

    # =============================================
    # BOTÓN ANALIZAR
    # =============================================
    analyze_btn.click(

        fn=analyze_text,

        inputs=text_input,

        outputs=[
            html_output,
            chart_output,
            history_output
        ]
    )

    # =============================================
    # BOTÓN EXPORTAR
    # =============================================
    export_btn.click(

        fn=export_history,

        outputs=file_output
    )

# =====================================================
# EJECUCIÓN
# =====================================================
if __name__ == "__main__":

    demo.launch()