🧠 Sistema de Detección Temprana de Depresión mediante IA

📌 Descripción

Este proyecto implementa un sistema basado en Inteligencia Artificial para la detección temprana de indicios de depresión en textos escritos.

Se utilizan técnicas de Procesamiento de Lenguaje Natural (NLP) y modelos basados en Transformers (DistilBERT), permitiendo analizar el contexto semántico del lenguaje.



🎯 Objetivo

Clasificar textos en dos categorías:

* 0 → Sin indicios de depresión**
* 1 → Posible indicio de depresión**

El sistema está diseñado como una herramienta de apoyo para la detección temprana en entornos académicos.
---

⚙️ Tecnologías utilizadas

* Python
* Hugging Face Transformers
* Datasets (Hugging Face)
* scikit-learn
* Gradio
* Matplotlib



## 📂 Estructura del proyecto


/proyecto-ia
│
├── /notebooks
│   ├── modelo_bert.ipynb
│
├── /app
│   └── gradio_app.py
│
├── README.md




🚀 Instalación

1. Clonar el repositorio o descargar los archivos

2. Instalar dependencias:


pip install datasets transformers scikit-learn gradio matplotlib




▶️ Ejecución del modelo

1. Abrir el notebook del proyecto

2. Ejecutar las celdas en orden:

   * Carga del dataset
   * Tokenización
   * Entrenamiento del modelo
   * Evaluación

3. Al finalizar, se obtendrán métricas como:

   * Accuracy
   * Precision
   * Recall
   * F1-score



📊 Evaluación

El modelo se evalúa utilizando métricas estándar de clasificación:

Accuracy: proporción de aciertos
Precision: calidad de predicciones positivas
Recall: capacidad de detectar casos reales (métrica principal)
F1-score: balance entre precisión y recall



🖥️ Demo con Gradio

Para ejecutar la interfaz interactiva:


python gradio_app.py


Luego abrir en el navegador:

```
http://127.0.0.1:7860
```

Uso:

1. Ingresar un texto
2. El sistema mostrará:

   * Riesgo Bajo
   * Riesgo Alto (con probabilidad)

---

⚠️ Consideraciones

* El modelo no reemplaza diagnóstico profesional
* Puede generar falsos positivos o negativos
* Depende de la calidad de los datos

---

📈 Resultados esperados

El modelo alcanza aproximadamente:

* Accuracy: 0.85 – 0.90
* Recall: 0.85 – 0.90

---

👨‍💻 Autores

* Camilo Andrés Romero
* Santiago Jaramillo
* Iori Sánchez

---

📚 Referencias

* Hugging Face
* Kaggle Datasets
* Papers With Code

---

✅ Estado del proyecto

✔ Implementado
✔ Evaluado
✔ Funcional con demo interactiva

---
