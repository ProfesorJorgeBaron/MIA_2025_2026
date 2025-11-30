import gradio as gr
from transformers import pipeline

clasificador = pipeline("sentiment-analysis", model="pysentimiento/robertuito-sentiment-analysis")

def puntuacion_sentimientos(texto):
    resultado = clasificador(texto)
    print(resultado)
    etiqueta = resultado[0]["label"]
    if(etiqueta == "POS" ):
        respuesta = "Tu frase es muy positiva"
    elif etiqueta == "NEG":
        respuesta = "Tu frase es muy negativa"
    else:
        respuesta = "ni fu ni fa"   
    return respuesta

#demo = gr.Interface(fn=puntuacion_sentimientos, inputs="text", outputs="text")

#Mejoramos Interfaz
demo = gr.Interface(
             fn=puntuacion_sentimientos, 
             inputs=gr.Textbox(placeholder="Escribe tu Frase", label="Frase para Analizar"),
             outputs=gr.Textbox(label="Sentimiento de la Frase"),
             title="Ejemplo Sentimientos de las frases",
             description="Esta es nuestra interfaz para probar <strong>modelos de IA</strong>",
             article= "En este modelo, escribe una frase y pulsa en **Comprobar** para ver si tiene setimientos Positivos, Negativos o Neutros", 
             theme="soft", 
             submit_btn="comprobar", 
             fill_width=True
             )

demo.launch()