"""
PASO 3 - reconocer.py
Abre la cámara y reconoce en vivo a las personas registradas.

Qué hace:
  1. Carga el modelo entrenado (modelo_rostros.keras) y los nombres (etiquetas.json).
  2. En cada imagen de la cámara busca la cara, la prepara igual que en capturar.py
     (gris, 100x100) y se la pasa a la red.
  3. La red responde con un porcentaje por persona. Si el más alto supera
     el UMBRAL, muestra ese nombre; si no, muestra "Desconocido".

Uso:
    python reconocer.py
"""
import json
import os
import unicodedata

import cv2

# OpenCV 5 ya no trae CascadeClassifier (el detector de caras); avisar claro si falta
if not hasattr(cv2, "CascadeClassifier"):
    raise SystemExit(
        f"Tu OpenCV ({getattr(cv2, '__version__', '?')}) no trae el detector de caras.\n"
        "OpenCV 5 lo quitó; este proyecto necesita OpenCV 4. Instálalo con:\n"
        "    ./venv/Scripts/python.exe -m pip install \"opencv-python<5\""
    )
import numpy as np
import tensorflow as tf

TAMANO = 100
UMBRAL = 0.80   # seguridad mínima (80%) para decir un nombre


def sin_acentos(texto):
    """OpenCV no puede dibujar acentos en pantalla, así que los quitamos solo para mostrar."""
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def abrir_camara():
    if os.name == "nt":
        camara = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        raise SystemExit("No se pudo abrir la cámara.")
    return camara


def main():
    if not os.path.exists("modelo_rostros.keras"):
        raise SystemExit("No hay modelo entrenado. Primero corre: python entrenar.py")

    modelo = tf.keras.models.load_model("modelo_rostros.keras")
    with open("etiquetas.json", encoding="utf-8") as archivo:
        nombres = json.load(archivo)

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camara = abrir_camara()
    print("Reconociendo... presiona 'q' para salir.")

    while True:
        ok, frame = camara.read()
        if not ok:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        caras = detector.detectMultiScale(gris, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in caras:
            # Preparar la cara igual que cuando se capturó
            rostro = cv2.resize(gris[y:y + h, x:x + w], (TAMANO, TAMANO)).astype("float32")
            entrada = rostro.reshape(1, TAMANO, TAMANO, 1)

            # Preguntarle a la red: ¿de quién es esta cara?
            probabilidades = modelo(entrada, training=False).numpy()[0]
            indice = int(np.argmax(probabilidades))
            confianza = float(probabilidades[indice])

            if confianza >= UMBRAL:
                texto = f"{sin_acentos(nombres[indice])} {confianza:.0%}"
                color = (0, 255, 0)      # verde
            else:
                texto = "Desconocido"
                color = (0, 0, 255)      # rojo

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, texto, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Reconocimiento facial (q = salir)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camara.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
