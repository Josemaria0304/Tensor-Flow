"""
PASO 1 - capturar.py
Registra capturas de la cara de una persona usando la cámara.

Qué hace:
  1. Te pide un nombre (por ejemplo "Jose").
  2. Abre la cámara y busca una cara en cada imagen.
  3. Recorta la cara, la pasa a blanco y negro, la deja de 100x100 píxeles
     y la guarda en  dataset/<nombre>/0001.png, 0002.png, ...

Uso:
    python capturar.py
"""
import os
import time

import cv2

# OpenCV 5 ya no trae CascadeClassifier (el detector de caras); avisar claro si falta
if not hasattr(cv2, "CascadeClassifier"):
    raise SystemExit(
        f"Tu OpenCV ({getattr(cv2, '__version__', '?')}) no trae el detector de caras.\n"
        "OpenCV 5 lo quitó; este proyecto necesita OpenCV 4. Instálalo con:\n"
        "    ./venv/Scripts/python.exe -m pip install \"opencv-python<5\""
    )

CARPETA_DATASET = "dataset"
TOTAL_FOTOS = 150          # cuántas fotos se guardan por persona
TAMANO = 100               # tamaño de cada foto: 100x100 píxeles
PAUSA_ENTRE_FOTOS = 0.1    # segundos entre foto y foto (para que no salgan todas iguales)


def abrir_camara():
    """Abre la cámara 0 (la webcam principal)."""
    if os.name == "nt":
        # En Windows, CAP_DSHOW hace que la cámara abra más rápido
        camara = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        raise SystemExit("No se pudo abrir la cámara. ¿Está conectada o la está usando otro programa?")
    return camara


def guardar_imagen(ruta, imagen):
    """Guarda la imagen. Se hace así (y no con cv2.imwrite) para que funcione
    aunque el nombre tenga acentos o ñ, como 'José'."""
    ok, datos = cv2.imencode(".png", imagen)
    if ok:
        datos.tofile(ruta)
    return ok


def main():
    nombre = input("Nombre de la persona a registrar: ").strip()
    if not nombre:
        raise SystemExit("Necesitas escribir un nombre.")

    carpeta = os.path.join(CARPETA_DATASET, nombre)
    os.makedirs(carpeta, exist_ok=True)

    # Si esa persona ya tenía fotos, seguimos numerando desde ahí
    ya_existentes = len([f for f in os.listdir(carpeta) if f.endswith(".png")])

    # Detector de caras que ya viene incluido en OpenCV (no es TensorFlow,
    # solo sirve para encontrar DÓNDE está la cara en la imagen)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    camara = abrir_camara()

    print("\nMira a la cámara. Mueve un poco la cabeza (izquierda, derecha, arriba, abajo)")
    print("y cambia de expresión: así el modelo aprende mejor. Presiona 'q' para salir.\n")

    guardadas = 0
    ultima_foto = 0.0

    while guardadas < TOTAL_FOTOS:
        ok, frame = camara.read()
        if not ok:
            print("No se pudo leer la imagen de la cámara.")
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        caras = detector.detectMultiScale(gris, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in caras[:1]:  # solo la primera cara encontrada
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if time.time() - ultima_foto >= PAUSA_ENTRE_FOTOS:
                rostro = cv2.resize(gris[y:y + h, x:x + w], (TAMANO, TAMANO))
                numero = ya_existentes + guardadas + 1
                if guardar_imagen(os.path.join(carpeta, f"{numero:04d}.png"), rostro):
                    guardadas += 1
                    ultima_foto = time.time()

        cv2.putText(frame, f"Fotos: {guardadas}/{TOTAL_FOTOS}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Registro de rostro (q = salir)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camara.release()
    cv2.destroyAllWindows()
    print(f"Listo: se guardaron {guardadas} fotos en '{carpeta}'.")


if __name__ == "__main__":
    main()
