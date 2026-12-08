"""
PASO 2 - entrenar.py
Entrena una red neuronal con TensorFlow usando las fotos de la carpeta dataset/.

Qué hace:
  1. Lee las fotos de dataset/. Cada subcarpeta es una persona
     (dataset/Jose, dataset/Ana, ...). El nombre de la carpeta es la "etiqueta".
  2. Separa las fotos: 80% para entrenar y 20% para comprobar (validación).
  3. Crea una red neuronal convolucional (CNN), que es el tipo de red que
     se usa para imágenes.
  4. La entrena varias vueltas (épocas).
  5. Guarda el modelo en modelo_rostros.keras y los nombres en etiquetas.json.

Uso:
    python entrenar.py

Nota: este archivo NO usa la cámara ni OpenCV, solo TensorFlow, así que
también se puede correr dentro de Docker (ver README.md).
"""
import json
import os

import tensorflow as tf

CARPETA_DATASET = "dataset"
TAMANO = 100       # debe ser el mismo tamaño usado en capturar.py
LOTE = 32          # cuántas fotos ve la red antes de ajustarse
EPOCAS = 15        # cuántas vueltas completas da a todas las fotos


def main():
    if not os.path.isdir(CARPETA_DATASET):
        raise SystemExit("No existe la carpeta 'dataset'. Primero corre: python capturar.py")

    personas = [d for d in os.listdir(CARPETA_DATASET)
                if os.path.isdir(os.path.join(CARPETA_DATASET, d))]
    if len(personas) < 2:
        raise SystemExit(
            "Necesitas registrar al menos 2 personas (por ejemplo tú y un familiar).\n"
            "Con una sola persona la red no tiene nada con qué comparar."
        )

    # 1) Cargar las fotos. TensorFlow toma el nombre de cada carpeta como etiqueta.
    entrenamiento, validacion = tf.keras.utils.image_dataset_from_directory(
        CARPETA_DATASET,
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        image_size=(TAMANO, TAMANO),
        batch_size=LOTE,
        validation_split=0.2,
        subset="both",
        seed=42,
    )
    nombres = entrenamiento.class_names
    print("Personas encontradas:", nombres)

    entrenamiento = entrenamiento.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
    validacion = validacion.cache().prefetch(tf.data.AUTOTUNE)

    # 2) Aumentación de datos: crea variaciones de las fotos (girarlas un poco,
    #    acercarlas, cambiar el contraste) para que la red no se las "memorice".
    aumentacion = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.2),
    ], name="aumentacion")

    # 3) La red neuronal
    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=(TAMANO, TAMANO, 1)),        # foto de 100x100, 1 canal (gris)
        aumentacion,
        tf.keras.layers.Rescaling(1.0 / 255),             # pasa los píxeles de 0-255 a 0-1

        # Capas convolucionales: detectan bordes, ojos, nariz, forma de la cara...
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        # Capas finales: toman lo detectado y deciden de quién es la cara
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.3),                     # apaga neuronas al azar para no memorizar
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(len(nombres), activation="softmax"),  # una salida por persona
    ])

    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    modelo.summary()

    # 4) Entrenar
    historial = modelo.fit(entrenamiento, validation_data=validacion, epochs=EPOCAS)

    precision = historial.history["val_accuracy"][-1]
    print(f"\nPrecisión con fotos que la red NO vio al entrenar: {precision:.0%}")

    # 5) Guardar
    modelo.save("modelo_rostros.keras")
    with open("etiquetas.json", "w", encoding="utf-8") as archivo:
        json.dump(nombres, archivo, ensure_ascii=False, indent=2)
    print("Modelo guardado en 'modelo_rostros.keras' y nombres en 'etiquetas.json'.")


if __name__ == "__main__":
    main()
