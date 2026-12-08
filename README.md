# Tensor-Flow: reconocimiento facial con TensorFlow

Proyecto que **registra capturas de la cara** con la cámara, **entrena una red neuronal** con TensorFlow y después **reconoce en vivo** a las personas registradas.

**Integrantes:** José Maria Castillo Aparicio y Fernando.

## ¿Cómo funciona?

```
 PASO 1: capturar.py          PASO 2: entrenar.py            PASO 3: reconocer.py
 ┌──────────────────┐         ┌──────────────────────┐       ┌───────────────────────┐
 │ Cámara → detecta │  fotos  │ TensorFlow aprende a │ modelo│ Cámara → cara → red → │
 │ la cara → guarda │ ──────► │ distinguir las caras │ ────► │ "Jose 95%" o          │
 │ 150 fotos        │dataset/ │ de cada persona      │.keras │ "Desconocido"         │
 └──────────────────┘         └──────────────────────┘       └───────────────────────┘
```

- **OpenCV** solo encuentra *dónde* está la cara en la imagen (dibuja el rectángulo).
- **TensorFlow** decide *de quién* es la cara. Usa una **red neuronal convolucional (CNN)**, que aprende sola los rasgos de cada persona (ojos, nariz, forma de la cara) a partir de las fotos.

## Estructura del proyecto

```
Tensor-Flow/
├── capturar.py           ← Paso 1: toma 150 fotos de la cara
├── entrenar.py           ← Paso 2: entrena la red con TensorFlow
├── reconocer.py          ← Paso 3: reconoce en vivo con la cámara
├── requirements.txt      ← librerías necesarias
├── .gitignore            ← lo que NO se sube a GitHub
├── dataset/              ← una carpeta por persona con sus fotos
│   ├── Fernando/  (150 fotos)
│   └── Jose/      (150 fotos)
├── venv/                 ← (no se sube) entorno virtual, cada quien crea el suyo
├── modelo_rostros.keras  ← (no se sube) la red ya entrenada
└── etiquetas.json        ← (no se sube) los nombres de las personas
```

`venv`, `modelo_rostros.keras` y `etiquetas.json` no se suben al repositorio: el entorno pesa más de 1 GB y el modelo se genera de nuevo al entrenar.

## Requisitos

- Windows 10/11 con cámara web.
- **Python 3.10 a 3.13** (probado con 3.13). Al instalarlo marca **"Add Python to PATH"**.
- **Git Bash** o la terminal de tu editor (Antigravity / VS Code) en modo bash.

Librerías (en `requirements.txt`):

| Librería | Para qué |
|---|---|
| `tensorflow` | Crear y entrenar la red neuronal |
| `opencv-python<5` | Cámara y detección de caras. **Debe ser la versión 4**: OpenCV 5 quitó el detector de caras (`CascadeClassifier`) |
| `numpy` | Manejo de las imágenes como números |

## Instalación

Después de clonar el repositorio (o en una carpeta nueva), abre la terminal **dentro de la carpeta del proyecto** y corre, **uno por uno**:

```bash
py -3.13 -m venv venv
./venv/Scripts/python.exe -m pip install -r requirements.txt
```

La instalación tarda varios minutos porque TensorFlow pesa bastante.

Comprueba que todo quedó bien:

```bash
./venv/Scripts/python.exe -c "import cv2, tensorflow as tf; print('OpenCV', cv2.__version__, '| TensorFlow', tf.__version__)"
```

Debe mostrar OpenCV **4.x** y una versión de TensorFlow.

> Todos los comandos usan `./venv/Scripts/python.exe` para asegurar que se use el Python del entorno virtual y no el de la computadora. Así no hace falta "activar" el entorno.

## Uso

Corre los pasos **uno por uno**, esperando a que termine cada uno.

### Paso 1: registrar caras

```bash
./venv/Scripts/python.exe capturar.py
```

Escribe el nombre de la persona y mira a la cámara. Mueve la cabeza poco a poco y cambia de expresión hasta llegar a 150 fotos. Presiona `q` para salir antes.

> Se necesitan **al menos 2 personas**. La red aprende comparando, y con una sola no tiene contra qué compararla.

### Paso 2: entrenar

```bash
./venv/Scripts/python.exe entrenar.py
```

Verás algo como:

```
Epoch 5/15
10/10 ━━━━━━━━━━ accuracy: 0.92 - loss: 0.25 - val_accuracy: 0.95 - val_loss: 0.18
```

- **loss** (pérdida): qué tanto se equivoca. Debe ir **bajando**.
- **accuracy**: qué porcentaje acierta con las fotos de entrenamiento.
- **val_accuracy**: qué porcentaje acierta con fotos que **no vio** al entrenar. Es el número que importa.

Al terminar dice *"Modelo guardado"* y se crean `modelo_rostros.keras` y `etiquetas.json`.

### Paso 3: reconocer

```bash
./venv/Scripts/python.exe reconocer.py
```

Aparece un rectángulo **verde con el nombre y el porcentaje** si reconoce a la persona, o **rojo con "Desconocido"** si no está seguro. Presiona `q` para salir.

## Trabajo en equipo con GitHub

Cada integrante registra su cara en su propia computadora y sube **solo su carpeta de fotos**. Como cada persona tiene su carpeta en `dataset/`, no hay conflictos.

**Para agregar tu cara:**

1. Clona el repositorio y entra a la carpeta.
2. Haz la [Instalación](#instalación).
3. Registra tu cara con `capturar.py` (escribe tu nombre).
4. Sube tus fotos:
   ```bash
   git add dataset/TuNombre
   git commit -m "Agrego capturas de TuNombre"
   git push
   ```

**Para entrenar con las caras de todos:**

```bash
git pull
./venv/Scripts/python.exe entrenar.py
./venv/Scripts/python.exe reconocer.py
```

> El repositorio debe ser **privado**, porque contiene fotos de las caras de los integrantes.

> Las fotos de cada quien se toman con cámaras y luz distintas. Si el modelo confunde a las personas, vuelvan a capturar con buena luz de frente y parecida entre todos, o con la misma cámara.

## Opcional: entrenar con Docker

Según la [guía oficial de TensorFlow con Docker](https://www.tensorflow.org/install/docker?hl=es-419), TensorFlow se puede correr dentro de un contenedor sin instalarlo en Windows. En Windows, Docker normalmente no tiene acceso a la cámara, así que `capturar.py` y `reconocer.py` se corren normal. Lo que sí se puede hacer en Docker es el **entrenamiento**, porque solo lee las fotos:

```bash
docker pull tensorflow/tensorflow
docker run -it --rm -v "$(pwd)":/app -w /app tensorflow/tensorflow python entrenar.py
```

`-v` conecta tu carpeta con el contenedor, así el modelo entrenado queda guardado en tu carpeta.

## Ajustes que puedes cambiar

| Archivo | Variable | Para qué sirve |
|---|---|---|
| `capturar.py` | `TOTAL_FOTOS` | Más fotos = mejor aprendizaje (prueba 200–300) |
| `entrenar.py` | `EPOCAS` | Más vueltas de entrenamiento si la precisión sale baja |
| `reconocer.py` | `UMBRAL` | Súbelo (0.90) si confunde personas; bájalo (0.70) si dice "Desconocido" muy seguido |

## Problemas comunes

| Mensaje o problema | Causa | Solución |
|---|---|---|
| `bash: ./venv/Scripts/python.exe: No such file or directory` | No existe el entorno virtual en esta carpeta (pasa al clonar el repo) | Haz la [Instalación](#instalación) |
| `module 'cv2' has no attribute 'CascadeClassifier'` | Tienes OpenCV 5, que ya no trae el detector de caras | `./venv/Scripts/python.exe -m pip install "opencv-python<5"` |
| `Necesitas registrar al menos 2 personas` | Solo hay una carpeta en `dataset/` | Registra a otra persona con `capturar.py` |
| `No hay modelo entrenado` | No se ha corrido `entrenar.py` o falló | Corre `entrenar.py` y espera a que diga "Modelo guardado" |
| `No se pudo abrir la cámara` | Otro programa está usando la cámara | Cierra Zoom, Teams, Discord, etc. |
| No detecta la cara | Poca luz o contraluz | Ponte con buena luz de frente |
| Confunde a las personas | Pocas fotos o luz muy distinta | Captura más fotos y vuelve a entrenar |
| `pip install tensorflow` falla | Versión de Python no compatible | Usa Python 3.10 a 3.13 (`py --list` para ver cuáles tienes) |
| Error `WinError 32 ... está siendo utilizado por otro proceso` al instalar | Otro programa tenía abierto un archivo | Cierra el editor y otras terminales, borra `venv` y vuelve a instalar |

Los mensajes `oneDNN custom operations are on` y `WARNING: All log messages before absl::InitializeLog()` que salen al cargar TensorFlow **no son errores**: son avisos normales y se pueden ignorar.
