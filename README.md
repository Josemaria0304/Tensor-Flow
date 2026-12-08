# Reconocimiento facial con TensorFlow

Proyecto que **registra capturas de la cara** con la cámara, **entrena una red neuronal** con TensorFlow y después **reconoce en vivo** a las personas registradas.

## ¿Cómo funciona? (la idea general)

```
 PASO 1: capturar.py          PASO 2: entrenar.py            PASO 3: reconocer.py
 ┌──────────────────┐         ┌──────────────────────┐       ┌───────────────────────┐
 │ Cámara → detecta │  fotos  │ TensorFlow aprende a │ modelo│ Cámara → cara → red → │
 │ la cara → guarda │ ──────► │ distinguir las caras │ ────► │ "Jose 95%" o          │
 │ 150 fotos        │dataset/ │ de cada persona      │.keras │ "Desconocido"         │
 └──────────────────┘         └──────────────────────┘       └───────────────────────┘
```

- **OpenCV** solo encuentra *dónde* está la cara en la imagen (dibuja el rectángulo).
- **TensorFlow** decide *de quién* es la cara. Para eso usa una **red neuronal convolucional (CNN)**, que aprende sola los rasgos de cada persona (ojos, nariz, forma de la cara) a partir de las fotos.

## Estructura del proyecto

```
reconocimiento_facial/
├── capturar.py        ← Paso 1: toma fotos de la cara
├── entrenar.py        ← Paso 2: entrena la red con TensorFlow
├── reconocer.py       ← Paso 3: reconoce en vivo
├── requirements.txt   ← librerías necesarias
├── dataset/           ← (se crea solo) una carpeta por persona con sus fotos
│   ├── Jose/
│   └── Ana/
├── modelo_rostros.keras  ← (se crea al entrenar) la red ya entrenada
└── etiquetas.json        ← (se crea al entrenar) los nombres de las personas
```

## Instalación (Windows)

1. Instala **Python 3.10 a 3.13** desde python.org (con 3.13 funciona bien). Durante la instalación marca la casilla **"Add Python to PATH"**.
2. Abre **PowerShell** dentro de la carpeta del proyecto (en el Explorador: clic derecho en la carpeta → *Abrir en Terminal*).
3. Crea un entorno virtual y actívalo:
   ```powershell
   py -3.13 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   Si sale un error de *"ejecución de scripts deshabilitada"*, corre esto una vez y vuelve a intentar:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
4. Instala las librerías (tarda unos minutos, TensorFlow pesa bastante):
   ```powershell
   pip install -r requirements.txt
   ```

## Uso

### Paso 1: registrar caras
```powershell
python capturar.py
```
Escribe el nombre de la persona y mira a la cámara. Mueve la cabeza poco a poco y cambia de expresión hasta llegar a 150 fotos.

> **Importante:** registra **al menos 2 personas** (tú y un familiar o amigo). La red aprende comparando, y con una sola persona no tiene contra qué compararla.

### Paso 2: entrenar
```powershell
python entrenar.py
```
Verás algo como:
```
Epoch 5/15
10/10 ━━━━━━━━━━ accuracy: 0.92 - loss: 0.25 - val_accuracy: 0.95 - val_loss: 0.18
```
- **loss** (pérdida): qué tanto se equivoca. Debe ir **bajando**.
- **accuracy**: qué porcentaje acierta con las fotos de entrenamiento.
- **val_accuracy**: qué porcentaje acierta con fotos que **no vio** al entrenar. Este es el número que importa.

Al terminar se crean `modelo_rostros.keras` y `etiquetas.json`.

### Paso 3: reconocer
```powershell
python reconocer.py
```
Aparece un rectángulo **verde con el nombre y el porcentaje** si te reconoce, o **rojo con "Desconocido"** si no está seguro. Presiona `q` para salir.

## Opcional: entrenar con Docker

Según la [guía oficial de TensorFlow con Docker](https://www.tensorflow.org/install/docker?hl=es-419), puedes correr TensorFlow dentro de un contenedor sin instalarlo en Windows. **Ojo:** en Windows Docker normalmente no tiene acceso a la webcam, así que `capturar.py` y `reconocer.py` se corren en Windows normal. Lo que sí se puede hacer en Docker es el **entrenamiento**, porque solo lee las fotos:

```powershell
docker pull tensorflow/tensorflow
docker run -it --rm -v ${PWD}:/app -w /app tensorflow/tensorflow python entrenar.py
```
`-v ${PWD}:/app` conecta tu carpeta con el contenedor, así el modelo entrenado queda guardado en tu carpeta.

## Ajustes que puedes cambiar

| Archivo | Variable | Para qué sirve |
|---|---|---|
| `capturar.py` | `TOTAL_FOTOS` | Más fotos = mejor aprendizaje (prueba 200–300) |
| `entrenar.py` | `EPOCAS` | Más vueltas de entrenamiento si la precisión sale baja |
| `reconocer.py` | `UMBRAL` | Súbelo (0.90) si confunde personas; bájalo (0.70) si dice "Desconocido" muy seguido |

## Problemas comunes

- **`module 'cv2' has no attribute 'CascadeClassifier'`**: tienes OpenCV 5, que ya no trae el detector de caras. Instala OpenCV 4 con `./venv/Scripts/python.exe -m pip install "opencv-python<5"`.

- **"No se pudo abrir la cámara"**: cierra Zoom, Teams, Discord o cualquier programa que esté usando la cámara.
- **No detecta la cara**: busca mejor luz de frente y no te pongas a contraluz.
- **Confunde a las personas**: captura más fotos en distintas posiciones y con buena luz, y vuelve a entrenar.
- **`pip install tensorflow` falla**: revisa que tu versión de Python sea compatible (`python --version`). Usa de la 3.10 a la 3.13.

## Si eres compañero y vas a registrar tu cara

1. Clona el repositorio y entra a la carpeta.
2. Crea tu entorno e instala las librerías (necesitas Python 3.10 a 3.13):
   ```bash
   py -3.13 -m venv venv
   ./venv/Scripts/python.exe -m pip install -r requirements.txt
   ```
3. Registra tu cara (escribe tu nombre cuando lo pida):
   ```bash
   ./venv/Scripts/python.exe capturar.py
   ```
4. Sube **solo tu carpeta de fotos**:
   ```bash
   git add dataset/TuNombre
   git commit -m "Agrego capturas de TuNombre"
   git push
   ```
