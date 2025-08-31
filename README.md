🎥 Emotion Camera
Proyecto de reconocimiento de emociones en tiempo real usando OpenCV y un modelo preentrenado en el dataset FER2013.
El sistema abre la cámara, detecta rostros y predice la emoción principal.

⚙️ Requisitos
Python: 3.11.7 (usa pyenv para fijar la versión)

SO: Linux (probado en Arch Linux)

Dependencias: ver requirements.txt

🚀 Guía rápida de instalación
1️⃣ Cambiar versión de Python y aplicar pyenv
cd /ruta/de/tu/proyecto
source ~/.zshrc         # Recarga pyenv para que funcione
pyenv local 3.11.7      # Cambia a Python 3.11 solo en esta carpeta
python --version        # Debe mostrar 3.11.7

2️⃣ Crear un entorno virtual aislado
python -m venv venv     # Crea la carpeta 'venv' con Python 3.11

3️⃣ Activar el entorno virtual
source venv/bin/activate  # Verás (venv) al inicio del prompt

4️⃣ Instalar librerías dentro del entorno
pip install -r requirements.txt

5️⃣ Desactivar el entorno virtual
deactivate

📦 Dependencias (instalación rápida)
Lo normal es usar pip install -r requirements.txt.
Si quieres instalarlas una por una:
pip install opencv-python       # Procesamiento de imágenes y captura de video
pip install tensorflow          # Framework de IA para cargar y ejecutar el modelo
pip install keras               # API de alto nivel para trabajar con modelos de TensorFlow
pip install numpy               # Operaciones matemáticas y manejo de matrices
pip install h5py                # Lectura de modelos guardados en formato .hdf5
pip install pillow              # Manipulación básica de imágenes
pip install requests            # Descarga de modelos si no existen localmente

¿Para qué sirven las principales?
opencv-python: captura de cámara y detección de rostros
tensorflow/keras: carga y ejecución del modelo de emociones
numpy: manejo de tensores/matrices
h5py: lee el modelo *.hdf5
pillow: utilidades de imagen usadas por TF/Keras
tensorboard, grpcio, protobuf, absl-py, etc.: soporte interno de TensorFlow

🧠 Descargar el modelo preentrenado (FER2013)
El modelo más usado es MiniXception entrenado sobre FER2013.

Descarga directa del archivo (.hdf5):
https://github.com/oarriaga/face_classification/raw/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5

Página oficial del repositorio (modelos de emociones):
https://github.com/oarriaga/face_classification/tree/master/trained_models/emotion_models

En este proyecto, el script src/camara.py intenta descargar automáticamente el modelo como emotion_model.hdf5 si no lo encuentra.

📂 Estructura del proyecto
text
emotion_camera/
│── .python-version         # Versión de Python para pyenv (3.11.7)
│── requirements.txt        # Dependencias del proyecto
│── .venv/                  # Entorno virtual (no subir a git)
│── src/
    ├── camara.py           # Script principal: cámara, detección y predicción
    ├── emotion_model.hdf5  # Modelo usado por la app (descarga automática)
    └── fer2013_mini_XCEPTION.102-0.66.hdf5  # Modelo original (opcional)

¿Para qué sirve cada archivo en src/?
camara.py: abre la webcam, detecta rostros (HaarCascade) y predice la emoción con el modelo
emotion_model.hdf5: copia local del modelo (el script la descarga si no existe)
fer2013_mini_XCEPTION.102-0.66.hdf5: archivo original del repositorio (puedes mantenerlo como respaldo o renombrarlo a emotion_model.hdf5)

▶️ Ejecución
Con el entorno activado:

python src/camara.py
Presiona q para salir.

📝 Notas
Si usas Wayland y ves un mensaje sobre Qt platform plugin "wayland", puedes ejecutar con:

QT_QPA_PLATFORM=xcb python src/camara.py
O instalar el soporte de Qt para Wayland de tu distro.



