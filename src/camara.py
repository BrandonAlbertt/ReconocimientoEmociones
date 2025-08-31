import os
import cv2
import numpy as np
import urllib.request
from tensorflow.keras.models import load_model

# Nombre del archivo del modelo
RUTA_MODELO = "emotion_model.hdf5"
URL_MODELO = "https://github.com/oarriaga/face_classification/raw/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5"

# 🔹 Descargar modelo si no existe
if not os.path.exists(RUTA_MODELO):
    print("📥 Modelo no encontrado, descargando...")
    urllib.request.urlretrieve(URL_MODELO, RUTA_MODELO)
    print("✅ Modelo descargado como", RUTA_MODELO)

# 🔹 Cargar modelo (sin compilar para evitar error de 'lr')
modelo = load_model(RUTA_MODELO, compile=False)

# 🔹 Emociones según el dataset FER2013
etiquetas_emociones = ['Enojado', 'Disgustado', 'Miedo', 'Feliz', 'Triste', 'Sorpresa', 'Neutral']

# 🔹 Clasificador de rostros HaarCascade de OpenCV
clasificador_rostros = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 🔹 Abrir cámara
camara = cv2.VideoCapture(0)

while True:
    leido, fotograma = camara.read()
    if not leido:
        break

    gris = cv2.cvtColor(fotograma, cv2.COLOR_BGR2GRAY)
    rostros = clasificador_rostros.detectMultiScale(gris, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in rostros:
        # Recortar cara y preprocesar
        rostro_gris = gris[y:y+h, x:x+w]
        rostro_gris = cv2.resize(rostro_gris, (64, 64))  # 👈 cambio aquí
        rostro_gris = rostro_gris.astype("float") / 255.0
        rostro_gris = np.expand_dims(rostro_gris, axis=-1)  # (64,64,1)
        rostro_gris = np.expand_dims(rostro_gris, axis=0)   # batch (1,64,64,1)

        # Predicción de emoción
        predicciones = modelo.predict(rostro_gris, verbose=0)[0]
        emocion = etiquetas_emociones[np.argmax(predicciones)]
        confianza = np.max(predicciones)

        # Dibujar rectángulo y texto
        cv2.rectangle(fotograma, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(fotograma, f"{emocion} ({confianza:.2f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("Reconocimiento de Emociones", fotograma)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camara.release()
cv2.destroyAllWindows()

