import base64, os
import cv2, numpy as np
import onnxruntime as ort
from flask import Flask, render_template, request

IMG_SIZE = 150
CLASES = ['glioma', 'meningioma', 'notumor', 'pituitary']   # MISMO orden del entrenamiento
NOMBRES = {'glioma': 'Glioma', 'meningioma': 'Meningioma',
           'notumor': 'Sin tumor', 'pituitary': 'Tumor de hipófisis'}
UMBRAL = 0.70   # por debajo de esta confianza no se emite veredicto

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
sesion = ort.InferenceSession(
    os.path.join(os.path.dirname(__file__), 'modelo_vgg16_C.onnx'),
    providers=['CPUExecutionProvider'])
ENTRADA = sesion.get_inputs()[0].name

def preparar(datos):
    # Igual que en el entrenamiento: cv2 (orden BGR, NO convertir a RGB), 150x150, /255
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('El archivo no es una imagen válida.')
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return np.expand_dims(img.astype('float32') / 255.0, axis=0)

@app.route('/', methods=['GET', 'POST'])
def index():
    ctx = {}
    if request.method == 'POST':
        archivo = request.files.get('imagen')
        try:
            if not archivo:
                raise ValueError('No se recibió ninguna imagen.')
            datos = archivo.read()
            probs = sesion.run(None, {ENTRADA: preparar(datos)})[0][0]
            i = int(np.argmax(probs)); conf = float(probs[i]); clase = CLASES[i]

            if conf < UMBRAL:
                titulo = 'Resultado no concluyente'
                detalle = f'La confianza máxima fue {conf*100:.1f} %. La imagen podría no ser una resonancia cerebral del tipo usado en el entrenamiento.'
            elif clase == 'notumor':
                titulo = 'No se detecta tumor'
                detalle = f'Clase predicha: Sin tumor ({conf*100:.1f} % de confianza).'
            else:
                titulo = f'Posible {NOMBRES[clase].lower()}'
                detalle = f'Clase predicha: {NOMBRES[clase]} ({conf*100:.1f} % de confianza).'

            ctx = {'resultado': {'titulo': titulo, 'detalle': detalle,
                                 'probs': [(NOMBRES[c], float(p)) for c, p in zip(CLASES, probs)]},
                   'mime': archivo.mimetype,
                   'b64': base64.b64encode(datos).decode()}
        except ValueError as e:
            ctx = {'error': str(e)}
    return render_template('index.html', **ctx)
