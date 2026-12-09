'''
import socketio
import eventlet
from flask import Flask
from keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

sio = socketio.Server()
app = Flask(__name__)
SPEED_LIMIT = 10

@sio.on('*')
def catch_all(event, sid, data):
    print(f"Event received: {event}")

def img_preprocess(img):
    img = img[60:135, :, :]
    # The NVIDIA paper recommends YUV rather than RBG
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3,3), 0)
    img = cv2.resize(img, (200, 66))
    img = img/255
    return img

@sio.on('telemetry')
def telemetry(sid, data):
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.array([image])
    speed = float(data['speed'])
    throttle = 1.0 - speed/SPEED_LIMIT
    steering_angle = float(model.predict(image, verbose=0)[0][0])

    print(f"Speed: {speed:.2f}")
    print(f"Steering: {steering_angle:.4f}")
    print(f"Throttle: {throttle:.4f}")
    send_control(steering_angle, throttle)

@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)
    
def send_control(steering_angle, throttle):
    sio.emit('steer', data={'steering_angle':steering_angle.__str__(), 'throttle': throttle.__str__()})
    
if __name__ == '__main__':
    model = load_model("basic_augmented_nvidia_model.keras")
    app = socketio.WSGIApp(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
    '''

import socketio
import eventlet

sio = socketio.Server(
    async_mode='eventlet',
    logger=True,
    engineio_logger=True,
    cors_allowed_origins='*'
)

@sio.event
def connect(sid, environ, auth=None):
    print("Socket.IO connected:", sid)

@sio.event
def disconnect(sid, reason=None):
    print("Socket.IO disconnected:", sid, reason)

@sio.on('telemetry')
def telemetry(sid, data):
    print("TELEMETRY RECEIVED")
    print(data.keys())



@sio.on('telemetry')
def telemetry(sid, data):
    print("Telemetry received from:", sid)

    image = Image.open(
        BytesIO(base64.b64decode(data['image']))
    ).convert('RGB')

    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.expand_dims(image, axis=0)

    speed = float(data['speed'])
    throttle = 1.0 - speed / SPEED_LIMIT

    steering_angle = float(
        model.predict(image, verbose=0)[0][0]
    )

    print(f"Speed: {speed:.2f}")
    print(f"Steering: {steering_angle:.4f}")
    print(f"Throttle: {throttle:.4f}")

    send_control(sid, steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ, auth=None):
    print("Connected:", sid)
    send_control(sid, 0, 0)


def send_control(sid, steering_angle, throttle):
    sio.emit(
        'steer',
        {
            'steering_angle': str(steering_angle),
            'throttle': str(throttle)
        },
        to=sid
    )


if __name__ == '__main__':
    app = socketio.WSGIApp(sio)

    eventlet.wsgi.server(
        eventlet.listen(('', 4567)),
        app
    )