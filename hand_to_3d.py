import cv2
import mediapipe as mp
import math
import asyncio
import websockets
import json

from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker
from mediapipe.tasks.python import BaseOptions

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

def distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

async def send_data():
    async with websockets.connect("ws://localhost:8765") as ws:
        while True:
            success, frame = cap.read()
            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                thumb = hand[4]
                index = hand[8]

                pinch = distance(thumb, index) < 0.05

                data = {
                    "x": index.x,
                    "y": index.y,
                    "z": index.z,
                    "pinch": pinch,
                    "draw": pinch
                }

                await ws.send(json.dumps(data))

            cv2.imshow("Hand", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

asyncio.run(send_data())
