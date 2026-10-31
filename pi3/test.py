from datetime import datetime
import neopixel_spi as neopixel # type: ignore
import board
from picamera2 import Picamera2
import cv2 as cv
import time
from libcamera import controls # type: ignore
import zmq
import numpy as np

context = zmq.Context()
socket = context.socket(zmq.REQ)
socket.connect("ipc:///tmp/if_water_camera")
    


time.sleep(1)
for i in range(50):
    socket.send_string(f"need image")
    jpg, stamp = socket.recv_multipart()
    stamp = stamp.decode()
    print(stamp)
    jpg = np.frombuffer(jpg, np.uint8)
    jpg = cv.imdecode(jpg, cv.IMREAD_COLOR)
    if jpg is None:
        print(f"decode failed for {stamp}")
        continue
    time.sleep(.5)