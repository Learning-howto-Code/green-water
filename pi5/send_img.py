#owns the pi5 camera and light, and sends an image to any script that asks
#same system as pi3/send_img.py: connect a zmq REQ socket to one of the addresses
#below, send "need image", and get back the jpg and its time
#runs on boot as water-camera.service
import signal
import sys
import time
from datetime import datetime

import board
import cv2 as cv
import neopixel_spi as neopixel # type: ignore
import numpy as np
import zmq
from libcamera import Transform # type: ignore
from picamera2 import Picamera2 # type: ignore

LIGHT_OFF_AFTER = 30 # seconds without a request

#keep these the same in pi3/send_img.py and pi5/send_img.py, except AnalogueGain, so the images match for training
#auto exposure and white balance are off because each camera would pick its own values
LIGHT_BRIGHTNESS = 0.2
CAMERA_CONTROLS = {
    "AeEnable": False, "ExposureTime": 32876, "AnalogueGain": 16.0,
    "AwbEnable": False, "ColourGains": (2.81, 1.42),
}

def matching_tuning():
    """Returns the Pi 5's camera tuning with the Pi 3's curves, since their image processors differ."""
    tuning = Picamera2.load_tuning_file("imx708_wide.json")
    pi3 = Picamera2.load_tuning_file("imx708_wide.json", dir="/usr/share/libcamera/ipa/rpi/vc4")
    contrast, awb, shading = (Picamera2.find_tuning_algo(tuning, f"rpi.{a}") for a in ("contrast", "awb", "alsc"))
    contrast.update(Picamera2.find_tuning_algo(pi3, "rpi.contrast"), ce_enable=0) # no per-scene contrast
    awb.update(Picamera2.find_tuning_algo(pi3, "rpi.awb")) # still picks the color matrix when gains are fixed
    #corner brightening: the pi3 uses a 16x12 grid and the pi5 32x32
    pi3_shading = Picamera2.find_tuning_algo(pi3, "rpi.alsc")
    grid = np.array(pi3_shading["luminance_lut"], dtype=np.float32).reshape(12, 16)
    shading["luminance_lut"] = cv.resize(grid, (32, 32)).flatten().tolist()
    shading["luminance_strength"] = pi3_shading["luminance_strength"]
    return tuning

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)) # so systemd stop still runs finally

pixels = neopixel.NeoPixel_SPI(
    board.SPI(), 24, brightness=LIGHT_BRIGHTNESS, auto_write=False, pixel_order=neopixel.GRB
)
picam2 = Picamera2(tuning=matching_tuning())
ctx = zmq.Context()
sock = ctx.socket(zmq.REP)
light_on = False

try:
    #picamera2's "RGB888" is BGR in memory, which is what opencv expects
    #the camera is mounted upside down, and hflip+vflip rotates the image 180
    config = picam2.create_video_configuration(
        main={"size": (640, 360), "format": "RGB888"}, transform=Transform(hflip=1, vflip=1), buffer_count=4,
        controls=CAMERA_CONTROLS
    )
    picam2.configure(config)
    picam2.start()
    sock.bind("tcp://*:5555") # other machines
    sock.bind("ipc:///tmp/if_water_camera") # scripts on this pi

    while True:
        if not sock.poll(LIGHT_OFF_AFTER * 1000):
            pixels.fill((0, 0, 0))
            pixels.show()
            light_on = False
            continue
        sock.recv()
        pixels.fill((220, 240, 120))
        pixels.show() # every time, because off.py turns the ring off every hour
        if not light_on:
            time.sleep(2) # let the light settle
            light_on = True
        img = picam2.capture_array(wait=5) # if the camera hangs this raises, and systemd restarts us
        stamp = datetime.now().strftime("%H-%M-%S-%f")[:-3]
        success, jpg = cv.imencode(".jpg", img)
        sock.send_multipart([jpg.tobytes(), stamp.encode()])
finally:
    sock.close(linger=0)
    ctx.term()
    picam2.close()
    pixels.fill((0, 0, 0))
    pixels.show()
