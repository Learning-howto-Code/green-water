import zmq
import time
import gpiozero
import board
import neopixel_spi as neopixel # type: ignore
from picamera2 import Picamera2
import cv2 as cv
from datetime import datetime
import signal, sys
#uses GPIO23(16)
# solenoid= gpiozero.LED(16)
# solenoid.on()
# solenoid.off()


#keep these the same in pi3/send_img.py and pi5/send_img.py, except AnalogueGain, so the images match for training
#auto exposure and white balance are off because each camera would pick its own values
LIGHT_BRIGHTNESS = 0.2
CAMERA_CONTROLS = {
    "AeEnable": False, "ExposureTime": 32876,
    "AnalogueGain": 10.7, # lower than the pi5's 16 because this pipe reflects more light
    "AwbEnable": False, "ColourGains": (2.81, 1.42),
}

#sets up neopixel ring
pixels = neopixel.NeoPixel_SPI(
    board.SPI(), 24, brightness=LIGHT_BRIGHTNESS, auto_write=False, pixel_order=neopixel.GRB
)
pixels.fill((220, 240, 120))
pixels.show()

time.sleep(1)
#sets up camera
tuning = Picamera2.load_tuning_file("imx708_wide.json")
Picamera2.find_tuning_algo(tuning, "rpi.contrast")["ce_enable"] = 0 # no per-scene contrast
picam2 = Picamera2(tuning=tuning)
config = picam2.create_video_configuration(main={"size": (640, 360)}, buffer_count=4, controls=CAMERA_CONTROLS)
picam2.configure(config)
picam2.start()
time.sleep(1)
ctx=zmq.Context()
sock=ctx.socket(zmq.REP)#answers when pi asks
sock.bind("tcp://*:5555")
sock.bind("ipc:///tmp/if_water_camera")

time.sleep(1)#must wait for everything to start up, otherwise colors are wonky

def take_img():# sends image and time
    img = picam2.capture_array()
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    img = cv.rotate(img, cv.ROTATE_180)
    success, jpg = cv.imencode('.jpg', img)
    stamp = str(datetime.now().strftime("%H-%M-%S-%f")[:-3])
    return img, stamp
# open ranges from 135-145
#closed ranges from 235-238
def valve_check():
    img, stamp =take_img()
    img = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    mean = cv.mean(img[0:55, 300:375])[0]
    if mean >235:
        valve_true = "closed"
    elif mean<145:
        valve_true = "open"
    else:
        valve_true="Error"
    return valve_true
timer = time.monotonic()
# def move_valve(state):# sends string
#     valve_true = valve_check()
#     if (time.monotonic()) - timer > (4*60*60):
#         # valve needs to close
#         solenoid.off()
#         state = "closed" 
#     if state == "open" and valve_true == "closed":
#         solenoid.on()
#         state="open"
#     if state == "closed" and valve_true =="open":
#         solenoid.off()
#         state="closed"
#     time.sleep(1)
#     valve_true = valve_check()
#     if valve_true != state:
#         sock.send_string(f"Error {valve_true}")
#         return f"Error {valve_true}"
#     else:
#         sock.send_string(valve_true)
#         return valve_true
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so `kill`/systemd stop still runs finally
try:
    while True:
        message = sock.recv().decode()#waits for request
        if "image" in message:
            img, stamp = take_img()
            success, jpg = cv.imencode('.jpg', img)
            sock.send_multipart([jpg.tobytes(), stamp.encode()])
        # if "open"in message or "closed" in message:
        #     move_valve(message)
        # time.sleep(.5)
        
finally:
    sock.close(linger=0)
    ctx.term()
    picam2.close()
    pixels.deinit()
    # solenoid.off()




