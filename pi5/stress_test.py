#loops every model in models/ flat out on N worker processes (one per core) and logs latency, temp, clock, throttling and fan rpm over time
#frames come from the pi camera (same setup as inference/deploy.py): the main process captures and the workers always infer on the latest frame
#add --no-camera to use a random frame instead, so it can run while the camera is in use elsewhere
#run on the pi with: venv/bin/python pi5/stress_test.py  (default 60 minutes, 4 workers)
import os
import sys
import csv
import time
import glob
import argparse
import threading
import subprocess
import multiprocessing as mp
import numpy as np
import cv2
import psutil
import tflite_runtime.interpreter as tflite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
base = os.path.join(ROOT, "models") + "/"

parser = argparse.ArgumentParser()
parser.add_argument("--no-camera", action="store_true", help="use a random frame instead of the pi camera")
parser.add_argument("--minutes", type=float, default=60)
parser.add_argument("--workers", type=int, default=4, help="processes running the model loop, one per core")
parser.add_argument("--interval", type=float, default=10, help="seconds between log rows")
parser.add_argument("--out", default=os.path.join(ROOT, "pi5", "stress_log.csv"))
args = parser.parse_args()

model_paths = sorted(glob.glob(base + "*.tflite"))
if not model_paths:
    sys.exit(f"no .tflite models found in {base}")
names = [os.path.basename(p) for p in model_paths]


FRAME_SHAPE = (1, 224, 224, 3)
frame_buf = mp.Array("f", int(np.prod(FRAME_SHAPE)), lock=False) # latest preprocessed camera frame, shared with the workers
frame_lock = mp.Lock()
frame_ready = mp.Event()


def worker(q, stop):
    # same preprocessing shape as latency_test.py: 3 channel image, or image + diff for 6 channel models
    models = []
    for path in model_paths:
        interpreter = tflite.Interpreter(model_path=path, num_threads=1)
        interpreter.allocate_tensors()
        models.append((interpreter, interpreter.get_input_details()[0], interpreter.get_output_details()[0]))
    shared = np.frombuffer(frame_buf, dtype="float32").reshape(FRAME_SHAPE)
    frame_ready.wait()
    img = shared.copy()
    old = img
    batch = [[] for _ in models]
    last_send = time.perf_counter()
    while not stop.is_set():
        with frame_lock:
            new = shared.copy()
        old, img = img, new # diff is to the last frame this worker saw
        for i, (interpreter, inp, out) in enumerate(models):
            arr = np.concatenate([img, np.abs(old - img)], axis=-1) if inp["shape"][-1] == 6 else img
            t0 = time.perf_counter()
            interpreter.set_tensor(inp["index"], arr)
            interpreter.invoke()
            interpreter.get_tensor(out["index"])
            batch[i].append((time.perf_counter() - t0) * 1000)
        if time.perf_counter() - last_send > 1:
            q.put(batch)
            batch = [[] for _ in models]
            last_send = time.perf_counter()


def vcgencmd(*a):
    return subprocess.check_output(["vcgencmd", *a]).decode("UTF-8").strip()


def fan_rpm():
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        f = os.path.join(d, "fan1_input")
        if os.path.exists(f):
            return int(open(f).read())
    return -1


def hardware_data():
    temp = float(vcgencmd("measure_temp").split("=")[1].split("'")[0])
    clock_mhz = int(vcgencmd("measure_clock", "arm").split("=")[1]) / 1e6
    throttled = vcgencmd("get_throttled").split("=")[1] #non zero = pi is throttling / undervolt
    return temp, clock_mhz, throttled


frames_captured = 0


def capture_loop(picam2, stop):
    # grabs frames as fast as the camera delivers them (30 fps) and publishes the latest to the workers
    global frames_captured
    shared = np.frombuffer(frame_buf, dtype="float32").reshape(FRAME_SHAPE)
    while not stop.is_set():
        frame = picam2.capture_array()
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #the pi cam takes in BGR
        img = cv2.resize(img, (224, 224))
        img = np.expand_dims(img.astype("float32") / 255.0, axis=0)
        with frame_lock:
            shared[:] = img
        frames_captured += 1
        frame_ready.set()


if __name__ == "__main__":
    q = mp.Queue()
    stop = mp.Event()
    procs = [mp.Process(target=worker, args=(q, stop), daemon=True) for _ in range(args.workers)] # daemon so they die if the main process crashes
    for p in procs: # started before the camera so the workers don't inherit it
        p.start()

    picam2 = None
    pixels = None
    if args.no_camera:
        np.frombuffer(frame_buf, dtype="float32")[:] = np.random.rand(int(np.prod(FRAME_SHAPE)))
        frame_ready.set()
    else:
        from picamera2 import Picamera2
        import board
        import neopixel_spi as neopixel
        picam2 = Picamera2()
        picam2.configure(picam2.create_video_configuration(main={"size": (224, 224)}, buffer_count=4))
        picam2.start()

        #sets up led ring
        pixels = neopixel.NeoPixel_SPI(
            board.SPI(), 24, brightness=0.2, auto_write=False, pixel_order=neopixel.GRB
        )
        pixels.fill((220, 240, 120))
        pixels.show()
        threading.Thread(target=capture_loop, args=(picam2, stop), daemon=True).start()
        frame_ready.wait()

    header = ["elapsed_s", "temp_c", "arm_mhz", "throttled", "fan_rpm", "cpu_pct", "loops_per_s", "camera_fps"]
    for n in names:
        header += [f"{n}_p50_ms", f"{n}_p95_ms"]
    print(f"{args.workers} workers, {len(names)} models, {args.minutes:g} min -> {args.out}", flush=True)
    start = time.time()
    psutil.cpu_percent(interval=None)
    last_frames = frames_captured
    try:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            while time.time() - start < args.minutes * 60:
                window_end = time.time() + args.interval
                lat = [[] for _ in names]
                while time.time() < window_end:
                    try:
                        batch = q.get(timeout=0.5)
                    except Exception:
                        continue
                    for i, ms in enumerate(batch):
                        lat[i] += ms
                temp, mhz, throttled = hardware_data()
                row = [round(time.time() - start), temp, round(mhz), throttled, fan_rpm(),
                       psutil.cpu_percent(interval=None), round(len(lat[0]) / args.interval, 1),
                       round((frames_captured - last_frames) / args.interval, 1)]
                last_frames = frames_captured
                for ms in lat:
                    row += [round(float(np.percentile(ms, 50)), 2), round(float(np.percentile(ms, 95)), 2)] if ms else ["", ""]
                w.writerow(row)
                f.flush()
                print(f"{row[0]:>5}s {temp:5.1f}C {mhz:5.0f}MHz {throttled} fan {row[4]:>5} rpm  cpu {row[5]:>3.0f}%  {row[6]} loops/s", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        if picam2 is not None:
            picam2.stop()
        if pixels is not None:
            pixels.fill((0, 0, 0))
            pixels.show()
