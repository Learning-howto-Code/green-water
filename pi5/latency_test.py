#measures latency of every model in models/ and how it holds up as the frame rate goes up to 30 fps
#uses the same camera / led ring / tflite setup as inference/deploy.py
#run on the pi with: venv/bin/python pi5/latency_test.py  (add --no-camera to use a random frame)
import os
import sys
import time
import glob
import json
import argparse
import subprocess
import numpy as np
import cv2
import psutil
import tflite_runtime.interpreter as tflite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
base = os.path.join(ROOT, "models") + "/"

FPS_STEPS = [1, 5, 10, 15, 20, 25, 30]
SECONDS_PER_STEP = 10
WARMUP = 10

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=SECONDS_PER_STEP, help="seconds to run at each fps step")
parser.add_argument("--no-camera", action="store_true", help="use a random frame instead of the pi camera")
parser.add_argument("--out", default=os.path.join(ROOT, "pi5", "latency_results.json"))
args = parser.parse_args()

model_paths = sorted(glob.glob(base + "*.tflite"))
if not model_paths:
    sys.exit(f"no .tflite models found in {base}")


def load_model(model_path):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return {
        "interpreter": interpreter,
        "input_details": input_details,
        "output_details": output_details
    }


picam2 = None
pixels = None
if not args.no_camera:
    from picamera2 import Picamera2
    import board
    import neopixel_spi as neopixel
    picam2 = Picamera2()
    config = picam2.create_video_configuration(main={"size": (224, 224)}, buffer_count=4)
    picam2.configure(config)
    picam2.start()

    #sets up led ring
    pixels = neopixel.NeoPixel_SPI(
        board.SPI(), 24, brightness=0.2, auto_write=False, pixel_order=neopixel.GRB
    )
    pixels.fill((220, 240, 120))
    pixels.show()


def take_pic():
    if picam2 is None:
        frame = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    else:
        frame = picam2.capture_array()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #the pi cam takes in BGR
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img


def make_input(model, img, old):
    # models with 6 channels take the image plus the diff to the last frame
    channels = model["input_details"][0]["shape"][-1]
    if channels == 6:
        return np.concatenate([img, cv2.absdiff(old, img)], axis=-1)
    return img


def invoke(model, arr):
    interpreter = model["interpreter"]
    interpreter.set_tensor(model["input_details"][0]["index"], arr)
    interpreter.invoke()
    return float(interpreter.get_tensor(model["output_details"][0]["index"]).flat[0])


def stats(ms):
    ms = np.array(ms)
    return {
        "mean": float(ms.mean()),
        "p50": float(np.percentile(ms, 50)),
        "p95": float(np.percentile(ms, 95)),
        "p99": float(np.percentile(ms, 99)),
        "max": float(ms.max())
    }


def hardware_data():
    cpu_temp = subprocess.check_output(["vcgencmd", "measure_temp"]).decode("UTF-8").strip()
    throttled = subprocess.check_output(["vcgencmd", "get_throttled"]).decode("UTF-8").strip() #non zero = pi is throttling
    return cpu_temp, throttled


def run_step(models, fps):
    # runs the full capture -> preprocess -> inference loop at a fixed fps, models is a list of loaded models
    period = 1 / fps
    n_frames = max(int(args.seconds * fps), 1)
    old = take_pic()
    capture_ms, infer_ms, total_ms = [], [], []
    late = 0
    starts = []
    psutil.cpu_percent(interval=None)
    start = time.perf_counter()
    for n in range(n_frames + WARMUP):
        if n == WARMUP:
            start = time.perf_counter() # warmup frames not counted
            late = 0
        deadline = start + (n - WARMUP) * period if n >= WARMUP else None
        if deadline is not None:
            wait = deadline - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        t0 = time.perf_counter()
        img = take_pic()
        t1 = time.perf_counter()
        for model in models:
            invoke(model, make_input(model, img, old))
        t2 = time.perf_counter()
        old = img
        if n >= WARMUP:
            starts.append(t0)
            capture_ms.append((t1 - t0) * 1000)
            infer_ms.append((t2 - t1) * 1000)
            total_ms.append((t2 - t0) * 1000)
            if (t2 - t0) > period:
                late += 1 # frame took longer than its time slot
    elapsed = (starts[-1] - starts[0]) if len(starts) > 1 else period
    cpu = psutil.cpu_percent(interval=None)
    temp, throttled = hardware_data()
    return {
        "target_fps": fps,
        "achieved_fps": (len(starts) - 1) / elapsed if len(starts) > 1 else fps,
        "late_frames_pct": 100 * late / n_frames,
        "capture_ms": stats(capture_ms),
        "inference_ms": stats(infer_ms),
        "total_ms": stats(total_ms),
        "cpu_percent": cpu,
        "cpu_temp": temp,
        "throttled": throttled
    }


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'fps':>4} {'achieved':>9} {'late%':>6} {'infer p50':>10} {'infer p95':>10} {'total p95':>10} {'total max':>10} {'cpu%':>5}  temp / throttled")
    for r in rows:
        print(f"{r['target_fps']:>4} {r['achieved_fps']:>9.1f} {r['late_frames_pct']:>6.1f} "
              f"{r['inference_ms']['p50']:>10.1f} {r['inference_ms']['p95']:>10.1f} "
              f"{r['total_ms']['p95']:>10.1f} {r['total_ms']['max']:>10.1f} {r['cpu_percent']:>5.0f}  {r['cpu_temp']} / {r['throttled']}")


def camera_latency(n=200):
    # capture_array time, time between frames, and frame age (now - sensor timestamp) when libcamera reports it
    capture_ms, gap_ms, age_ms = [], [], []
    last = None
    for i in range(n + WARMUP):
        t0 = time.perf_counter()
        request = picam2.capture_request()
        t1 = time.perf_counter()
        ts = request.get_metadata().get("SensorTimestamp")
        now_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        frame = request.make_array("main")
        request.release()
        t2 = time.perf_counter()
        if i >= WARMUP:
            capture_ms.append((t2 - t0) * 1000)
            if last is not None:
                gap_ms.append((t1 - last) * 1000)
            if ts:
                age_ms.append((now_ns - ts) / 1e6)
        last = t1
    out = {"capture_ms": stats(capture_ms), "frame_gap_ms": stats(gap_ms), "camera_fps": 1000 / float(np.mean(gap_ms))}
    if age_ms and 0 <= np.median(age_ms) < 1000: # ignore if the clocks don't line up
        out["frame_age_ms"] = stats(age_ms)
    return out


results = {}
try:
    if picam2 is not None:
        print("camera latency, 200 frames")
        results["camera"] = camera_latency()
        c = results["camera"]
        print(f"  capture_array  mean {c['capture_ms']['mean']:.1f}  p95 {c['capture_ms']['p95']:.1f}  max {c['capture_ms']['max']:.1f} ms")
        print(f"  frame gap      mean {c['frame_gap_ms']['mean']:.1f}  p95 {c['frame_gap_ms']['p95']:.1f}  max {c['frame_gap_ms']['max']:.1f} ms  ({c['camera_fps']:.1f} fps)")
        if "frame_age_ms" in c:
            print(f"  frame age when received (sensor timestamp -> python)  mean {c['frame_age_ms']['mean']:.1f}  p95 {c['frame_age_ms']['p95']:.1f}  max {c['frame_age_ms']['max']:.1f} ms")
        print()
    # raw invoke latency per model, no camera or pacing
    print("raw invoke latency (ms), 200 runs each")
    raw_img = take_pic()
    for path in model_paths:
        name = os.path.basename(path)
        model = load_model(path)
        arr = make_input(model, raw_img, take_pic())
        for _ in range(WARMUP):
            invoke(model, arr)
        ms = []
        for _ in range(200):
            t0 = time.perf_counter()
            invoke(model, arr)
            ms.append((time.perf_counter() - t0) * 1000)
        results[name] = {"raw_invoke_ms": stats(ms), "input_shape": model["input_details"][0]["shape"].tolist()}
        s = results[name]["raw_invoke_ms"]
        print(f"  {name:<28} mean {s['mean']:.1f}  p50 {s['p50']:.1f}  p95 {s['p95']:.1f}  p99 {s['p99']:.1f}  max {s['max']:.1f}")

    # each model alone, then all together (what deploy.py runs), at increasing fps
    runs = [(os.path.basename(p), [load_model(p)]) for p in model_paths]
    runs.append(("ALL MODELS", [load_model(p) for p in model_paths]))
    for name, models in runs:
        rows = []
        for fps in FPS_STEPS:
            rows.append(run_step(models, fps))
        print_table(f"{name} - capture + preprocess + inference at fixed fps", rows)
        results.setdefault(name, {})["fps_steps"] = rows

    with open(args.out, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nsaved {args.out}")
except KeyboardInterrupt:
    pass
finally:
    if picam2 is not None:
        picam2.stop()
    if pixels is not None:
        pixels.fill((0, 0, 0))
        pixels.show()
