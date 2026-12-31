"""Web page that shows both Pi cameras, records water images and syncs them to the Mac.

Run on the Pi 5 from the repo root: venv/bin/python3 recorder/app.py
"""
import logging
import shutil
import subprocess
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import zmq
from flask import Flask, Response, abort, jsonify, request, send_file

SOURCES = {
    "kitchen-sink": "Kitchen sink",
    "bathroom-sink": "Bathroom sink",
    "shower": "Shower",
    "urine": "Urine",
    "feces": "Feces",
}
RECORDINGS = Path.home() / "water-recordings"  # one folder of zips per source
STAGING = RECORDINGS / ".staging"  # images waiting to be zipped

FPS = 10
MAC = "jakehopkins@100.92.80.61"
MAC_DIR = "Downloads/if_water/water-recordings"  # in the Mac's home folder

HERE = Path(__file__).resolve().parent
# This key has no passphrase. The Mac's authorized_keys limits it to the rsync command that
# receives files into MAC_DIR, so changing MAC_DIR or the rsync options means updating it there.
SSH = ["ssh", "-i", str(Path.home() / ".ssh/water_sync"), "-o", "IdentitiesOnly=yes",
       "-o", "IdentityAgent=none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "ServerAliveInterval=10"]
RSYNC = ["rsync", "-rt", "--partial", "--timeout=60", "-e", " ".join(SSH)]

app = Flask(__name__)
lock = threading.Lock()
status = {"busy": False, "error": False, "message": "Ready", "ends_at": None}


def set_status(message, busy=True, error=False, ends_at=None):
    status.update(message=message, busy=busy, error=error, ends_at=ends_at)


def start_job(job, *args):
    """Runs job in the background unless another one is running."""
    with lock:
        if status["busy"]:
            return jsonify(error="Already busy"), 409
        set_status("Starting…")

    def run():
        try:
            message, error = job(*args)
        except Exception as e:
            app.logger.exception("job failed")
            message, error = str(e), True
        set_status(message, busy=False, error=error)

    threading.Thread(target=run, daemon=True).start()
    return jsonify(status)


def pi3_address():
    """Returns the Pi 3's Ethernet address, or its Tailscale one if the cable is unplugged."""
    try:
        plugged_in = Path("/sys/class/net/eth0/carrier").read_text().strip() == "1"
    except OSError:  # eth0 is turned off
        plugged_in = False
    return "tcp://10.10.10.2:5555" if plugged_in else "tcp://100.72.46.73:5555"


class Camera:
    """Gets images from the send_img.py script that owns a Pi's camera."""

    def __init__(self, name, get_address):
        self.name = name
        self.get_address = get_address  # called before each request, because it can change
        self.lock = threading.Lock()
        self.jpg = None
        self.received_at = float("-inf")
        self.address = None
        self.socket = None

    def connect(self, address):
        if self.socket:
            self.socket.close()
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, 5000)  # the Pi 5's light takes 2 s to settle
        # Allow a new request after one times out, and ignore the late reply.
        self.socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
        # After replugging, a first attempt can go out over Wi-Fi and hang. Give up and retry.
        self.socket.setsockopt(zmq.CONNECT_TIMEOUT, 1000)
        self.socket.connect(address)
        self.address = address

    def get_image(self, max_age=0):
        """Returns a JPEG, reusing the last one if it is under max_age seconds old."""
        with self.lock:
            if time.monotonic() - self.received_at >= max_age:
                address = self.get_address()
                if address != self.address:
                    self.connect(address)
                # send_img.py's timestamp is unused: the Pi 3's clock is off.
                self.socket.send_string("need image")
                self.jpg, _ = self.socket.recv_multipart()
                self.received_at = time.monotonic()
            return self.jpg


CAMERAS = {
    "pi5": Camera("Pi 5", lambda: "ipc:///tmp/if_water_camera"),
    "pi3": Camera("Pi 3", pi3_address),
}


def record_camera(pi, folder, start, seconds):
    for i in range(seconds * FPS):
        if time.monotonic() > start + (i + 1) / FPS:
            continue  # this image's time passed while waiting for a reply
        time.sleep(max(0, start + i / FPS - time.monotonic()))
        try:
            jpg = CAMERAS[pi].get_image()
        except zmq.Again:
            continue
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
        (folder / f"{stamp}_{pi}.jpg").write_bytes(jpg)


def record(source, minutes):
    seconds = minutes * 60
    set_status("Starting the cameras…")
    live, skipped = [], []
    for pi, camera in CAMERAS.items():
        try:
            camera.get_image()
            live.append(pi)
        except zmq.Again:
            skipped.append(camera.name)
    if not live:
        raise RuntimeError("No camera is sending images. Is send_img.py running on the Pis?")

    name = f"{source}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    staging = STAGING / name
    for pi in live:
        (staging / pi).mkdir(parents=True)

    # From here on, keep whatever was recorded and report what went wrong.
    problems = [f"Skipped the {camera}: it was not sending images" for camera in skipped]
    note = "".join(f" (skipping the {camera}, no images)" for camera in skipped)
    set_status(f"Recording {SOURCES[source].lower()}{note}", ends_at=time.time() + seconds)
    start = time.monotonic()
    with ThreadPoolExecutor() as pool:
        jobs = {pi: pool.submit(record_camera, pi, staging / pi, start, seconds) for pi in live}
    for pi, job in jobs.items():
        if job.exception():
            app.logger.error("%s recording failed", pi, exc_info=job.exception())
            problems.append(f"{CAMERAS[pi].name} stopped early: {job.exception()}")

    set_status("Zipping…")
    counts = {}
    partial = STAGING / f"{name}.zip"
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as z:  # JPEGs do not compress
        for pi in live:
            images = sorted((staging / pi).glob("*.jpg"))
            counts[pi] = len(images)
            for image in images:
                z.write(image, f"{name}/{pi}/{image.name}")
    folder = RECORDINGS / source
    folder.mkdir(exist_ok=True)
    partial.rename(folder / partial.name)
    shutil.rmtree(staging)

    for pi, count in counts.items():
        if count < seconds * FPS:
            problems.append(f"The {CAMERAS[pi].name} missed {seconds * FPS - count} images")
    totals = ", ".join(f"{count} images from the {CAMERAS[pi].name}" for pi, count in counts.items())
    saved = f"Saved {name}.zip ({totals})"
    return ". ".join([saved, *problems]), bool(problems)


def sync(folders):
    set_status("Syncing to your Mac…")
    result = subprocess.run(
        [*RSYNC, *[str(RECORDINGS / f) for f in folders], f"{MAC}:{MAC_DIR}/"],
        capture_output=True, text=True)
    if "Permission denied (" in result.stderr:
        raise RuntimeError("The Mac refused the sync key. Check that the water-recorder line is "
                           "in ~/.ssh/authorized_keys on the Mac")
    if result.returncode:
        lines = result.stderr.strip().splitlines() or ["unknown error"]
        raise RuntimeError(f"Mac sync: {lines[0]}")
    names = ", ".join(SOURCES[f].lower() for f in folders)
    return f"Synced {names} to ~/{MAC_DIR} on your Mac", False


@app.get("/")
def index():
    return send_file(HERE / "index.html")


@app.get("/status")
def get_status():
    folders = [
        {"id": s, "label": label, "zips": len(list((RECORDINGS / s).glob("*.zip")))}
        for s, label in SOURCES.items()
    ]
    ends_at = status["ends_at"]
    seconds_left = max(0, round(ends_at - time.time())) if ends_at else None
    return jsonify({**status, "seconds_left": seconds_left, "folders": folders})


@app.get("/frame/<pi>")
def get_frame(pi):
    if pi not in CAMERAS:
        abort(404)
    try:
        # Sharing recent images lets viewers watch without slowing down a recording.
        jpg = CAMERAS[pi].get_image(max_age=1.2 / FPS)
    except zmq.Again:
        abort(503)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/record")
def post_record():
    body = request.get_json()
    source, minutes = body.get("source"), body.get("minutes")
    if source not in SOURCES or minutes not in range(1, 11):
        return jsonify(error="Pick a water source and 1 to 10 minutes"), 400
    return start_job(record, source, int(minutes))


@app.post("/sync")
def post_sync():
    folders = request.get_json().get("folders")
    if not folders or any(f not in SOURCES or not (RECORDINGS / f).is_dir() for f in folders):
        return jsonify(error="Pick at least one folder that has recordings"), 400
    return start_job(sync, folders)


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # the feeds make 20 requests a second
    app.run(host="0.0.0.0", port=5001)
