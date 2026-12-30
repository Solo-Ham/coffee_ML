"""
camera_config.py -- single source of truth for the Logitech C920 profile.
Imported by BOTH the capture script (laptop) and the robot inference code (Pi 5).

Run `python3 camera_config.py` to open the camera, apply the profile, verify it,
and print the result. If anything does not stick, it raises instead of continuing.
"""
import os
import re
import subprocess

import cv2
import numpy as np

# On the Pi, prefer the stable path, e.g.
#   export CAMERA_DEV=/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_...-video-index0
def _find_c920():
    """Return the first /dev/videoN node that belongs to a C920, or None."""
    try:
        out = subprocess.run(["v4l2-ctl", "--list-devices"],
                             capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    header = ""
    for line in out.splitlines():
        if line and not line.startswith((" ", "\t")):
            header = line
        elif line.strip().startswith("/dev/video") and "C920" in header:
            return line.strip()
    return None


# Order: CAMERA_DEV env var, then auto-detected C920, then /dev/video0.
DEV = os.environ.get("CAMERA_DEV") or _find_c920() or "/dev/video0"

PROFILE_VERSION = "c920-v3-field"
WIDTH, HEIGHT, FPS = 1920, 1080, 30

# ORDER MATTERS: the auto switches must be set before the manual values.
PROFILE = {
    "auto_exposure": 1,                    # 1 = manual mode
    "exposure_dynamic_framerate": 0,       # stop silent exposure lengthening
    "exposure_time_absolute": 4,           # 0.4 ms = 1/2500 s (field-tested in sun)
    "gain": 30,                            # field-tested start value; GainController adjusts
    "focus_automatic_continuous": 0,
    "focus_absolute": 150,                  # field-tested: sharp plant at roughly 1 m
    "white_balance_automatic": 0,
    "white_balance_temperature": 6500,
    "brightness": "default",
    "contrast": "default",
    "saturation": "default",
    "sharpness": "default",
    "backlight_compensation": 0,
    "power_line_frequency": 1,             # 1 = 50 Hz
    "zoom_absolute": "min",             # min = no digital zoom
    "pan_absolute": 0,
    "tilt_absolute": 0,
}

# Some kernels use different names for the same control.
ALIASES = {
    "white_balance_automatic": ["white_balance_automatic", "white_balance_temperature_auto"],
}

# Missing optional controls only produce a warning; anything else is fatal.
OPTIONAL = {"pan_absolute", "tilt_absolute", "zoom_absolute"}

GAIN_CTRL = {
    "target": 90,         # target median gray (field sun frames sit at 83-85)
    "deadband": 15,       # no action inside target +/- deadband
    "gain_min": 0,
    "gain_max": 200,      # CALIBRATE: just below visible grain on leaf veins
    "max_step": 12,       # largest gain change per update
    "interval_s": 0.5,    # seconds between updates
    "clip_limit_pct": 4.0,  # sky gaps clip regardless of leaf exposure
    "settle_frames": 3,   # frames to discard after each gain change
    "kp": 0.3,
}


def _run(args):
    return subprocess.run(["v4l2-ctl", "-d", DEV] + args,
                          capture_output=True, text=True)


_KV = re.compile(r"(\w+)=(-?\d+)")


def _ctrl_info():
    """Parse `v4l2-ctl --list-ctrls` into {name: {min, max, step, default, value}}."""
    info = {}
    for line in _run(["--list-ctrls"]).stdout.splitlines():
        if "0x" in line:
            info[line.split()[0]] = {k: int(v) for k, v in _KV.findall(line)}
    return info


def _get(name):
    out = _run([f"--get-ctrl={name}"]).stdout
    return out.split(":")[-1].strip()


def _same(got, want):
    # v4l2-ctl may answer "1 (Manual Mode)"; compare only the leading number.
    try:
        return int(got.split()[0]) == int(want)
    except (ValueError, IndexError):
        return False


def card_name():
    for line in _run(["--info"]).stdout.splitlines():
        if "Card type" in line:
            return line.split(":", 1)[1].strip()
    return "unknown"


RESOLVED = {}   # the actual numbers applied (filled by apply_and_verify)


def apply_and_verify(profile=None):
    """Apply every control, read it back, return a list of fatal problems.
    A value of "default" or "min" is resolved from the camera's own reported range."""
    profile = profile or PROFILE
    info = _ctrl_info()
    fatal = []
    for key, want in profile.items():
        name = next((n for n in ALIASES.get(key, [key]) if n in info), None)
        if name is None:
            if key in OPTIONAL:
                print(f"[camera] warning: optional control '{key}' not present")
            else:
                fatal.append((key, "control not found"))
            continue
        rng = info[name]
        if want in ("default", "min"):
            want = rng.get(want)
            if want is None:
                fatal.append((key, "camera did not report a default/min"))
                continue
        RESOLVED[key] = want
        _run([f"--set-ctrl={name}={want}"])
        got = _get(name)
        if not _same(got, want):
            msg = (f"wanted {want}, got {got} "
                   f"(range {rng.get('min')}..{rng.get('max')}, step {rng.get('step')})")
            if key in OPTIONAL:
                print(f"[camera] warning: '{key}' {msg}")
            else:
                fatal.append((key, msg))
    return fatal


def open_camera():
    """Open the C920, apply the profile, verify it. Raises if anything is wrong."""
    name = card_name()
    if "C920" not in name and not os.environ.get("ALLOW_ANY_CAMERA"):
        raise RuntimeError(
            f"{DEV} is '{name}', not a C920. Run `v4l2-ctl --list-devices`, "
            f"plug in the C920, or set CAMERA_DEV=/dev/videoN.")
    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at {DEV}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.read()                              # start streaming first
    apply_and_verify()
    for _ in range(30):                     # let settings take effect
        cap.read()
    fatal = apply_and_verify()              # some units reset once streaming starts
    if fatal:
        cap.release()
        raise RuntimeError(f"Camera profile not applied: {fatal}")
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if (int(w), int(h)) != (WIDTH, HEIGHT):
        cap.release()
        raise RuntimeError(f"Wrong resolution: got {int(w)}x{int(h)}")
    return cap


class GainController:
    """Keeps the shutter fixed and nudges only gain to hold median brightness."""

    def __init__(self, **overrides):
        self.p = {**GAIN_CTRL, **overrides}
        try:                                # never command a gain the camera cannot take
            r = _ctrl_info().get("gain", {})
            self.p["gain_min"] = max(self.p["gain_min"], r.get("min", self.p["gain_min"]))
            self.p["gain_max"] = min(self.p["gain_max"], r.get("max", self.p["gain_max"]))
        except Exception:
            pass
        self.gain = PROFILE["gain"]
        self.last_t = 0.0
        self.settle = 0
        self.state = "ok"                   # ok / at_max / at_min
        self.med = 0.0
        self.clip = 0.0

    def _set_gain(self, g):
        _run([f"--set-ctrl=gain={g}"])
        self.gain = g
        self.settle = self.p["settle_frames"]

    def update(self, frame, now):
        """Call on every frame. Returns True if this frame's exposure is settled."""
        if self.settle > 0:
            self.settle -= 1
            return False
        if now - self.last_t < self.p["interval_s"]:
            return True
        self.last_t = now

        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)[18:, :]   # drop top 20% (sky)
        self.med = float(np.median(g))
        self.clip = float((g >= 250).mean() * 100)

        err = self.p["target"] - self.med
        step = 0
        if self.clip > self.p["clip_limit_pct"]:
            step = -self.p["max_step"]
        elif abs(err) > self.p["deadband"]:
            # Do not brighten while highlights are already near the clip limit,
            # otherwise the loop oscillates in glossy sunlit leaves.
            if not (err > 0 and self.clip > self.p["clip_limit_pct"] * 0.5):
                step = max(-self.p["max_step"],
                           min(self.p["max_step"], round(err * self.p["kp"])))

        new = max(self.p["gain_min"], min(self.p["gain_max"], self.gain + step))
        if new == self.p["gain_max"] and err > self.p["deadband"]:
            self.state = "at_max"
        elif new == self.p["gain_min"] and err < -self.p["deadband"]:
            self.state = "at_min"
        else:
            self.state = "ok"

        if new != self.gain:
            self._set_gain(new)
            return False
        return True


if __name__ == "__main__":
    print(f"Profile {PROFILE_VERSION} on {DEV} ({card_name()})")
    cam = open_camera()
    ok, fr = cam.read()
    print("Profile applied and verified." if ok else "Applied, but no frame read.")
    print("Values applied:")
    for k, v in RESOLVED.items():
        print(f"  {k} = {v}")
    cam.release()