"""Two physical SO-101 follower arms + three USB cameras, behind the same interface as the simulator.

    env = RealBimanualEnv(RealConfig.load())       # or RealConfig.mock() to test without hardware
    obs = env.observe()                             # {"global", "left", "right": uint8 images, "q": (12,)}
    env.step(q_target12)                            # safety-filtered, holds the 10 Hz rhythm

Joint convention (same as positronic's SO-101 driver, whose MJCF this project uses): calibration
records each servo's tick range while every joint is moved by hand to both mechanical stops; the
range maps linearly onto the joint limits of so101.xml. Radians therefore mean the same thing on the
real arm as in simulation.

Safety layer (always on): joint targets are kept inside the limits with a margin, each control step
may move a joint at most MAX_STEP_RAD, targets that would put the gripper or any link below the
table are refused, servo temperatures are watched, and estop() freezes both arms where they are.

Nothing here can be tested on hardware from this PC yet: tests/test_real_mock.py runs the whole
stack against the simulator ("mock" bus + rendered cameras).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..config import ROOT
from ..sim.scene import ARMS, GLOBAL_WH, JOINTS, WRIST_WH

REAL_CONFIG = ROOT / "real_robot.json"
CONTROL_PERIOD = 0.1     # s (10 Hz, as in training)
MAX_STEP_RAD = 0.15      # per joint per control step
LIMIT_MARGIN = 0.05      # rad kept away from the joint limits
MIN_TCP_Z = 0.004        # m above the table
TEMP_LIMIT_C = 60.0


@dataclass
class ArmPort:
    port: str = "/dev/ttyACM0"
    ids: list = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    mins: list = field(default_factory=lambda: [0.0] * 6)   # calibration ticks at the lower stop
    maxs: list = field(default_factory=lambda: [4095.0] * 6)


@dataclass
class RealConfig:
    mock: bool = False
    left: ArmPort = field(default_factory=lambda: ArmPort("/dev/ttyACM0"))
    right: ArmPort = field(default_factory=lambda: ArmPort("/dev/ttyACM1"))
    cameras: dict = field(default_factory=lambda: {"global": 0, "left": 2, "right": 4})  # OpenCV device indices
    global_camera_model: dict | None = None  # from tools/calibrate_camera (perception.CameraModel.to_dict)
    baudrate: int = 1_000_000

    @staticmethod
    def load(path: Path = REAL_CONFIG) -> "RealConfig":
        d = json.loads(Path(path).read_text())
        d["left"], d["right"] = ArmPort(**d["left"]), ArmPort(**d["right"])
        return RealConfig(**d)

    def save(self, path: Path = REAL_CONFIG) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def mock() -> "RealConfig":
        return RealConfig(mock=True)


# ----------------------------------------------------------------------------- servo buses
class FeetechBus:
    """Minimal STS3215 bus (Feetech protocol 0) for one arm: positions, goals, torque, temperature."""

    ADDR_TORQUE, ADDR_GOAL, ADDR_POS, ADDR_TEMP = 40, 42, 56, 63

    def __init__(self, cfg: ArmPort, baudrate: int):
        try:
            import scservo_sdk as scs  # pip install feetech-servo-sdk
        except ImportError as e:  # pragma: no cover - only with hardware
            raise RuntimeError("Install the Feetech SDK first: uv pip install feetech-servo-sdk") from e
        self.scs = scs
        self.ids = list(cfg.ids)
        self.port = scs.PortHandler(cfg.port)
        self.packet = scs.PacketHandler(0)
        if not self.port.openPort() or not self.port.setBaudRate(baudrate):
            raise RuntimeError(f"cannot open {cfg.port} at {baudrate} baud")
        self.lock = threading.Lock()

    def _sync_read(self, addr: int, n: int) -> np.ndarray:
        g = self.scs.GroupSyncRead(self.port, self.packet, addr, n)
        for i in self.ids:
            g.addParam(i)
        for _ in range(10):
            if g.txRxPacket() == self.scs.COMM_SUCCESS:
                return np.array([g.getData(i, addr, n) for i in self.ids], float)
        raise ConnectionError("servo read failed")

    def positions(self) -> np.ndarray:
        with self.lock:
            return self._sync_read(self.ADDR_POS, 2)

    def temperatures(self) -> np.ndarray:
        with self.lock:
            return self._sync_read(self.ADDR_TEMP, 1)

    def write_goals(self, ticks: np.ndarray) -> None:
        g = self.scs.GroupSyncWrite(self.port, self.packet, self.ADDR_GOAL, 2)
        for i, t in zip(self.ids, np.round(ticks).astype(int)):
            t = int(np.clip(t, 0, 4095))
            g.addParam(i, [t & 0xFF, (t >> 8) & 0xFF])
        with self.lock:
            g.txPacket()

    def torque(self, on: bool) -> None:
        with self.lock:
            for i in self.ids:
                self.packet.write1ByteTxRx(self.port, i, self.ADDR_TORQUE, int(on))

    def close(self) -> None:
        self.port.closePort()


class SimBus:
    """Stands in for one arm's servo bus, backed by the simulator (testing without hardware)."""

    def __init__(self, sim, arm: str, cal: "Calibration"):
        self.sim, self.arm, self.cal = sim, arm, cal
        self.i = ARMS.index(arm)

    def positions(self) -> np.ndarray:
        return self.cal.to_ticks(self.sim.q()[6 * self.i:6 * self.i + 6])

    def temperatures(self) -> np.ndarray:
        return np.full(6, 35.0)

    def write_goals(self, ticks: np.ndarray) -> None:
        self.sim.pending[6 * self.i:6 * self.i + 6] = self.cal.to_rad(ticks)

    def torque(self, on: bool) -> None:
        pass

    def close(self) -> None:
        pass


class Calibration:
    """Servo ticks <-> joint radians of the MJCF (linear map of the recorded tick range onto the limits)."""

    def __init__(self, mins, maxs, lo, hi):
        self.mins, self.maxs = np.asarray(mins, float), np.asarray(maxs, float)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)

    def to_rad(self, ticks):
        return self.lo + (np.asarray(ticks, float) - self.mins) / (self.maxs - self.mins) * (self.hi - self.lo)

    def to_ticks(self, rad):
        return self.mins + (np.asarray(rad, float) - self.lo) / (self.hi - self.lo) * (self.maxs - self.mins)


# ----------------------------------------------------------------------------- cameras
def _fit(img: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """Centre-crop to the target aspect ratio, then resize (nearest-area via PIL)."""
    from PIL import Image
    w, h = wh
    H, W = img.shape[:2]
    a, A = w / h, W / H
    if A > a:
        nw = int(H * a)
        img = img[:, (W - nw) // 2:(W - nw) // 2 + nw]
    else:
        nh = int(W / a)
        img = img[(H - nh) // 2:(H - nh) // 2 + nh]
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


class Cameras:
    """Three USB cameras read continuously in background threads (latest frame wins)."""

    def __init__(self, devices: dict):
        try:
            import cv2  # uv pip install opencv-python-headless
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Install OpenCV first: uv pip install opencv-python-headless") from e
        self.cv2 = cv2
        self.caps, self.frames, self.stop = {}, {}, threading.Event()
        for name, dev in devices.items():
            cap = cv2.VideoCapture(dev)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                raise RuntimeError(f"camera {name} (device {dev}) did not open")
            self.caps[name] = cap
            threading.Thread(target=self._loop, args=(name,), daemon=True).start()

    def _loop(self, name):
        while not self.stop.is_set():
            ok, f = self.caps[name].read()
            if ok:
                self.frames[name] = f[:, :, ::-1].copy()  # BGR -> RGB

    def read(self) -> dict:
        t0 = time.time()
        while len(self.frames) < len(self.caps) and time.time() - t0 < 3:
            time.sleep(0.01)
        return dict(self.frames)

    def close(self):
        self.stop.set()
        for c in self.caps.values():
            c.release()


# ----------------------------------------------------------------------------- environment
class _MockSim:
    """Simulator wrapper used in mock mode: holds pending servo goals and advances physics per step."""

    def __init__(self, seed=0):
        from ..sim.env import HOME_Q, BimanualEnv
        self.env = BimanualEnv(render_policy=True, seed=seed)
        self.env.set_q(np.concatenate([HOME_Q, HOME_Q]))
        self.pending = self.env.q()

    def q(self):
        return self.env.q()

    def advance(self):
        self.env.step(self.pending)


class RealBimanualEnv:
    def __init__(self, cfg: RealConfig, twin=None):
        from ..sim.kinematics import ArmKinematics
        from ..sim.scene import Handles, build_model
        self.cfg = cfg
        model = build_model()
        self.h = Handles(model)
        self.kin = ArmKinematics(model, self.h)
        self.twin = twin  # optional simulator mirror for the web UI (digital twin)
        lo = {a: self.h.q_lo[a] for a in ARMS}
        hi = {a: self.h.q_hi[a] for a in ARMS}
        self.cal = {a: Calibration(getattr(cfg, a).mins, getattr(cfg, a).maxs, lo[a], hi[a]) for a in ARMS}
        self.q_lo = np.concatenate([lo[a] for a in ARMS]) + LIMIT_MARGIN
        self.q_hi = np.concatenate([hi[a] for a in ARMS]) - LIMIT_MARGIN
        self.stopped = False
        self.last_temps = np.zeros(12)
        self.events: list[str] = []
        if cfg.mock:
            self.sim = _MockSim()
            self.buses = {a: SimBus(self.sim, a, self.cal[a]) for a in ARMS}
            self.cams = None
        else:
            self.sim = None
            self.buses = {a: FeetechBus(getattr(cfg, a), cfg.baudrate) for a in ARMS}
            self.cams = Cameras(cfg.cameras)
            for b in self.buses.values():
                b.torque(True)
        self._t_last = time.time()
        self.target = self.q()

    # ---------------------------------------------------------------- state
    def q(self) -> np.ndarray:
        return np.concatenate([self.cal[a].to_rad(self.buses[a].positions()) for a in ARMS])

    def tcp(self, arm: str, q12: np.ndarray | None = None) -> np.ndarray:
        q = self.q() if q12 is None else q12
        i = ARMS.index(arm)
        return self.kin.fk(arm, q[6 * i:6 * i + 6])[0]

    def observe(self) -> dict:
        if self.sim is not None:
            obs = self.sim.env.observe()
            obs["q"] = self.q()
        else:
            frames = self.cams.read()
            obs = {"global": _fit(frames["global"], GLOBAL_WH), "left": _fit(frames["left"], WRIST_WH),
                   "right": _fit(frames["right"], WRIST_WH), "q": self.q(), "raw_global": frames["global"]}
        if self.twin is not None:
            self.twin.set_q(obs["q"])
        return obs

    # ---------------------------------------------------------------- safety + control
    def safe_target(self, target: np.ndarray, q_now: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(target, float), self.q_lo, self.q_hi)
        t = q_now + np.clip(t - q_now, -MAX_STEP_RAD, MAX_STEP_RAD)
        for i, a in enumerate(ARMS):
            s = slice(6 * i, 6 * i + 6)
            tcp, _ = self.kin.fk(a, t[s])
            if tcp[2] < MIN_TCP_Z or self.kin.min_link_height(a) < 0.0:
                t[s] = q_now[s]  # would hit the table: hold this arm
                self._event(f"{a} arm: target below the table refused")
        return t

    def step(self, target12: np.ndarray) -> None:
        if self.stopped:
            return
        q_now = self.q()
        t = self.safe_target(target12, q_now)
        self.target = t
        for i, a in enumerate(ARMS):
            self.buses[a].write_goals(self.cal[a].to_ticks(t[6 * i:6 * i + 6]))
        if self.sim is not None:
            self.sim.advance()
        else:
            wait = CONTROL_PERIOD - (time.time() - self._t_last)
            if wait > 0:
                time.sleep(wait)
        self._t_last = time.time()
        self.check_temperatures()

    def check_temperatures(self) -> None:
        temps = np.concatenate([self.buses[a].temperatures() for a in ARMS])
        self.last_temps = temps
        if temps.max() > TEMP_LIMIT_C:
            self._event(f"servo temperature {temps.max():.0f} C > {TEMP_LIMIT_C:.0f} C: stopping to cool down")
            self.estop()

    def estop(self) -> None:
        """Freeze both arms where they are (goal = present position)."""
        self.stopped = True
        q = self.q()
        for i, a in enumerate(ARMS):
            self.buses[a].write_goals(self.cal[a].to_ticks(q[6 * i:6 * i + 6]))
        self._event("emergency stop")

    def release(self) -> None:
        self.stopped = False

    def _event(self, msg: str) -> None:
        self.events = (self.events + [f"{time.strftime('%H:%M:%S')} {msg}"])[-50:]

    def close(self) -> None:
        for b in self.buses.values():
            b.close()
        if self.cams is not None:
            self.cams.close()


__all__ = ["RealConfig", "ArmPort", "RealBimanualEnv", "Calibration", "JOINTS"]
