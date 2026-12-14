"""Run paired approaches and write the clearance traces for the lab."""
from collections import deque
import csv
import json
from time import perf_counter
from urllib.request import Request, urlopen

import mujoco
from aisle import Aisle, OUTPUT
from models import load_model, predict


def trial(name, delay_ms, drive, classify):
    sim = Aisle()
    data = sim.data
    replies = deque()
    stopped = contact = guard = False
    rows = []
    first_stop = None
    for tick in range(800):  # 4 simulated seconds at a 5 ms physics timestep
        if tick % 10 == 0:  # 20 camera frames per simulated second
            blocked, measured_ms = classify(tick, sim.frame())
            ready = data.time + (delay_ms + measured_ms) / 1000
            replies.append((ready, tick, blocked))
        while replies and replies[0][0] <= data.time + 1e-9:
            _, frame_id, blocked = replies.popleft()
            if blocked and not stopped:
                first_stop = (frame_id * sim.model.opt.timestep, data.time)
                stopped = True
        front = float(data.sensor("front").data[0])
        guard |= 0 <= front < .20
        data.ctrl[:] = (0, 0) if guard else drive(stopped)
        mujoco.mj_step(sim.model, data)
        contact |= any(sim.pallet in (c.geom1, c.geom2) for c in data.contact)
        # Distance between the front of the chassis and the near pallet face.
        clearance = sim.model.geom_pos[sim.pallet, 0] - .15 - (data.body("robot").xpos[0] + .20)
        rows.append((name, float(data.time), float(clearance), float(data.ctrl[0])))
    capture, action = first_stop if first_stop else (None, None)
    event = "no blocked frame" if capture is None else f"blocked frame {capture:.3f} s, accepted {action:.3f} s"
    print(f"{name}: {event}; "
          f"final clearance {rows[-1][2]:.3f} m; guard {guard}; contact {contact}")
    return rows


def compare(drive, delay_ms=100, remote=None, prefix="trial"):
    if not 0 <= delay_ms <= 2000:
        raise ValueError("Choose a delay between 0 and 2000 ms.")
    parameters = load_model()

    def local(frame_id, frame):
        return predict(frame, *parameters), 0.

    left = trial("local", 0, drive, local)
    right = trial("remote", delay_ms, drive, remote or local)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / (prefix + ".csv")).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "sim_s", "clearance_m", "left_target_rad_s"])
        writer.writerows(left + right)
    plot(left, right, OUTPUT / (prefix + ".svg"))
    print(f"Extra travel: {100*(left[-1][2]-right[-1][2]):.1f} cm. Open output/{prefix}.svg")


def plot(left, right, path):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="360" viewBox="0 0 720 360">',
             '<rect width="720" height="360" fill="#fbf8ef"/>',
             '<g font-family="sans-serif" fill="#122e3b">',
             '<text x="55" y="27" font-size="18">Pallet clearance (m)</text>']
    for metre in (0, .5, 1, 1.5, 2):
        y = 282 - metre * 115
        parts.append(f'<path d="M58 {y}h625" stroke="#cdd8d8"/><text x="18" y="{y+4}">{metre:g}</text>')
    for sec in range(5):
        parts.append(f'<text x="{58+sec*156}" y="304">{sec}</text>')
    for rows, color in [(left, "#086f70"), (right, "#c06422")]:
        points = " ".join(f"{58+156*t:.1f},{282-115*d:.1f}" for _, t, d, _ in rows)
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/>')
    parts += ['<text x="55" y="337">Simulation time (s)</text>',
              '<text x="395" y="337" fill="#086f70">Local</text>',
              '<text x="490" y="337" fill="#aa4915">Delayed / remote</text></g></svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


def http_prediction(frame_id, frame):
    payload = json.dumps({"id": frame_id, "pixels": frame.ravel().tolist()}).encode()
    request = Request("http://127.0.0.1:8765/classify", data=payload,
                      headers={"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(request, timeout=3) as response:
        reply = json.load(response)
    if reply["id"] != frame_id:
        raise ValueError("The reply belongs to another frame.")
    return reply["blocked"], (perf_counter() - start) * 1000
