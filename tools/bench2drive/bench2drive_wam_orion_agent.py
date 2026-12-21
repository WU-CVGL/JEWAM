"""JEWAM with ORION route commands and PID; 2 Hz history, 20 Hz control."""

import base64
import json
import math
import os
from collections import deque
from urllib.request import Request, urlopen

import carla
import cv2
import numpy as np
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from orion_planner import RoutePlanner
from orion_pid_controller import PIDController

COMMAND = {1: 0, 3: 1, 2: 2, -1: 3, 5: 4, 6: 5, 4: 6}
EARTH_RADIUS_M = 6378137.0


def get_entry_point():
    return "JewamOrionAgent"


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class JewamOrionAgent(AutonomousAgent):
    def setup(self, path_to_conf_file):
        self.track = Track.SENSORS
        self.url = os.environ.get("JEWAM_INFER_URL", "http://127.0.0.1:8765")
        self.history = deque(maxlen=4)
        self.first_frame = None
        self.route_planner = None
        self.pidcontroller = PIDController()
        self.prediction = None
        self.target_speed = 0.0
        self.gps_origin = None
        self.position = None
        self.last_timestamp = None
        self.route_target = None
        self.current_command = None
        self.prediction_timestamp = None

    def sensors(self):
        return [
            {
                "type": "sensor.camera.rgb",
                "x": 0.80,
                "y": 0.0,
                "z": 1.60,
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "width": 1600,
                "height": 900,
                "fov": 70,
                "id": "CAM_FRONT",
            },
            {"type": "sensor.other.gnss", "x": -1.4, "y": 0.0, "z": 0.0, "id": "GPS"},
            {
                "type": "sensor.other.imu",
                "x": -1.4,
                "y": 0.0,
                "z": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "yaw": 0.0,
                "id": "IMU",
            },
            {"type": "sensor.speedometer", "reading_frequency": 10, "id": "SPEED"},
        ]

    def _xy(self, gps):
        lat, lon = (
            (float(gps["lat"]), float(gps["lon"]))
            if isinstance(gps, dict)
            else (float(gps[0]), float(gps[1]))
        )
        if self.gps_origin is None:
            self.gps_origin = (lat, lon)
            # Use ORION's projection in a local frame; no simulator pose is read.
            self.route_planner = RoutePlanner(4.0, 50.0, lat_ref=lat, lon_ref=lon)
            self.route_planner.set_route(self._global_plan, True)
        return self.route_planner.gps_to_location(np.array([lat, lon])) * [1, -1]

    def _estimate_xy(self, gps, yaw, speed, timestamp):
        gps_xy = self._xy(gps)
        if self.position is None:
            self.position = gps_xy.copy()
        else:
            dt = np.clip(timestamp - self.last_timestamp, 0.0, 0.2)
            self.position += speed * dt * np.array([math.cos(yaw), math.sin(yaw)])
            # GNSS noise is roughly metre scale; blend slowly into speed/heading odometry.
            self.position += 0.02 * (gps_xy - self.position)
        self.last_timestamp = timestamp
        return self.position.copy()

    def _command(self, xy):
        (_, current), (near_node, _) = self.route_planner.run_step(xy * [1, -1])
        self.route_target = near_node * [1, -1]
        value = current.value
        self.current_command = value
        if value not in COMMAND:
            raise ValueError("unsupported RoadOption {}".format(value))
        return np.eye(7, dtype=np.float32)[COMMAND[value]]

    def _request_prediction(self):
        samples = list(self.history)
        xy = np.stack([s["xy"] for s in samples])
        yaw = np.array([s["yaw"] for s in samples])
        poses = np.zeros((4, 7), dtype=np.float32)
        poses[:, :2] = (xy - xy[0]) @ rotation(yaw[0])
        delta_yaw = np.array([wrap(y - yaw[0]) for y in yaw])
        poses[:, 5] = np.sin(delta_yaw / 2)
        poses[:, 6] = np.cos(delta_yaw / 2)
        current_yaw = yaw[-1]
        velocities = []
        accelerations = []
        for s in samples:
            rot = rotation(s["yaw"] - current_yaw)
            velocities.append(rot @ [s["speed"], 0.0])
            accelerations.append(rot @ s["acceleration"])
        payload = {
            "images": [s["image"] for s in samples],
            "ego_pose": poses.tolist(),
            "ego_velocity": np.asarray(velocities).tolist(),
            "ego_acceleration": np.asarray(accelerations).tolist(),
            "driving_command": [s["command"].tolist() for s in samples],
        }
        request = Request(
            self.url + "/infer",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            trajectory = np.asarray(json.load(response)["trajectory"], dtype=np.float64)
        if trajectory.shape != (8, 3) or not np.isfinite(trajectory).all():
            raise ValueError("invalid model trajectory")
        self.prediction = trajectory[:, :2] @ rotation(current_yaw).T + xy[-1]

    def run_step(self, input_data, timestamp):
        frame, image = input_data["CAM_FRONT"]
        gps = input_data["GPS"][1]
        imu = input_data["IMU"][1]
        speed = float(input_data["SPEED"][1]["speed"])
        yaw = wrap(math.pi / 2 - float(imu[-1]))
        xy = self._estimate_xy(gps, yaw, speed, timestamp)
        # Match ORION: advance the route at every simulator tick using GNSS.
        command = self._command(self._xy(gps))
        if self.first_frame is None:
            self.first_frame = frame
        if (frame - self.first_frame) % 10 == 0:
            ok, jpg = cv2.imencode(
                ".jpg", image[:, :, :3], [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if not ok:
                raise ValueError("camera JPEG encoding failed")
            self.history.append(
                {
                    "image": base64.b64encode(jpg).decode("ascii"),
                    "xy": xy,
                    "yaw": yaw,
                    "speed": speed,
                    "acceleration": np.array([imu[0], -imu[1]], dtype=np.float64),
                    "command": command,
                }
            )
            if len(self.history) == 4:
                self._request_prediction()
                self.prediction_timestamp = timestamp
        if self.prediction is None:
            return carla.VehicleControl(brake=1.0)
        # Keep the 0.5 s waypoint timing as the vehicle advances between predictions.
        elapsed = timestamp - self.prediction_timestamp
        times = np.arange(1, 9) * 0.5
        world = np.column_stack([np.interp(times + elapsed, times, self.prediction[:, k]) for k in range(2)])
        local = (world - xy) @ rotation(yaw)
        target = (self.route_target - xy) @ rotation(yaw)
        # JEWAM x-forward/y-left -> ORION x-right/y-forward.
        waypoints = np.column_stack([-local[:, 1], local[:, 0]])
        pid_target = np.array([-target[1], target[0]])
        steer, throttle, brake, metadata = self.pidcontroller.control_pid(waypoints, np.float64(speed), pid_target)
        if brake < 0.05:
            brake = 0.0
        if throttle > brake:
            brake = 0.0
        if speed > 5:
            throttle = 0.0
        control = carla.VehicleControl(steer=float(steer), throttle=float(throttle), brake=float(brake))
        self.target_speed = metadata['desired_speed']
        if (frame - self.first_frame) % 10 == 0:
            print(
                "JEWAM_CONTROL xy={} target={} speed={:.2f} desired={:.2f} steer={:.3f} throttle={:.3f} brake={:.3f}".format(
                    np.round(xy, 2).tolist(),
                    np.round(target, 2).tolist(),
                    speed,
                    self.target_speed,
                    control.steer,
                    control.throttle,
                    control.brake,
                ),
                flush=True,
            )
            print('JEWAM_ORION ' + json.dumps(dict(command_road=self.current_command, command7=command.tolist(), route_remaining=len(self.route_planner.route), first_xy=local[0].tolist(), speed=speed, desired_speed=self.target_speed)), flush=True)
        return control
