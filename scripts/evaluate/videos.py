"""Render cached evaluation trials as MuJoCo videos, encoded with NVENC by long-lived worker processes.

VideoRenderer queues videos and returns at once, so the caller keeps simulating while WORKERS processes render.
Each worker is this file run as a script: it renders one JSON video job per stdin line and answers on stdout.
Workers are plain subprocesses, so they never re-import the caller's main script (e.g. Isaac Lab launchers).
"""

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

MJCF = Path(__file__).resolve().parents[2] / "data" / "mujoco" / "g1" / "scene_29dof.xml"
WIDTH, HEIGHT = 1280, 720
NVENC_CONSTANT_QUALITY = ["-cq", "25", "-b:v", "0"]
WORKERS = 4


class VideoRenderer:
    """Renders queued attempts in the background; leaving the context waits for them and joins each criterion's videos.

    Cached states must stay on disk until the context is left.
    """

    def __init__(self):
        self.pool = ThreadPoolExecutor(WORKERS)
        self.thread_worker = threading.local()
        self.workers = []
        self.combined_videos = []

    def __enter__(self):
        return self

    def __exit__(self, error_type, *args):
        self.pool.shutdown(wait=error_type is None, cancel_futures=error_type is not None)
        try:
            if error_type is None:
                for renders, videos, destination in self.combined_videos:
                    for render in renders:
                        render.result()
                    concatenate_videos(videos, destination)
                    print(f"Saved {destination}", flush=True)
        finally:
            for worker in self.workers:
                worker.stdin.close()
                worker.wait()

    def render(self, raw, states, attempts, output, criterion):
        """Replay cached physical states in MuJoCo without stepping the policy: one video per attempt, then all joined."""
        if not attempts:
            return
        output = Path(output)
        origins = raw.scene.env_origins.cpu().numpy()
        jobs = [{"states": str(states.filename), "shape": states.shape, "dtype": states.dtype.str,
                 "joint_names": raw.scene["robot"].joint_names, "fps": 1 / raw.step_dt,
                 "env_id": attempt["env_id"], "origin": origins[attempt["env_id"]].tolist(),
                 "video": str(output / attempt["video"])} for attempt in attempts]
        renders = [self.pool.submit(self.render_on_worker, job) for job in jobs]
        self.combined_videos.append((renders, [Path(job["video"]) for job in jobs], output / f"{criterion}.mp4"))

    def render_on_worker(self, job):
        if not hasattr(self.thread_worker, "process"):
            self.thread_worker.process = subprocess.Popen([sys.executable, __file__], stdin=subprocess.PIPE,
                                                          stdout=subprocess.PIPE, text=True)
            self.workers.append(self.thread_worker.process)
        worker = self.thread_worker.process
        worker.stdin.write(json.dumps(job) + "\n")
        worker.stdin.flush()
        reply = worker.stdout.readline()
        if not reply:
            raise subprocess.CalledProcessError(worker.wait(), worker.args)
        print(reply, end="", flush=True)


def concatenate_videos(videos, destination):
    """Join videos with identical encoding settings without re-encoding them."""
    import imageio_ffmpeg

    playlist = destination.with_suffix(".txt")
    temporary = destination.with_suffix(".partial.mp4")
    playlist.write_text("".join(f"file '{video.resolve()}'\n" for video in videos))
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(playlist), "-c", "copy", str(temporary)], check=True)
        temporary.replace(destination)
    finally:
        playlist.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def serve_jobs():
    os.environ["MUJOCO_GL"] = "egl"
    import imageio.v2 as imageio
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(MJCF))
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    # Vertical field of view of Isaac Sim's default perspective camera at 16:9.
    model.vis.global_.fovy = 36.0
    data = mujoco.MjData(model)
    # Follow the pelvis from (1.5, 1.5, 1.5), like the task's Isaac Lab viewer.
    camera = mujoco.MjvCamera()
    camera.distance = math.sqrt(3) * 1.5
    camera.azimuth = 225.0
    camera.elevation = -math.degrees(math.asin(1 / math.sqrt(3)))
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        for line in sys.stdin:
            job = json.loads(line)
            states = np.memmap(job["states"], dtype=job["dtype"], mode="r", shape=tuple(job["shape"]))
            # Isaac Lab orders joints breadth-first, MuJoCo in file order.
            joint_qpos = [model.joint(name).qposadr[0] for name in job["joint_names"]]
            num_joints = len(job["joint_names"])
            origin = np.array(job["origin"])
            destination = Path(job["video"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial.mp4")
            try:
                with imageio.get_writer(temporary, fps=job["fps"], codec="h264_nvenc", quality=None,
                                        ffmpeg_params=NVENC_CONSTANT_QUALITY,
                                        pixelformat="yuv420p", macro_block_size=2) as writer:
                    for state in states[:, job["env_id"]]:
                        data.qpos[:3] = state[:3] - origin
                        data.qpos[3:7] = state[3:7]
                        data.qpos[joint_qpos] = state[13:13 + num_joints]
                        mujoco.mj_kinematics(model, data)
                        camera.lookat[:] = data.qpos[:3]
                        renderer.update_scene(data, camera)
                        writer.append_data(renderer.render())
                temporary.replace(destination)
                print(f"Saved {destination}", flush=True)
            finally:
                temporary.unlink(missing_ok=True)
            del states


if __name__ == "__main__":
    serve_jobs()
