"""Render cached evaluation trials as MuJoCo videos, encoded with NVENC by parallel worker processes.

Each worker is this file run as a script with one JSON job: python videos.py JOB.
Workers are plain subprocesses, so they never re-import the caller's main script (e.g. Isaac Lab launchers).
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

MJCF = Path(__file__).resolve().parents[2] / "data" / "mujoco" / "g1" / "scene_29dof.xml"
WIDTH, HEIGHT = 1280, 720
NVENC_CONSTANT_QUALITY = ["-cq", "25", "-b:v", "0"]
WORKERS = 4


def render_attempts(raw, states, attempts, output, criterion="worst_rewards"):
    """Replay cached physical states in MuJoCo without stepping the policy: one video per attempt, then all joined."""
    if not attempts:
        return
    output = Path(output)
    origins = raw.scene.env_origins.cpu().numpy()
    jobs = [{"states": str(states.filename), "shape": states.shape, "dtype": states.dtype.str,
             "joint_names": raw.scene["robot"].joint_names, "fps": 1 / raw.step_dt,
             "attempts": [{"env_id": attempt["env_id"], "origin": origins[attempt["env_id"]].tolist(),
                           "video": str(output / attempt["video"])} for attempt in attempts[worker::WORKERS]]}
            for worker in range(min(WORKERS, len(attempts)))]
    workers = [subprocess.Popen([sys.executable, __file__, json.dumps(job)]) for job in jobs]
    for worker in workers:
        worker.wait()
    for worker in workers:
        if worker.returncode:
            raise subprocess.CalledProcessError(worker.returncode, worker.args[:2])
    combined = output / f"{criterion}.mp4"
    concatenate_videos([output / attempt["video"] for attempt in attempts], combined)
    print(f"Saved {combined}", flush=True)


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


def render_job(job):
    os.environ["MUJOCO_GL"] = "egl"
    import imageio.v2 as imageio
    import mujoco
    import numpy as np

    states = np.memmap(job["states"], dtype=job["dtype"], mode="r", shape=tuple(job["shape"]))
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    # Vertical field of view of Isaac Sim's default perspective camera at 16:9.
    model.vis.global_.fovy = 36.0
    data = mujoco.MjData(model)
    # Isaac Lab orders joints breadth-first, MuJoCo in file order.
    joint_qpos = [model.joint(name).qposadr[0] for name in job["joint_names"]]
    num_joints = len(job["joint_names"])
    # Follow the pelvis from (1.5, 1.5, 1.5), like the task's Isaac Lab viewer.
    camera = mujoco.MjvCamera()
    camera.distance = math.sqrt(3) * 1.5
    camera.azimuth = 225.0
    camera.elevation = -math.degrees(math.asin(1 / math.sqrt(3)))
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        for attempt in job["attempts"]:
            origin = np.array(attempt["origin"])
            destination = Path(attempt["video"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial.mp4")
            try:
                with imageio.get_writer(temporary, fps=job["fps"], codec="h264_nvenc", quality=None,
                                        ffmpeg_params=NVENC_CONSTANT_QUALITY,
                                        pixelformat="yuv420p", macro_block_size=2) as writer:
                    for state in states[:, attempt["env_id"]]:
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


if __name__ == "__main__":
    render_job(json.loads(sys.argv[1]))
