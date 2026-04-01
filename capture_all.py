"""
Spot Synchronized Data Capture
Captures: RGB images, Depth images, IMU data, Velodyne point cloud
Saves everything per-frame to disk.
"""

import os
import csv
import time
import json
import threading
import numpy as np
from PIL import Image
import io

import bosdyn.client
import bosdyn.client.util
from bosdyn.client.image import ImageClient, build_image_request
from bosdyn.client.robot_state import RobotStateClient
from bosdyn.client.async_tasks import AsyncPeriodicQuery, AsyncTasks
from bosdyn.api import image_pb2

# ── CONFIG ─────────────────────────────────────────────────────────────────
ROBOT_IP   = '192.168.80.3'
USERNAME   = 'admin'
PASSWORD   = 'qddre3kqcmjh'
SAVE_DIR   = 'captured_data'
CAPTURE_HZ = 2   # frames per second

# RGB fisheye cameras
RGB_SOURCES = [
    'frontleft_fisheye_image',
    'frontright_fisheye_image',
    'left_fisheye_image',
    'right_fisheye_image',
    'back_fisheye_image',
]

# Depth images aligned to their matching RGB camera (same pixel grid)
DEPTH_SOURCES = [
    'frontleft_depth_in_visual_frame',
    'frontright_depth_in_visual_frame',
    'left_depth_in_visual_frame',
    'right_depth_in_visual_frame',
    'back_depth_in_visual_frame',
]

# Raw depth (higher resolution, not aligned to RGB)
DEPTH_RAW_SOURCES = [
    'frontleft_depth',
    'frontright_depth',
]

USE_VELODYNE = True  # Set False if no Velodyne LiDAR attached
# ───────────────────────────────────────────────────────────────────────────


class AsyncPointCloud(AsyncPeriodicQuery):
    def __init__(self, client):
        super().__init__('point_clouds', client, None, period_sec=0.2)
    def _start_query(self):
        return self._client.get_point_cloud_from_sources_async(['velodyne-point-cloud'])


class AsyncRobotState(AsyncPeriodicQuery):
    def __init__(self, client):
        super().__init__('robot_state', client, None, period_sec=0.1)
    def _start_query(self):
        return self._client.get_robot_state_async()


def update_thread(async_tasks):
    while True:
        async_tasks.update()
        time.sleep(0.01)


def decode_image(response):
    img = response.shot.image
    if img.pixel_format == image_pb2.Image.PIXEL_FORMAT_DEPTH_U16:
        arr = np.frombuffer(img.data, dtype=np.uint16).reshape(img.rows, img.cols)
    else:
        pil = Image.open(io.BytesIO(img.data))
        arr = np.array(pil)
    return arr


def save_depth_png(arr, path):
    """Save 16-bit depth as PNG (values in mm, full precision)."""
    Image.fromarray(arr.astype(np.uint16)).save(path)


def save_depth_colormap(arr, path):
    """Save false-colour depth visualisation as JPEG for easy viewing."""
    valid = arr[arr > 0]
    if len(valid) == 0:
        return
    mn, mx = valid.min(), valid.max()
    norm = np.clip((arr.astype(np.float32) - mn) / (mx - mn + 1e-6), 0, 1)
    r = np.clip(1.5 - abs(norm * 4 - 3), 0, 1)
    g = np.clip(1.5 - abs(norm * 4 - 2), 0, 1)
    b = np.clip(1.5 - abs(norm * 4 - 1), 0, 1)
    colour = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    Image.fromarray(colour).save(path, quality=90)


def extract_imu(robot_state_proto):
    imu = {}
    try:
        ks  = robot_state_proto.kinematic_state
        vel = ks.velocity_of_body_in_odom
        imu['vel_linear_x']  = vel.linear.x
        imu['vel_linear_y']  = vel.linear.y
        imu['vel_linear_z']  = vel.linear.z
        imu['vel_angular_x'] = vel.angular.x
        imu['vel_angular_y'] = vel.angular.y
        imu['vel_angular_z'] = vel.angular.z
        for edge in ks.transforms_snapshot.child_to_parent_edge_map.values():
            if edge.parent_frame_name == 'odom' and 'body' in str(edge):
                q = edge.parent_tform_child.rotation
                p = edge.parent_tform_child.position
                imu.update({
                    'quat_x': q.x, 'quat_y': q.y,
                    'quat_z': q.z, 'quat_w': q.w,
                    'pos_x':  p.x, 'pos_y':  p.y, 'pos_z': p.z,
                })
                break
    except Exception as e:
        print(f'  IMU parse warning: {e}')
    imu['timestamp'] = time.time()
    return imu


def get_images(image_client, sources, label):
    results = {}
    try:
        responses = image_client.get_image([build_image_request(s) for s in sources])
        for r in responses:
            results[r.source.name] = decode_image(r)
    except Exception as e:
        print(f'  {label} batch error: {e}')
        for src in sources:
            try:
                r = image_client.get_image([build_image_request(src)])
                results[r[0].source.name] = decode_image(r[0])
            except Exception:
                pass
    return results


def save_frame(frame_id, run_dir, rgb, depth, depth_raw, imu, pc):
    frame_dir = os.path.join(run_dir, f'frame_{frame_id:06d}')
    rgb_dir   = os.path.join(frame_dir, 'rgb')
    dep_dir   = os.path.join(frame_dir, 'depth_aligned')
    raw_dir   = os.path.join(frame_dir, 'depth_raw')
    for d in [rgb_dir, dep_dir, raw_dir]:
        os.makedirs(d, exist_ok=True)

    # RGB
    for name, arr in rgb.items():
        try:
            pil = Image.fromarray(arr, mode='L') if arr.ndim == 2 else Image.fromarray(arr)
            pil.save(os.path.join(rgb_dir, f'{name}.jpg'), quality=90)
        except Exception as e:
            print(f'  RGB error ({name}): {e}')

    # Depth aligned to RGB
    for name, arr in depth.items():
        try:
            save_depth_png(arr, os.path.join(dep_dir, f'{name}.png'))
            save_depth_colormap(arr, os.path.join(dep_dir, f'{name}_colour.jpg'))
        except Exception as e:
            print(f'  Depth error ({name}): {e}')

    # Raw depth
    for name, arr in depth_raw.items():
        try:
            save_depth_png(arr, os.path.join(raw_dir, f'{name}.png'))
            save_depth_colormap(arr, os.path.join(raw_dir, f'{name}_colour.jpg'))
        except Exception as e:
            print(f'  Raw depth error ({name}): {e}')

    # IMU
    with open(os.path.join(frame_dir, 'imu.json'), 'w') as f:
        json.dump(imu, f, indent=2)

    # LiDAR
    lidar_pts = 0
    if pc:
        lidar_pts = len(pc)
        with open(os.path.join(frame_dir, 'pointcloud.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['X', 'Y', 'Z'])
            w.writerows(pc)

    # Metadata
    with open(os.path.join(frame_dir, 'metadata.json'), 'w') as f:
        json.dump({
            'frame_id':      frame_id,
            'timestamp':     time.time(),
            'rgb_cameras':   list(rgb.keys()),
            'depth_aligned': list(depth.keys()),
            'depth_raw':     list(depth_raw.keys()),
            'lidar_points':  lidar_pts,
        }, f, indent=2)

    print(
        f'[Frame {frame_id:04d}] '
        f'RGB:{len(rgb)} | '
        f'Depth:{len(depth)} aligned + {len(depth_raw)} raw | '
        f'LiDAR:{lidar_pts} pts'
    )


def main():
    print('Connecting to Spot...')
    sdk   = bosdyn.client.create_standard_sdk('CaptureAll')
    robot = sdk.create_robot(ROBOT_IP)
    robot.authenticate(USERNAME, PASSWORD)
    robot.sync_with_directory()
    print('Connected!')

    image_client = robot.ensure_client(ImageClient.default_service_name)
    state_client = robot.ensure_client(RobotStateClient.default_service_name)

    state_task = AsyncRobotState(state_client)
    task_list  = [state_task]

    pc_task = None
    if USE_VELODYNE:
        try:
            pc_client = robot.ensure_client('velodyne-point-cloud')
            pc_task   = AsyncPointCloud(pc_client)
            task_list.append(pc_task)
            print('Velodyne LiDAR found.')
        except Exception as e:
            print(f'Velodyne not available — skipping LiDAR. ({e})')

    async_tasks = AsyncTasks(task_list)
    threading.Thread(target=update_thread, args=[async_tasks], daemon=True).start()

    print('Waiting for robot state...')
    while state_task.proto is None:
        time.sleep(0.1)

    os.makedirs(SAVE_DIR, exist_ok=True)
    existing = [
        int(d.split('_')[1]) for d in os.listdir(SAVE_DIR)
        if d.startswith('run_') and d.split('_')[1].isdigit()
    ]
    run_id  = max(existing, default=-1) + 1
    run_dir = os.path.join(SAVE_DIR, f'run_{run_id:03d}')
    os.makedirs(run_dir)
    print(f'\nSaving to: {run_dir}')
    print('Press Ctrl+C to stop.\n')

    frame_id = 0
    interval = 1.0 / CAPTURE_HZ

    while True:
        t0 = time.time()
        try:
            rgb       = get_images(image_client, RGB_SOURCES,       'RGB')
            depth     = get_images(image_client, DEPTH_SOURCES,     'Depth-aligned')
            depth_raw = get_images(image_client, DEPTH_RAW_SOURCES, 'Depth-raw')
            imu       = extract_imu(state_task.proto) if state_task.proto else {}
            pc        = None
            if pc_task and pc_task.proto:
                try:
                    raw = pc_task.proto[0].point_cloud.data
                    if raw:
                        pc = np.frombuffer(raw, dtype=np.float32).reshape(-1, 3).tolist()
                except Exception as e:
                    print(f'  LiDAR parse error: {e}')

            save_frame(frame_id, run_dir, rgb, depth, depth_raw, imu, pc)
            frame_id += 1

        except KeyboardInterrupt:
            print(f'\nStopped. {frame_id} frames saved to {run_dir}')
            break
        except Exception as e:
            print(f'Frame {frame_id} error: {e}')

        time.sleep(max(0, interval - (time.time() - t0)))


if __name__ == '__main__':
    main()
