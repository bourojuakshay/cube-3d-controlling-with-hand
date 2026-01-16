import cv2
import numpy as np
import math
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker

# ---------------- Configuration ----------------
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (255, 128, 0), (128, 0, 255), (0, 255, 128), (255, 255, 255)
]
STATE_MENU = 0
STATE_BUILD = 1

# ---------------- Helper Functions ----------------
def is_fist(hand):
    palm = hand[0]
    tips = [8, 12, 16, 20]          
    return all(math.sqrt((hand[i].x-palm.x)**2 + (hand[i].y-palm.y)**2) < 0.14 for i in tips)

def is_open_palm(hand):
    tips = [8, 12, 16, 20]
    palm = hand[0]
    return all(math.sqrt((hand[i].x-palm.x)**2 + (hand[i].y-palm.y)**2) > 0.22 for i in tips)

def rotate_360(point, angle_y, angle_x):
    x, y, z = point
    # Y-axis rotation (Left/Right)
    cy, sy = math.cos(angle_y), math.sin(angle_y)
    x, z = x * cy - z * sy, x * sy + z * cy
    # X-axis rotation (Up/Down)
    cx, sx = math.cos(angle_x), math.sin(angle_x)
    y, z = y * cx - z * sx, y * sx + z * cx
    return np.array([x, y, z])

def project(points, w, h, zoom):
    cx, cy, focal = w // 2, h // 2, 800 * zoom
    res = []
    for x, y, z in points:
        z_eff = z + 15 
        res.append((int(x * focal / z_eff + cx), int(y * focal / z_eff + cy)))
    return res

def draw_cube(frame, pos, rot_y, rot_x, zoom, color, alpha=1.0, scale=0.5):
    s = scale
    verts = np.array([[-s,-s,-s],[s,-s,-s],[s,s,-s],[-s,s,-s],[-s,-s,s],[s,-s,s],[s,s,s],[-s,s,s]])
    t_verts = [rotate_360(v + pos, rot_y, rot_x) for v in verts]
    p = project(t_verts, frame.shape[1], frame.shape[0], zoom)
    
    faces = [([4,5,6,7], 1.0), ([0,1,2,3], 0.6), ([0,1,5,4], 0.5), ([2,3,7,6], 0.9), ([1,2,6,5], 0.8), ([0,3,7,4], 0.7)]
    for f_idx, shade in faces:
        pts = np.array([p[i] for i in f_idx], np.int32)
        c = tuple([int(ch * shade) for ch in color])
        if alpha < 1.0:
            overlay = frame.copy()
            cv2.fillConvexPoly(overlay, pts, c)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        else:
            cv2.fillConvexPoly(frame, pts, c)
        cv2.polylines(frame, [pts], True, (255, 255, 255), 1)

# ---------------- Initialization ----------------
options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path="hand_landmarker.task"), num_hands=1)
detector = HandLandmarker.create_from_options(options)

app_state = STATE_MENU
cubes, flying_cubes = [], []
selected_color = COLORS[0]

# Control States
is_rotating = False
is_zooming = False

# Carousel & View Vars
menu_angle, menu_velocity = 0.0, 0.0
friction, hand_x_start = 0.92, 0.0
is_swiping = False
pinch_hold_frames = 0
SELECT_THRESHOLD = 8 

world_rot_y, world_rot_x = 0.0, 0.0
zoom_level, prev_hx, prev_hy = 1.0, 0, 0
is_grabbing = False
grabbed_color = (255, 255, 255)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    curr_hand_pos = None

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        idx, thumb, wrist = hand[8], hand[4], hand[0]
        hx, hy = (idx.x - 0.5) * 12, (idx.y - 0.5) * 9
        curr_hand_pos = np.array([hx, hy, 0])
        hand_vel_x = hx - prev_hx

        if app_state == STATE_MENU:
            if is_open_palm(hand):
                if not is_swiping:
                    is_swiping, hand_x_start, grabbed_angle_start = True, hx, menu_angle
                menu_angle = grabbed_angle_start + (hx - hand_x_start) * 0.5
                menu_velocity = hand_vel_x * 0.4
            else:
                is_swiping = False
                menu_angle += menu_velocity
                menu_velocity *= friction
                step = (2 * math.pi) / 10
                target_snap = round(menu_angle / step) * step
                menu_angle += (target_snap - menu_angle) * 0.1

            pinch_dist = math.sqrt((idx.x-thumb.x)**2 + (idx.y-thumb.y)**2)
            if pinch_dist < 0.05 and abs(menu_velocity) < 0.05:
                pinch_hold_frames += 1
                cv2.ellipse(frame, (int(idx.x*w), int(idx.y*h)), (35, 35), 0, 0, (pinch_hold_frames/SELECT_THRESHOLD)*360, (0, 255, 0), 4)
            else:
                pinch_hold_frames = 0

            if pinch_hold_frames >= SELECT_THRESHOLD:
                selected_color = COLORS[int(round(-menu_angle / ((2 * math.pi) / 10))) % 10]
                app_state, pinch_hold_frames = STATE_BUILD, 0

        elif app_state == STATE_BUILD:
            # --- ROTATION LOGIC ---
            if is_rotating:
                world_rot_y += (hx - prev_hx) * 0.4
                world_rot_x -= (hy - prev_hy) * 0.4
            
            # --- ZOOM LOGIC ---
            if is_zooming:
                # Zoom based on wrist-to-index distance (Pinch-to-zoom feel)
                dist = math.sqrt((idx.x - wrist.x)**2 + (idx.y - wrist.y)**2)
                zoom_level = np.clip(dist * 10, 0.5, 5.0)

            # --- BUILDING LOGIC ---
            snapped = tuple(np.round(curr_hand_pos / zoom_level))
            if is_fist(hand):
                for i, (c_pos, c_col) in enumerate(cubes):
                    if np.array_equal(c_pos, snapped):
                        is_grabbing, grabbed_color = True, c_col
                        cubes.pop(i); break
            else:
                if is_grabbing:
                    if abs(hand_vel_x) > 0.15:
                        flying_cubes.append({"pos": np.array(curr_hand_pos), "vel": np.array([hand_vel_x*2, (hy-prev_hy)*2, 0]), "col": grabbed_color})
                    else: cubes.append((np.array(snapped), grabbed_color))
                    is_grabbing = False

            pinch_dist = math.sqrt((idx.x-thumb.x)**2 + (idx.y-thumb.y)**2)
            if pinch_dist < 0.06 and not is_grabbing and not is_rotating and not is_zooming:
                if not any(np.array_equal(c[0], snapped) for c in cubes):
                    cubes.append((np.array(snapped), selected_color))

        prev_hx, prev_hy = hx, hy
    else:
        if app_state == STATE_MENU:
            menu_angle += menu_velocity
            menu_velocity *= friction

    # --- HUD & RENDERING ---
    if app_state == STATE_BUILD:
        # Visual Indicators for Modes
        color_rot = (0, 255, 0) if is_rotating else (100, 100, 100)
        color_zoom = (0, 255, 255) if is_zooming else (100, 100, 100)
        cv2.putText(frame, f"ROTATION MODE (R): {'ON' if is_rotating else 'OFF'}", (20, 40), 1, 1.2, color_rot, 2)
        cv2.putText(frame, f"ZOOM MODE (Z): {'ON' if is_zooming else 'OFF'}", (20, 70), 1, 1.2, color_zoom, 2)
        cv2.putText(frame, f"ZOOM: {zoom_level:.1f}x", (20, 100), 1, 1.2, (255, 255, 255), 2)
        
        # Draw build world
        for c_pos, c_col in cubes:
            draw_cube(frame, c_pos, world_rot_y, world_rot_x, zoom_level, c_col)
        if curr_hand_pos is not None:
            col = grabbed_color if is_grabbing else selected_color
            draw_cube(frame, curr_hand_pos, world_rot_y, world_rot_x, zoom_level, col, alpha=0.5)
            
    elif app_state == STATE_MENU:
        for i in range(10):
            angle = (i * (2 * math.pi / 10)) + menu_angle
            z_pos, x_pos = math.cos(angle) * 4, math.sin(angle) * 6
            if z_pos > -3:
                draw_cube(frame, np.array([x_pos, 0, z_pos]), 0, 0, 1.0, COLORS[i], alpha=np.clip((z_pos+4)/8, 0.2, 1.0), scale=0.3 + (z_pos+4)*0.1)

    cv2.imshow("Kinetic AR Engine", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27: break
    if key == ord('r'): is_rotating = not is_rotating
    if key == ord('z'): is_zooming = not is_zooming
    if key == ord('m'): app_state = STATE_MENU 
    if key == ord(' '): world_rot_y, world_rot_x = 0, 0 # Reset view

cap.release()
cv2.destroyAllWindows()
