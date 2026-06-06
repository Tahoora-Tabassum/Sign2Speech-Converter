import cv2
import mediapipe as mp
import os
import time
import glob
import numpy as np
import threading
from tqdm import tqdm

def _landmarks_to_pixels(hand_landmarks, w: int, h: int) -> list[tuple[int, int]]:
    pts = []
    for lm in hand_landmarks.landmark:
        pts.append((int(lm.x * w), int(lm.y * h)))
    return pts

def _draw_neon_skeleton(frame, pts, connections) -> None:
    COL_DIM = (40, 80, 180)  # BGR
    COL_MID = (80, 160, 255)
    COL_CORE = (180, 220, 255)
    for i, j in connections:
        p1, p2 = pts[i], pts[j]
        cv2.line(frame, p1, p2, COL_DIM, 7, lineType=cv2.LINE_AA)
        cv2.line(frame, p1, p2, COL_MID, 4, lineType=cv2.LINE_AA)
        cv2.line(frame, p1, p2, COL_CORE, 2, lineType=cv2.LINE_AA)

def is_blurry(image, threshold=30.0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold

def get_hand_center(hand_landmarks):
    x = sum([lm.x for lm in hand_landmarks.landmark]) / len(hand_landmarks.landmark)
    y = sum([lm.y for lm in hand_landmarks.landmark]) / len(hand_landmarks.landmark)
    return np.array([x, y])

def preview_segment(segment, fps, mp_hands, hands, stop_event):
    """Play segment in a loop in a separate thread so terminal input doesn't freeze the window."""
    while not stop_event.is_set():
        for frame in segment:
            if stop_event.is_set(): break
            preview = frame.copy()
            h, w = preview.shape[:2]
            
            rgb_frame = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    pix = _landmarks_to_pixels(hand_landmarks, w, h)
                    _draw_neon_skeleton(preview, pix, mp_hands.HAND_CONNECTIONS)
                    
            cv2.putText(preview, "PREVIEWING SEGMENT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.putText(preview, "Type label in terminal", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            
            cv2.imshow("Segment Preview", preview)
            if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
                break
    cv2.destroyWindow("Segment Preview")

def save_checkpoint(checkpoint_file, segment_index):
    import json
    with open(checkpoint_file, 'w') as f:
        json.dump({'last_completed_segment': segment_index}, f)

def load_checkpoint(checkpoint_file):
    import json
    if not os.path.exists(checkpoint_file):
        return -1
    try:
        with open(checkpoint_file, 'r') as f:
            data = json.load(f)
            return data.get('last_completed_segment', -1)
    except:
        return -1

def process_video_file(video_path, is_multiple_signs, base_save_dir, mp_hands, hands):
    """Process a local video file — saves frames to disk to avoid RAM overflow. Supports resume."""
    import shutil

    if not os.path.exists(video_path):
        print(f"Error: File not found: {video_path}")
        return

    print(f"\n--- Processing local file: {video_path} ---")

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    temp_dir = os.path.join(os.path.dirname(video_path), f"_temp_{video_name}")
    checkpoint_file = os.path.join(os.path.dirname(video_path), f"_checkpoint_{video_name}.json")

    # --- RESUME CHECK ---
    resume_from = -1
    if os.path.exists(temp_dir) and os.path.exists(checkpoint_file):
        last_done = load_checkpoint(checkpoint_file)
        if last_done >= 0:
            resume = input(f"\n Resume detected! You completed {last_done + 1} segment(s) last time.\nResume from where you left off? [y/n]: ").strip().lower()
            if resume == 'y':
                resume_from = last_done
                print(f"Resuming from segment {resume_from + 2}...")
            else:
                shutil.rmtree(temp_dir, ignore_errors=True)
                if os.path.exists(checkpoint_file):
                    os.remove(checkpoint_file)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file. Make sure it's a valid .mp4 file.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30

    segments = []

    if resume_from >= 0 and os.path.exists(temp_dir):
        # Rebuild segment list from existing temp folder on disk
        print("Loading existing segments from disk...")
        seg_dirs = sorted(glob.glob(os.path.join(temp_dir, "seg_*")))
        for sd in seg_dirs:
            frame_paths = sorted(glob.glob(os.path.join(sd, "*.jpg")))
            if frame_paths:
                segments.append(frame_paths)
        print(f"Loaded {len(segments)} segments from previous run.")
    else:
        # Fresh segmentation
        os.makedirs(temp_dir, exist_ok=True)
        print(f"Analyzing {total_frames} frames for hands & motion...")
        print("(Frames saved to disk — you can resume if interrupted)")

        current_segment_paths = []
        segment_index = 0
        frame_index = 0
        last_center = None
        still_frames_count = 0
        STILL_THRESHOLD_FRAMES = int(fps * 0.5)
        MOTION_THRESHOLD = 0.015

        for _ in tqdm(range(total_frames), desc="Segmenting"):
            ret, frame = cap.read()
            if not ret:
                break

            if is_blurry(frame, threshold=20.0):
                frame_index += 1
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            if not results.multi_hand_landmarks:
                if current_segment_paths and is_multiple_signs:
                    segments.append(current_segment_paths)
                    current_segment_paths = []
                    segment_index += 1
                last_center = None
                frame_index += 1
                continue

            centers = [get_hand_center(hlm) for hlm in results.multi_hand_landmarks]
            main_center = centers[0]

            if is_multiple_signs and last_center is not None:
                dist = np.linalg.norm(main_center - last_center)
                if dist < MOTION_THRESHOLD:
                    still_frames_count += 1
                else:
                    still_frames_count = 0

                if still_frames_count > STILL_THRESHOLD_FRAMES:
                    if current_segment_paths:
                        segments.append(current_segment_paths)
                        current_segment_paths = []
                        segment_index += 1
                    still_frames_count = 0

            seg_dir = os.path.join(temp_dir, f"seg_{segment_index:04d}")
            os.makedirs(seg_dir, exist_ok=True)
            frame_path = os.path.join(seg_dir, f"{frame_index:06d}.jpg")
            cv2.imwrite(frame_path, frame)
            current_segment_paths.append(frame_path)

            last_center = main_center
            frame_index += 1

        if current_segment_paths:
            segments.append(current_segment_paths)

    cap.release()

    print(f"\nFound {len(segments)} valid segments.")

    MIN_FRAMES = int(fps * 0.2)
    start_from = resume_from + 1

    for i, seg_paths in enumerate(segments):
        if i < start_from:
            print(f"[Segment {i+1}/{len(segments)}] Already labeled, skipping.")
            continue

        if len(seg_paths) < MIN_FRAMES:
            continue

        print(f"\n[Segment {i+1}/{len(segments)}] ({len(seg_paths)} frames)")

        segment_frames = [cv2.imread(p) for p in seg_paths]
        segment_frames = [f for f in segment_frames if f is not None]

        stop_event = threading.Event()
        preview_thread = threading.Thread(target=preview_segment, args=(segment_frames, fps, mp_hands, hands, stop_event))
        preview_thread.start()

        label = input("What sign is this? (type word to save, leave blank/Enter to skip): ").strip().upper()

        stop_event.set()
        preview_thread.join()

        if label:
            save_dir = os.path.join(base_save_dir, label)
            os.makedirs(save_dir, exist_ok=True)
            for c, src_path in enumerate(seg_paths):
                dst_path = os.path.join(save_dir, f"{int(time.time()*1000)}_{c}.jpg")
                shutil.copy2(src_path, dst_path)
            print(f"Saved {len(seg_paths)} frames to '{label}'.")
        else:
            print("Skipped segment.")

        # Save checkpoint after every labeled segment
        save_checkpoint(checkpoint_file, i)

    # All done — clean up temp files
    shutil.rmtree(temp_dir, ignore_errors=True)
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    print("\nDone! Temp files cleaned up.")

def process_youtube_videos(urls, is_multiple_signs, base_save_dir, mp_hands, hands):
    import yt_dlp
    
    for url in urls:
        url = url.strip()
        if not url: continue
        print(f"\n--- Processing video: {url} ---")
        
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': 'temp_video.%(ext)s',
            'quiet': True
        }
        
        print("Downloading...")
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
        except Exception as e:
            print(f"Error downloading {url}: {e}")
            continue
            
        video_files = glob.glob("temp_video.*")
        if not video_files:
            print("Failed to download video.")
            continue
            
        video_path = video_files[0]
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0: fps = 30
        
        print(f"Analyzing {total_frames} frames for hands & motion...")
        
        segments = []
        current_segment = []
        
        last_center = None
        still_frames_count = 0
        STILL_THRESHOLD_FRAMES = int(fps * 0.5) 
        MOTION_THRESHOLD = 0.015 
        
        for _ in tqdm(range(total_frames), desc="Segmenting"):
            ret, frame = cap.read()
            if not ret: break
            
            if is_blurry(frame, threshold=20.0):
                continue
                
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            if not results.multi_hand_landmarks:
                if current_segment and is_multiple_signs:
                    segments.append(current_segment)
                    current_segment = []
                last_center = None
                continue
                
            centers = [get_hand_center(hlm) for hlm in results.multi_hand_landmarks]
            main_center = centers[0] 
            
            if is_multiple_signs and last_center is not None:
                dist = np.linalg.norm(main_center - last_center)
                if dist < MOTION_THRESHOLD:
                    still_frames_count += 1
                else:
                    still_frames_count = 0
                    
                if still_frames_count > STILL_THRESHOLD_FRAMES:
                    if current_segment:
                        segments.append(current_segment)
                        current_segment = []
                    still_frames_count = 0
            
            current_segment.append(frame)
            last_center = main_center
            
        if current_segment:
            segments.append(current_segment)
            
        cap.release()
        try:
            os.remove(video_path)
        except:
            pass
            
        print(f"\nFound {len(segments)} valid segments.")
        
        for i, segment in enumerate(segments):
            if len(segment) < int(fps * 0.2): 
                continue
                
            print(f"\n[Segment {i+1}/{len(segments)}]")
            
            stop_event = threading.Event()
            preview_thread = threading.Thread(target=preview_segment, args=(segment, fps, mp_hands, hands, stop_event))
            preview_thread.start()
            
            label = input("What sign is this? (type word to save, leave blank/Enter to skip): ").strip().upper()
            
            stop_event.set()
            preview_thread.join()
            
            if label:
                save_dir = os.path.join(base_save_dir, label)
                os.makedirs(save_dir, exist_ok=True)
                for c, frame in enumerate(segment):
                    filepath = os.path.join(save_dir, f"{int(time.time()*1000)}_{c}.jpg")
                    cv2.imwrite(filepath, frame)
                print(f"Saved {len(segment)} frames to '{label}'.")
            else:
                print("Skipped segment.")

def collect_from_webcam(word, num_samples, save_dir, mp_hands, hands):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    collecting = False
    count = 0
    flash_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()
        h, w = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                pix = _landmarks_to_pixels(hand_landmarks, w, h)
                _draw_neon_skeleton(display_frame, pix, mp_hands.HAND_CONNECTIONS)

        cv2.putText(display_frame, f"Word: {word} | Captured: {count}/{num_samples}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        if not collecting:
            cv2.putText(display_frame, "Press 's' to arm collector", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        elif count >= num_samples:
            cv2.putText(display_frame, "Done! Press Q to exit", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(display_frame, "Press SPACE to capture 1 sample", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        if flash_counter > 0:
            cv2.rectangle(display_frame, (0, 0), (w, h), (0, 255, 0), 10)
            flash_counter -= 1

        cv2.imshow("Data Collection", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and not collecting:
            collecting = True
        elif key == ord(' ') and collecting and count < num_samples:
            filepath = os.path.join(save_dir, f"{int(time.time()*1000)}.jpg")
            cv2.imwrite(filepath, frame)
            count += 1
            flash_counter = 5

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# collect_webcam_landmarks()
# ---------------------------------------------------------------------------
# Dataset Enhancement: webcam-based landmark collector (non-breaking addition).
#
# Why: Saves normalized landmark vectors (.npy) instead of raw images.
# This lets you grow the training set without heavy image I/O and keeps
# the collection pipeline identical to train_model.py.
#
# Storage layout:
#   data/common_words/<WORD>/landmarks/<timestamp>.npy
#
# Each .npy file is a 1-D float32 array of length 126 (two-hand, normalized).
# To retrain using these files, a small loader block can be added to
# train_model.py (not done here to avoid breaking the existing script).
# ---------------------------------------------------------------------------

def _normalize_landmarks_inline(landmarks: list) -> np.ndarray:
    """
    Local copy of the normalization logic used in train_model.py / predictor.py.
    Kept in sync manually — center on wrist, scale by max distance from wrist.
    """
    lm = np.array(landmarks, dtype=np.float32)
    total = len(lm)
    out = np.zeros_like(lm)
    hand_size = 63  # 21 landmarks × 3 coords

    for hand_idx in range(total // hand_size):
        start = hand_idx * hand_size
        hand = lm[start: start + hand_size].reshape(21, 3)

        if np.all(hand == 0):
            out[start: start + hand_size] = 0.0
            continue

        wrist = hand[0].copy()
        hand = hand - wrist

        dists = np.linalg.norm(hand, axis=1)
        max_d = dists.max()
        if max_d > 1e-6:
            hand = hand / max_d

        out[start: start + hand_size] = hand.reshape(-1)

    return out


def collect_webcam_landmarks(word: str, num_samples: int, save_dir: str) -> None:
    """
    Collect normalized landmark vectors for ``word`` directly from the webcam
    and save them as ``.npy`` files.

    This is a faster alternative to the image-based ``collect_from_webcam()``
    when you don't need the raw frames — each saved file is a float32 array
    of shape (126,) representing two normalized hands (padding zeros for the
    second hand when only one hand is detected).

    Controls (same as collect_from_webcam)
    ----------------------------------------
    S      → arm the collector
    SPACE  → capture one sample (only when armed and hand is visible)
    Q      → quit

    Args:
        word:        Class label — used as the sub-directory name.
        num_samples: Stop after capturing this many valid samples.
        save_dir:    Destination folder; ``landmarks/`` sub-dir is created here.
    """
    landmark_dir = os.path.join(save_dir, "landmarks")
    os.makedirs(landmark_dir, exist_ok=True)

    mp_hands_module = mp.solutions.hands
    hands = mp_hands_module.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[collect_webcam_landmarks] Cannot open webcam.")
        hands.close()
        return

    collecting = False
    count = 0
    flash_counter = 0

    print(f"\n[collect_webcam_landmarks] Collecting {num_samples} landmark samples for '{word}'")
    print("  S = arm | SPACE = capture | Q = quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # Draw skeleton if hands visible
        current_lm_vec: list[float] | None = None
        if results.multi_hand_landmarks:
            landmarks: list[float] = []
            for hand_lm in results.multi_hand_landmarks[:2]:
                for lm in hand_lm.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                pix = _landmarks_to_pixels(hand_lm, w, h)
                _draw_neon_skeleton(display, pix, mp_hands_module.HAND_CONNECTIONS)
            if len(results.multi_hand_landmarks) == 1:
                landmarks.extend([0.0] * 63)
            current_lm_vec = landmarks

        # HUD
        cv2.putText(display, f"Word: {word}  [{count}/{num_samples}]",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        if not collecting:
            cv2.putText(display, "Press 'S' to arm collector",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        elif count >= num_samples:
            cv2.putText(display, "Done! Press Q to exit",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        else:
            status = "Hand visible — SPACE to capture" if current_lm_vec else "No hand detected"
            color = (0, 200, 255) if current_lm_vec else (0, 0, 200)
            cv2.putText(display, status, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        if flash_counter > 0:
            cv2.rectangle(display, (0, 0), (w, h), (0, 255, 100), 10)
            flash_counter -= 1

        cv2.imshow("Landmark Collection", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and not collecting:
            collecting = True
            print("[collect_webcam_landmarks] Armed — press SPACE to capture each sample.")
        elif key == ord(' ') and collecting and count < num_samples and current_lm_vec:
            normalized = _normalize_landmarks_inline(current_lm_vec)
            fname = os.path.join(landmark_dir, f"{int(time.time() * 1000)}.npy")
            np.save(fname, normalized)
            count += 1
            flash_counter = 5
            print(f"  Saved sample {count}/{num_samples}: {os.path.basename(fname)}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"\n[collect_webcam_landmarks] Done — {count} landmark file(s) saved to:\n  {landmark_dir}\n")


def main():
    base_save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "common_words")
    os.makedirs(base_save_dir, exist_ok=True)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    mode = input("Select Mode:\n[1] Collect from Webcam\n[2] Import from YouTube\n[3] Import from Local Video File\nEnter choice (1, 2 or 3): ").strip()

    if mode == '2':
        url_input = input("Enter YouTube URL(s) separated by commas: ").strip()
        urls = [u.strip() for u in url_input.split(',')]
        
        sign_type = input("Is the video a single sign [1] or multiple signs/sentences [2]? ").strip()
        is_multiple = (sign_type == '2')
        
        process_youtube_videos(urls, is_multiple, base_save_dir, mp_hands, hands)

    elif mode == '3':
        print("\nEnter the full path to your video file.")
        print(r"Example: C:\Users\Tahoora\Downloads\my_video.mp4")
        video_path = input("Video file path: ").strip().strip('"')  # strip quotes if dragged in

        sign_type = input("Is the video a single sign [1] or multiple signs/sentences [2]? ").strip()
        is_multiple = (sign_type == '2')

        process_video_file(video_path, is_multiple, base_save_dir, mp_hands, hands)

    else:
        word = input("Enter the word you want to collect data for (e.g., hello): ").strip().upper()
        if not word:
            print("Invalid word.")
            return
            
        save_dir = os.path.join(base_save_dir, word)
        os.makedirs(save_dir, exist_ok=True)
        
        num_str = input("How many samples to collect? (e.g., 50): ").strip()
        num_samples = int(num_str) if num_str else 50
        collect_from_webcam(word, num_samples, save_dir, mp_hands, hands)

def print_stats(base_dir):
    print("\n--- Current Dataset Stats ---")
    for word in sorted(os.listdir(base_dir)):
        word_path = os.path.join(base_dir, word)
        if os.path.isdir(word_path):
            count = len(glob.glob(os.path.join(word_path, "*.jpg")))
            print(f" {word:15}: {count} images")

if __name__ == "__main__":
    main()
