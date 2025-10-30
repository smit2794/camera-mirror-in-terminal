# mirror_terminal_cam.py
# Mirror webcam feed + improved ASCII terminal clone with auto contrast (CLAHE) & gamma.
# Requires: opencv-python, pillow, numpy
# Run: python3 mirror_terminal_cam.py
# Quit: press 'q'

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import argparse
import time
import random
import sys

# ASCII ramp (dark -> bright)
ASCII_CHARS = " .:-=+*#%@"

def load_mono_font(font_size):
    candidates = [
        "DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Courier New.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "Courier_New.ttf",
    ]
    for p in candidates:
        try:
            font = ImageFont.truetype(p, font_size)
            return font
        except Exception:
            continue
    try:
        font = ImageFont.load_default()
        return font
    except Exception:
        return None

def apply_gamma(img_gray, gamma=1.0):
    if gamma == 1.0:
        return img_gray
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img_gray, table)

def apply_clahe(img_gray, clip_limit=2.0, tile_grid_size=(8,8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    try:
        return clahe.apply(img_gray)
    except Exception:
        return img_gray

def preprocess_gray(gray, do_clahe=True, clahe_clip=2.0, clahe_tiles=8, gamma=1.0):
    out = gray.copy()
    if do_clahe:
        out = apply_clahe(out, clip_limit=clahe_clip, tile_grid_size=(clahe_tiles, clahe_tiles))
    if gamma != 1.0:
        out = apply_gamma(out, gamma=gamma)
    return out

def image_to_ascii_grid(gray_img, width_chars):
    """
    Convert grayscale image to ASCII grid and brightness matrix.
    """
    h, w = gray_img.shape
    aspect = h / w if w != 0 else 1.0
    rows_chars = max(2, int(aspect * width_chars * 0.55))
    small = cv2.resize(gray_img, (width_chars, rows_chars), interpolation=cv2.INTER_AREA)
    brightness = np.array(small, dtype=np.uint8)
    grid = []
    ramp_len = len(ASCII_CHARS)
    for r in brightness:
        row = []
        for px in r:
            row.append(ASCII_CHARS[int(int(px) * ramp_len // 256)])
        grid.append(row)
    return grid, brightness

def measure_char_size(font, font_size):
    test_char = "M"
    if font is None:
        return (font_size, int(font_size * 1.8))
    try:
        size = font.getsize(test_char)
        return (size[0], size[1])
    except Exception:
        pass
    try:
        bbox = font.getbbox(test_char)
        cw = bbox[2] - bbox[0]
        ch = bbox[3] - bbox[1]
        if cw > 0 and ch > 0:
            return (cw, ch)
    except Exception:
        pass
    try:
        tmp = Image.new("RGB", (200, 200))
        draw_tmp = ImageDraw.Draw(tmp)
        size = draw_tmp.textsize(test_char, font=font)
        return (size[0], size[1])
    except Exception:
        return (font_size, int(font_size * 1.8))

def render_ascii_pil(ascii_grid, brightness, font, font_size, bg_threshold, green_base, flicker):
    rows = len(ascii_grid)
    cols = len(ascii_grid[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return None

    char_w, char_h = measure_char_size(font, font_size)
    pad_x = max(1, int(char_w * 0.15))
    pad_y = max(1, int(char_h * 0.05))

    img_w = cols * (char_w + pad_x) + pad_x
    img_h = rows * (char_h + pad_y) + pad_y

    pil_img = Image.new("RGB", (img_w, img_h), (0, 0, 0))
    draw = ImageDraw.Draw(pil_img)

    y = pad_y
    for r_idx in range(rows):
        x = pad_x
        for c_idx in range(cols):
            b = int(brightness[r_idx, c_idx])
            if b < bg_threshold:
                ch = " "
            else:
                ch = ascii_grid[r_idx][c_idx]
            if flicker:
                b = int(np.clip(b + random.randint(-30, 30), 0, 255))
            green_val = int(np.clip(green_base * (0.35 + 0.65 * (b / 255.0)), 0, 255))
            color = (0, green_val, 0)
            try:
                draw.text((x, y), ch, font=font, fill=color)
            except Exception:
                draw.text((x, y), ch, fill=color)
            x += (char_w + pad_x)
        y += (char_h + pad_y)

    return pil_img

def pil_to_cv2(pil_img):
    if pil_img is None:
        return np.zeros((10,10,3), dtype=np.uint8)
    rgb = np.array(pil_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr

def main(args):
    font = load_mono_font(args.font_size)
    if font is None:
        print("Warning: could not load any monospace font. Falling back to default PIL font.")

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print("Cannot open camera. Check camera permissions and that no other app uses it.")
        sys.exit(1)

    print("Press 'q' to quit. ASCII width:", args.ascii_width,
          "bg-threshold:", args.bg_threshold,
          "CLAHE:", args.auto_clahe,
          "gamma:", args.gamma)

    try:
        while True:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            # mirror
            frame = cv2.flip(frame, 1)

            # grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # preprocess for better contrast/detail in dark areas
            gray_proc = preprocess_gray(gray,
                                       do_clahe=args.auto_clahe,
                                       clahe_clip=args.clahe_clip,
                                       clahe_tiles=args.clahe_tiles,
                                       gamma=args.gamma)

            # ascii grid from processed gray
            ascii_grid, brightness = image_to_ascii_grid(gray_proc, args.ascii_width)

            # render ascii to PIL -> cv2 BGR
            pil_img = render_ascii_pil(ascii_grid, brightness, font, args.font_size,
                                      bg_threshold=args.bg_threshold,
                                      green_base=args.green_base, flicker=args.flicker)
            ascii_bgr = pil_to_cv2(pil_img)

            # resize ascii to match camera frame size (same full size)
            fh, fw = frame.shape[:2]
            ascii_resized = cv2.resize(ascii_bgr, (fw, fh), interpolation=cv2.INTER_AREA)

            # combine side-by-side (left: original frame, right: ascii)
            combined = np.hstack((frame, ascii_resized))

            cv2.imshow(args.window_title, combined)

            if args.fps_limit > 0:
                dt = time.time() - t0
                sleep = max(0, (1.0 / args.fps_limit) - dt)
                if sleep > 0:
                    time.sleep(sleep)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Mirror webcam + ASCII terminal clone with auto-contrast.")
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--ascii-width", type=int, default=96, help="characters per row for ASCII rendering")
    p.add_argument("--font-size", type=int, default=12, help="PIL font size for monospace font")
    p.add_argument("--bg-threshold", type=int, default=40, help="brightness below which we render blank space (0-255)")
    p.add_argument("--green-base", type=int, default=220, help="base green intensity (0-255)")
    p.add_argument("--flicker", action="store_true", help="enable small flicker")
    p.add_argument("--fps-limit", type=int, default=18, help="limit FPS (0 = no limit)")
    p.add_argument("--window-title", type=str, default="Mirror + ASCII Terminal", help="window name")
    # auto contrast/gamma options
    p.add_argument("--auto-clahe", action="store_true", default=True, help="apply CLAHE (adaptive histogram equalization)")
    p.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit")
    p.add_argument("--clahe-tiles", type=int, default=8, help="CLAHE tile grid size (n x n)")
    p.add_argument("--gamma", type=float, default=1.0, help="gamma correction (1.0 = no change)")
    args = p.parse_args()
    main(args)
