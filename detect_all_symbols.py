import cv2

import numpy as np

import os

from pathlib import Path



# Configuration

SYMBOL_FOLDER = "symbols"

LABEL_IMAGE = "Base_Label.png"

OUTPUT_FOLDER = "output"



os.makedirs(OUTPUT_FOLDER, exist_ok=True)



# Load images

label_img = cv2.imread(LABEL_IMAGE)

if label_img is None:

    print(f"Error: Could not load base image '{LABEL_IMAGE}'. Please make sure it exists.")

    exit(1)

   

label_gray = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)

label_h, label_w = label_gray.shape



print("="*130)

print("COMPREHENSIVE SYMBOL DETECTION - ROBUST SIFT FEATURE MATCHING")

print("="*130)



# Get all symbol files from folder

symbol_files = []

for ext in ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:

    symbol_files.extend(Path(SYMBOL_FOLDER).glob(ext))



# Remove duplicates (keep only unique file stems)

symbol_files_unique = {}

for sf in symbol_files:

    if sf.stem not in symbol_files_unique:

        symbol_files_unique[sf.stem] = sf



symbol_files = list(symbol_files_unique.values())

symbol_files = sorted(symbol_files)

print(f"\nFound {len(symbol_files)} symbol files in '{SYMBOL_FOLDER}' folder:")

for sf in symbol_files:

    print(f"  - {sf.name}")



# Enhanced preprocessing

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

label_enhanced = clahe.apply(label_gray)



# Initialize SIFT detector with highly sensitive parameters

sift = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=20)



# Detect keypoints and descriptors in the base label

print("\nExtracting features from base label...")

kp_label, des_label = sift.detectAndCompute(label_enhanced, None)

if des_label is None:

    print("Failed to find any features in the base label!")

    exit(1)

print(f"Found {len(kp_label)} features in the base label.")



# Initialize FLANN based matcher

FLANN_INDEX_KDTREE = 1

index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)

search_params = dict(checks=50)

flann = cv2.FlannBasedMatcher(index_params, search_params)



detected_symbols = {}

not_detected = []



print("\n" + "="*130)

print("DETECTING ALL SYMBOLS")

print("="*130)



for symbol_file in symbol_files:

    symbol_path = str(symbol_file)

    symbol_img = cv2.imread(symbol_path, 0)

   

    if symbol_img is None:

        print(f"  {symbol_file.name:<35} -> Failed to load")

        continue



    symbol_name = symbol_file.stem

    symbol_enhanced = clahe.apply(symbol_img)

   

    # Upscale to help SIFT find features on tiny symbols

    min_dim = min(symbol_enhanced.shape[0], symbol_enhanced.shape[1])

    if min_dim < 150:

        scale = 150 / float(min_dim)

        symbol_enhanced = cv2.resize(symbol_enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

       

    symbol_h, symbol_w = symbol_enhanced.shape

   

    # Extract features from the symbol

    kp_symbol, des_symbol = sift.detectAndCompute(symbol_enhanced, None)

   

    if des_symbol is None or len(kp_symbol) < 5:

        print(f"  {symbol_name:<35} -> Not enough features in symbol image")

        not_detected.append((symbol_name, symbol_file.name, 0, "N/A"))

        continue



    # Match descriptors

    matches = flann.knnMatch(des_symbol, des_label, k=2)

   

    # Apply Lowe's ratio test to find good matches

    good_matches = []

    for match_pair in matches:

        if len(match_pair) == 2:

            m, n = match_pair

            if m.distance < 0.75 * n.distance:

                good_matches.append(m)



    MIN_MATCH_COUNT = 10

   

    # If the symbol is very small or simple, relax the requirement slightly

    if symbol_w < 50 or symbol_h < 50:

        MIN_MATCH_COUNT = 5

       

    if len(good_matches) > MIN_MATCH_COUNT:

        # Extract location of good matches

        src_pts = np.float32([kp_symbol[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        dst_pts = np.float32([kp_label[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

       

        # Find homography (transformation) matrix

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

       

        if M is not None:

            # Get the corners of the symbol image

            pts = np.float32([[0, 0], [0, symbol_h - 1], [symbol_w - 1, symbol_h - 1], [symbol_w - 1, 0]]).reshape(-1, 1, 2)

           

            # Project the corners into the base label

            dst = cv2.perspectiveTransform(pts, M)

           

            # Get bounding box around the transformed outline

            x_coords = [p[0][0] for p in dst]

            y_coords = [p[0][1] for p in dst]

           

            x1 = int(max(0, min(x_coords)))

            y1 = int(max(0, min(y_coords)))

            x2 = int(min(label_w, max(x_coords)))

            y2 = int(min(label_h, max(y_coords)))

           

            final_w = x2 - x1

            final_h = y2 - y1

           

            # Filter warped/invalid homographies (e.g. barcodes)

            is_convex = cv2.isContourConvex(np.int32(dst))

            contour_area = cv2.contourArea(np.int32(dst))

            box_area = final_w * final_h

           

            # Sanity check the detected box size

            valid_area = is_convex and box_area > 0 and (contour_area / box_area) > 0.4

           

            if valid_area and final_w > 10 and final_h > 10 and final_w < label_w * 0.5 and final_h < label_h * 0.5:

                # Confidence score is based on ratio of good matches
                confidence = len(good_matches) / len(kp_symbol)

                if len(good_matches) >= 20:
                    confidence = min(1.0, confidence + 0.3)
                
                # Filter out low-confidence "noise" SIFT matches
                # Raise bar for Sterile variants to avoid cross-word matching
                sift_floor = 0.70 if symbol_name.startswith("Sterile") else 0.25
                if confidence < sift_floor:
                    print(f"  {symbol_name:<35} -> Low confidence {confidence:.3f}")
                    not_detected.append((symbol_name, symbol_file.name, confidence, f"Low confidence: {confidence:.3f}"))
                    continue

               

                detected_symbols[symbol_name] = {

                    'confidence': confidence,

                    'coords': (x1, y1, x2, y2),

                    'center': ((x1 + x2) // 2, (y1 + y2) // 2),

                    'matches': len(good_matches),

                    'file': symbol_file.name,

                    'outline': dst # Keeps the true rotated outline

                }

                print(f"  {symbol_name:<35} -> DETECTED | Matches: {len(good_matches):>3} | Size: {final_w}x{final_h}")

            else:

                 print(f"  {symbol_name:<35} -> Invalid box ({final_w}x{final_h})")

                 not_detected.append((symbol_name, symbol_file.name, 0, f"Box invalid: {final_w}x{final_h}"))

        else:

            print(f"  {symbol_name:<35} -> Failed to compute transform")

            not_detected.append((symbol_name, symbol_file.name, 0, "No Transform"))

    else:

        print(f"  {symbol_name:<35} -> Not enough matches: {len(good_matches)}/{MIN_MATCH_COUNT}")

        not_detected.append((symbol_name, symbol_file.name, 0, f"Matches: {len(good_matches)}"))



# --- FALLBACK FOR MANUFACTURER SYMBOL AND SIMPLE GEOMETRICS ---
print("\n" + "="*130)
print("RUNNING FALLBACK FOR MANUFACTURER SYMBOL AND SIMPLE GEOMETRICS")
print("="*130)

for cand_name in ["Manufacture", "Manufacturer", "LOT", "REF", "EXCM", "Use_By_Date", "Logo", 
               "Depuy_LOGO", "MADE_IN", "MR", "Package_Is_Damaged", "Consult_IFU", 
               "Date_Of_Manufacture", "Do_Not_Resterilize", "Sterile_R", "Sterile_EO", 
               "Sterile_A", "MD", "UDI", "Flammable"]:
    cand_file = next((sf for sf in symbol_files if sf.stem == cand_name), None)
    if not cand_file: continue
    
    cand_img = cv2.imread(str(cand_file), 0)
    if cand_img is None: continue
    
    scales = np.linspace(0.5, 2.5, 30)
    # Expand scale reach for brand logos if needed
    if "Logo" in cand_name:
        scales = np.linspace(0.2, 2.5, 40)
        
    for scale in scales:
        resized_w = int(cand_img.shape[1] * scale)
        resized_h = int(cand_img.shape[0] * scale)
        if resized_h > label_h or resized_w > label_w or resized_h < 10 or resized_w < 10:
            continue
            
        resized = cv2.resize(cand_img, (resized_w, resized_h))
        res = cv2.matchTemplate(label_gray, resized, cv2.TM_CCOEFF_NORMED)
        
        # Adjust thresholds for stability
        threshold = 0.85
        if cand_name == "Manufacture": threshold = 0.65
        if cand_name == "Manufacturer": threshold = 0.65
        if cand_name == "LOT": threshold = 0.52
        if cand_name == "REF": threshold = 0.53
        if cand_name == "EXCM": threshold = 0.60
        if cand_name == "Use_By_Date": threshold = 0.65
        if cand_name == "Logo": threshold = 0.75
        if cand_name == "Depuy_LOGO": threshold = 0.75
        if cand_name == "MADE_IN": threshold = 0.80 # Strict to avoid false positives
        if cand_name == "Sterile_R": threshold = 0.75
        if cand_name == "Sterile_EO": threshold = 0.75
        if cand_name == "Sterile_A": threshold = 0.75
        if cand_name == "MD": threshold = 0.75
        if cand_name == "UDI": threshold = 0.75
        if cand_name == "Flammable": threshold = 0.75
        if cand_name == "Package_Is_Damaged": threshold = 0.75
        if cand_name == "Consult_IFU": threshold = 0.75
        if cand_name == "Date_Of_Manufacture": threshold = 0.75
        if cand_name == "Do_Not_Resterilize": threshold = 0.75
        
        locs = np.where(res >= threshold)
        for pt in zip(*locs[::-1]):
            x1, y1 = int(pt[0]), int(pt[1])
            x2, y2 = x1 + resized_w, y1 + resized_h
            
            patch = label_gray[y1:y2, x1:x2]
            ph, pw = patch.shape
            ch, cw = ph // 4, pw // 4
            center_patch = patch[ch:ph-ch, cw:pw-cw]
            
            if np.std(center_patch) < 25:
                continue
                
            conf = float(res[y1, x1])
            uid = f"{cand_name}_TM_{x1}_{y1}"
            
            detected_symbols[uid] = {
                'name': cand_name,
                'confidence': conf,
                'coords': (x1, y1, x2, y2),
                'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                'matches': int(conf * 100),
                'file': cand_file.name,
                'outline': np.float32([[[x1,y1]], [[x1,y2]], [[x2,y2]], [[x2,y1]]])
            }

# Post-processing: remove false LOT inside REF
ref_boxes = [info['coords'] for uid, info in detected_symbols.items() if 'REF' in uid]
keys_to_delete = []
for uid, info in detected_symbols.items():
    if 'LOT' in uid:
        cx, cy = info['center']
        for rx1, ry1, rx2, ry2 in ref_boxes:
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                keys_to_delete.append(uid)
                break
for uid in keys_to_delete:
    del detected_symbols[uid]

# Sort by confidence
sorted_symbols = sorted(detected_symbols.items(), key=lambda x: -x[1]['confidence'])



# Apply Non-Maximum Suppression (NMS) to eliminate overlapping boxes for the same region

def compute_iou(boxA, boxB):

    xA = max(boxA[0], boxB[0])

    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])

    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])

    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea) if (boxAArea + boxBArea - interArea) > 0 else 0



filtered_symbols = []

for symbol_name, info in sorted_symbols:

    keep = True

    for _, kept_info in filtered_symbols:

        if compute_iou(info['coords'], kept_info['coords']) > 0.3:

            keep = False

            break

    if keep:

        filtered_symbols.append((symbol_name, info))



sorted_symbols = filtered_symbols



print("\n" + "="*130)

print(f"DETECTION SUMMARY: {len(sorted_symbols)} symbols cleanly detected after NMS")

print("="*130)



# Draw bounding boxes on image

print("\n" + "="*130)

print("DRAWING BOUNDING BOXES ON LABEL IMAGE")

print("="*130)



annotated_img = label_img.copy()

annotation_h, annotation_w = annotated_img.shape[:2]



colors = [

    (0, 255, 0),      # Green

    (255, 0, 0),      # Blue  

    (0, 165, 255),    # Orange

    (255, 0, 255),    # Magenta

    (0, 255, 255),    # Yellow

    (128, 0, 255),    # Purple

    (255, 128, 0),    # Cyan

]



for idx, (symbol_name, info) in enumerate(sorted_symbols):

    color = colors[idx % len(colors)]

    x1, y1, x2, y2 = info['coords']

   

    # Draw simple rectangle

    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 4)

   

    text_x = x1

    text_y = max(20, y1 - 10)

   

    text = f"{symbol_name} (M:{info['matches']})"

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = 0.7

    thickness = 2

   

    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

   

    # Draw background for text

    bg_x1 = max(0, text_x - 6)

    bg_y1 = max(0, text_y - text_size[1] - 6)

    bg_x2 = min(annotation_w, text_x + text_size[0] + 6)

    bg_y2 = min(annotation_h, text_y + 3)

    cv2.rectangle(annotated_img, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)

   

    cv2.putText(annotated_img, text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)

   

    # Draw center point

    cx, cy = info['center']

    cv2.circle(annotated_img, (cx, cy), 5, (0, 255, 255), -1)



# Save annotated image

output_path = os.path.join(OUTPUT_FOLDER, "all_symbols_detection.jpg")

cv2.imwrite(output_path, annotated_img)

print(f"\nFinal annotated image saved: {output_path}")



print("Done!")

