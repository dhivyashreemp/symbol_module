import cv2
import numpy as np
import os
from pathlib import Path
import math

# Configuration
SYMBOL_FOLDER = "symbols"
BASE_IMAGE = "Base_Label.png"
CHILD_IMAGES = {
    "sym_removed": "C1.png"
}
OUTPUT_FOLDER = "output"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def run_robust_detection(image_path, symbol_files):
    """Encapsulates the exact proven logic from detect_all_symbols.py"""
    label_img = cv2.imread(image_path)
    if label_img is None:
        return []
        
    label_gray = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
    label_h, label_w = label_gray.shape

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    label_enhanced = clahe.apply(label_gray)

    sift = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=20)
    kp_label, des_label = sift.detectAndCompute(label_enhanced, None)
    
    if des_label is None:
        return []

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    detected_symbols = {}

    for symbol_file in symbol_files:
        symbol_path = str(symbol_file)
        symbol_img = cv2.imread(symbol_path, 0)
        
        if symbol_img is None: continue

        symbol_name = symbol_file.stem
        symbol_enhanced = clahe.apply(symbol_img)
        
        min_dim = min(symbol_enhanced.shape[0], symbol_enhanced.shape[1])
        if min_dim < 150:
            scale = 150 / float(min_dim)
            symbol_enhanced = cv2.resize(symbol_enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            
        symbol_h, symbol_w = symbol_enhanced.shape
        kp_symbol, des_symbol = sift.detectAndCompute(symbol_enhanced, None)
        
        if des_symbol is None or len(kp_symbol) < 5: continue

        matches = flann.knnMatch(des_symbol, des_label, k=2)
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        MIN_MATCH_COUNT = 10
        if symbol_w < 50 or symbol_h < 50:
            MIN_MATCH_COUNT = 5
            
        if len(good_matches) > MIN_MATCH_COUNT:
            src_pts = np.float32([kp_symbol[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_label[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if M is not None:
                pts = np.float32([[0, 0], [0, symbol_h - 1], [symbol_w - 1, symbol_h - 1], [symbol_w - 1, 0]]).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(pts, M)
                
                x_coords = [p[0][0] for p in dst]
                y_coords = [p[0][1] for p in dst]
                
                x1 = int(max(0, min(x_coords)))
                y1 = int(max(0, min(y_coords)))
                x2 = int(min(label_w, max(x_coords)))
                y2 = int(min(label_h, max(y_coords)))
                
                final_w = x2 - x1
                final_h = y2 - y1
                
                is_convex = cv2.isContourConvex(np.int32(dst))
                contour_area = cv2.contourArea(np.int32(dst))
                box_area = final_w * final_h
                
                valid_area = is_convex and box_area > 0 and (contour_area / box_area) > 0.4
                
                if valid_area and final_w > 10 and final_h > 10 and final_w < label_w * 0.5 and final_h < label_h * 0.5:
                    confidence = len(good_matches) / len(kp_symbol)
                    if len(good_matches) >= 20: 
                        confidence = min(1.0, confidence + 0.3)
                    
                    # Raise bar for Sterile variants to avoid cross-word matching
                    sift_floor = 0.70 if symbol_name.startswith("Sterile") else 0.25
                    if confidence < sift_floor:
                        continue
                    
                    detected_symbols[symbol_name] = {
                        'name': symbol_name,
                        'confidence': confidence,
                        'coords': (x1, y1, x2, y2),
                        'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                        'matches': len(good_matches),
                        'file': symbol_file.name,
                        'outline': dst
                    }

    # --- FALLBACK FOR MANUFACTURER SYMBOL AND OTHERS ---
    tm_list = ["Manufacture", "Manufacturer", "LOT", "REF", "EXCM", "Use_By_Date", "Logo", 
               "Depuy_LOGO", "MADE_IN", "MR", "Package_Is_Damaged", "Consult_IFU", 
               "Date_Of_Manufacture", "Do_Not_Resterilize", "Sterile_R", "Sterile_EO", 
               "Sterile_A", "MD", "UDI", "Flammable"]
    for cand_name in tm_list:
        cand_file = next((sf for sf in symbol_files if sf.stem == cand_name), None)
        if not cand_file: continue
        
        cand_img = cv2.imread(str(cand_file), 0)
        if cand_img is None: continue
        
        scales = np.linspace(0.5, 2.5, 30)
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
            if cand_name == "MR": threshold = 0.75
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

    # Post processing for LOT false positive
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

    sorted_symbols = sorted(detected_symbols.items(), key=lambda x: -x[1]['confidence'])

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
    for symbol_id, info in sorted_symbols:
        keep = True
        for _, kept_info in filtered_symbols:
            if compute_iou(info['coords'], kept_info['coords']) > 0.3:
                keep = False
                break
        if keep:
            filtered_symbols.append((symbol_id, info))

    return filtered_symbols


def analyze_symbol_changes(base_detections, child_detections):
    """Analyze which symbols are present, removed, or mispositioned."""
    # Group detections by symbol name
    base_grouped = {}
    for uid, info in base_detections:
        # Normalize name by stripping TM suffix
        name = info['name'].split('_TM_')[0]
        if name not in base_grouped: base_grouped[name] = []
        base_grouped[name].append(info)
        
    child_grouped = {}
    for uid, info in child_detections:
        # Normalize name by stripping TM suffix
        name = info['name'].split('_TM_')[0]
        if name not in child_grouped: child_grouped[name] = []
        child_grouped[name].append(info)

    matches = []
    added = []
    removed = []
    repositioned = []
    
    # Position tolerance threshold (pixels)
    POS_TOLERANCE = 45

    # Check each symbol found in the base label against child label
    for name, base_instances in base_grouped.items():
        child_instances = child_grouped.get(name, [])
        
        # Determine status for each instance of this symbol in the base label
        for b_info in base_instances:
            b_cx, b_cy = b_info['center']
            
            # Find the closest matching symbol in the child
            closest_c_info = None
            min_dist = float('inf')
            
            for c_info in child_instances:
                c_cx, c_cy = c_info['center']
                dist = math.sqrt((b_cx - c_cx)**2 + (b_cy - c_cy)**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_c_info = c_info
                    
            if closest_c_info is None:
                # No symbols of this type found at all in child
                removed.append({
                    'name': name,
                    'base_info': b_info
                })
            else:
                # Check distance to see if it moved
                if min_dist > POS_TOLERANCE:
                     repositioned.append({
                         'name': name,
                         'base_info': b_info,
                         'child_info': closest_c_info,
                         'distance': min_dist
                     })
                     # remove from child_instances so it doesn't get double-matched or marked as added
                     child_instances.remove(closest_c_info)
                else:
                     matches.append({
                         'name': name,
                         'base_info': b_info,
                         'child_info': closest_c_info
                     })
                     child_instances.remove(closest_c_info)
        
        # Any remaining child_instances for this symbol are "added"
        for c_info in child_instances:
            added.append({
                'name': name,
                'child_info': c_info
            })

    # Any child instances that were never matched to a base instance (i.e., for names not in base_grouped) are "new" or "added"
    # This handles cases where a symbol name exists in child but not in base at all.
    for name, child_instances in child_grouped.items():
        if name not in base_grouped: # If this symbol name was not in the base image at all
            for c_info in child_instances:
                added.append({
                    'name': name,
                    'child_info': c_info
                })

    return matches, added, removed, repositioned


def draw_comparison_visualization(base_img, child_img, matches, added, removed, repositioned, output_path):
    """Draw bounding boxes showing presence/absence/repositioned."""
    annotated_img = child_img.copy()

    # Draw PRESENT symbols (Green) - SKIPPED TO FOCUS ON CHANGES
    # for match in matches:
    #     info = match['child_info']
    #     name = match['name']
    #     color = (0, 255, 0) # Green 
    #     
    #     cv2.polylines(annotated_img, [np.int32(info['outline'])], True, color, 2, cv2.LINE_AA)
    #     
    #     c_rect = cv2.boundingRect(np.int32(info['outline']))
    #                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Draw REPOSITIONED symbols (Orange)
    for mis in repositioned:
        b_info = mis['base_info']
        c_info = mis['child_info']
        name = mis['name']
        color = (0, 165, 255) # Orange in BGR
        
        # Draw box at new position
        cv2.polylines(annotated_img, [np.int32(c_info['outline'])], True, color, 4, cv2.LINE_AA)
        
        # Draw arrow from old position geometry center to new position geometry center
        b_rect = cv2.boundingRect(np.int32(b_info['outline']))
        b_cx = b_rect[0] + b_rect[2]//2
        b_cy = b_rect[1] + b_rect[3]//2
        
        c_rect = cv2.boundingRect(np.int32(c_info['outline']))
        c_cx = c_rect[0] + c_rect[2]//2
        c_cy = c_rect[1] + c_rect[3]//2
        
        cv2.putText(annotated_img, f"{name} (REPOSITIONED)", (c_rect[0], c_rect[1]-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.arrowedLine(annotated_img, (b_cx, b_cy), (c_cx, c_cy), color, 3, tipLength=0.2)
        
    # Draw REMOVED symbols (Red)
    for rem in removed:
        info = rem['base_info']
        name = rem['name']
        color = (0, 0, 255) # Red
        
        # Draw dotted bounding box at the location it SHOULD be
        x1, y1, w, h = cv2.boundingRect(np.int32(info['outline']))
        x2, y2 = x1 + w, y1 + h
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 4)
        cv2.putText(annotated_img, f"{name} (REMOVED)", (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw ADDED symbols (Blue)
    for add in added:
        info = add['child_info']
        name = add['name']
        color = (255, 0, 0) # Blue
        
        cv2.polylines(annotated_img, [np.int32(info['outline'])], True, color, 4, cv2.LINE_AA)
        
        y_coords = [p[0][1] for p in info['outline']]
        top_y = min(y_coords)
        text_x = int(info['outline'][y_coords.index(top_y)][0][0])
        text_y = int(top_y) - 10
        
        cv2.putText(annotated_img, f"{name} (NEW)", (text_x, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(output_path, annotated_img)
    return annotated_img

# Main execution
if __name__ == "__main__":
    print("="*80)
    print("SYMBOL VERIFICATION: BASE vs CHILD IMAGES (REFINED VERSION)")
    print("="*80)

    # Get symbol files
    symbol_files = []
    for ext in ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:
        symbol_files.extend(Path(SYMBOL_FOLDER).glob(ext))

    symbol_files_unique = {}
    for sf in symbol_files:
        if sf.stem not in symbol_files_unique:
            symbol_files_unique[sf.stem] = sf

    symbol_files = list(symbol_files_unique.values())
    symbol_files = sorted(symbol_files)

    print(f"Found {len(symbol_files)} symbol files")

    # Detect symbols in base image
    print("\nDetecting target symbols in base image...")
    base_detections = run_robust_detection(BASE_IMAGE, symbol_files)
    print(f"Found {len(base_detections)} distinct symbols in base image.")

    # Process each child image
    for child_name, child_path in CHILD_IMAGES.items():
        if not os.path.exists(child_path):
            print(f"\nSkipping {child_name} - child image file missing: {child_path}")
            continue

        print(f"\n{'='*50}")
        print(f"ANALYZING CHILD IMAGE: {child_name.upper()}")
        print(f"{'='*50}")

        print("Detecting target symbols in child image...")
        child_detections = run_robust_detection(child_path, symbol_files)
        print(f"Found {len(child_detections)} distinct symbols in child image.")

        matches, added, removed, repositioned = analyze_symbol_changes(base_detections, child_detections)

        print("\nCOMPARISON RESULTS:")
        print(f"  [+] Present: {len(matches)}")
        print(f"  [*] New: {len(added)}")
        print(f"  [-] Removed: {len(removed)}")
        print(f"  [~] Repositioned: {len(repositioned)}")

        if matches:
            print("\nPRESENT:")
            for m in matches:
                print(f"  [+] {m['name']}")
                
        if added:
            print("\nNEW (ADDED):")
            for a in added:
                print(f"  [*] {a['name']}")

        if removed:
            print("\nREMOVED:")
            for m in removed:
                print(f"  [-] {m['name']}")
                
        if repositioned:
            print("\nREPOSITIONED:")
            for m in repositioned:
                print(f"  [~] {m['name']} (Repositioned {m['distance']:.1f} pixels)")

        child_img = cv2.imread(child_path)
        output_path = os.path.join(OUTPUT_FOLDER, f"symbol_verification_{child_name}.jpg")
        draw_comparison_visualization(cv2.imread(BASE_IMAGE), child_img, matches, added, removed, repositioned, output_path)

    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80)
