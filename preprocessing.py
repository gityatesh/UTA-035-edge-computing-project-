import os
import zipfile
import shutil
import random
import glob
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np

def extract_dataset(zip_path: str, extract_to: str = "data/raw"):
    print(f"[INFO] Extracting '{zip_path}' to '{extract_to}'...")
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"[SUCCESS] Dataset successfully extracted to '{extract_to}'.")

def normalize_bbox(image_width: int, image_height: int, xmin: float, ymin: float, xmax: float, ymax: float):
    dw = 1.0 / image_width
    dh = 1.0 / image_height
    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0
    width = xmax - xmin
    height = ymax - ymin
    return round(x_center * dw, 6), round(y_center * dh, 6), round(width * dw, 6), round(height * dh, 6)

def convert_voc_to_yolo(xml_file: str, classes: list, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)
    filename = Path(xml_file).stem + ".txt"
    out_path = os.path.join(output_dir, filename)
    
    with open(out_path, 'w') as f_out:
        for obj in root.iter('object'):
            difficult = obj.find('difficult')
            difficult_val = difficult.text if difficult is not None else '0'
            cls_name = obj.find('name').text
            if cls_name not in classes or int(difficult_val) == 1:
                continue
            cls_id = classes.index(cls_name)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('ymin').text), 
                 float(xmlbox.find('xmax').text), float(xmlbox.find('ymax').text))
            bb = normalize_bbox(w, h, b[0], b[1], b[2], b[3])
            f_out.write(f"{cls_id} " + " ".join([str(a) for a in bb]) + '\n')

def mask_to_yolo_bboxes(mask_path: str, class_id: int):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"[WARNING] Could not read mask: {mask_path}")
        return []
    
    img_height, img_width = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    yolo_bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 5 or h < 5:
            continue
            
        x_center = np.clip((x + w / 2.0) / img_width, 0, 1)
        y_center = np.clip((y + h / 2.0) / img_height, 0, 1)
        norm_w = np.clip(w / img_width, 0, 1)
        norm_h = np.clip(h / img_height, 0, 1)
        
        yolo_bboxes.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
    return yolo_bboxes

def migrate_and_convert_defective_data(test_dir: str, mask_dir: str, output_img_dir: str, output_label_dir: str, class_id: int = 0):
    print(f"\n[INFO] Migrating defective images from '{test_dir}' and generating labels from '{mask_dir}'...")
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)
    
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    images = [f for f in glob.glob(os.path.join(test_dir, '**', '*.*'), recursive=True) if f.lower().endswith(valid_exts)]
    
    processed = 0
    for img_path in images:
        parent_dir = os.path.basename(os.path.dirname(img_path))
        if parent_dir.lower() == 'good':
            continue
            
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        new_base_name = f"{parent_dir}_{base_name}"
        
        dest_img_path = os.path.join(output_img_dir, new_base_name + os.path.splitext(img_path)[1])
        shutil.copy2(img_path, dest_img_path)
        
        possible_masks = [
            os.path.join(mask_dir, parent_dir, f"{base_name}_mask.png"),
            os.path.join(mask_dir, parent_dir, f"{base_name}_mask.bmp"),
            os.path.join(mask_dir, parent_dir, f"{base_name}.png"),
            os.path.join(mask_dir, parent_dir, f"{base_name}.bmp")
        ]
        
        for pm in possible_masks:
            if os.path.exists(pm):
                bboxes = mask_to_yolo_bboxes(pm, class_id)
                if bboxes:
                    with open(os.path.join(output_label_dir, new_base_name + '.txt'), 'w') as f:
                        f.write('\n'.join(bboxes) + '\n')
                break
        
        processed += 1
        
    print(f"[SUCCESS] Migrated {processed} defective images and generated labels.")

def convert_masks_to_yolo(mask_dir: str, output_label_dir: str, class_id: int = 0):
    print(f"\n[INFO] Reading masks from '{mask_dir}'...")
    os.makedirs(output_label_dir, exist_ok=True)
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    mask_files = [f for f in glob.glob(os.path.join(mask_dir, '**', '*.*'), recursive=True) if f.lower().endswith(valid_exts)]
    
    if not mask_files:
        print(f"[WARNING] No masks found in {mask_dir}!")
        return

    processed = 0
    total_masks = len(mask_files)
    print(f"[INFO] Found {total_masks} masks. Starting conversion...")
    
    for idx, mask_file in enumerate(mask_files, 1):
        bboxes = mask_to_yolo_bboxes(mask_file, class_id)
        if bboxes:
            base_name = os.path.splitext(os.path.basename(mask_file))[0]
            with open(os.path.join(output_label_dir, base_name + '.txt'), 'w') as f:
                f.write('\n'.join(bboxes) + '\n')
            processed += 1
            
        if idx % 50 == 0 or idx == total_masks:
            print(f" -> Converted mask {idx}/{total_masks}...")
            
    print(f"[SUCCESS] Converted {processed} masks to YOLO labels in '{output_label_dir}'.")

def split_and_organize_data(source_img_dir: str, source_label_dir: str, base_dest_dir: str = "data", split_ratio: tuple = (0.8, 0.1, 0.1)):
    print(f"\n[INFO] Splitting dataset from '{source_img_dir}' with ratio Train:{split_ratio[0]}, Val:{split_ratio[1]}, Test:{split_ratio[2]}...")
    train_r, val_r, test_r = split_ratio
    assert round(train_r + val_r + test_r, 5) == 1.0, "Split ratios must sum to 1.0"
    
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(base_dest_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(base_dest_dir, split, 'labels'), exist_ok=True)

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    if not os.path.exists(source_img_dir):
        print(f"[ERROR] Source image directory '{source_img_dir}' does not exist.")
        return

    all_images = [f for f in glob.glob(os.path.join(source_img_dir, '**', '*.*'), recursive=True) if f.lower().endswith(valid_extensions)]
    random.seed(42)
    random.shuffle(all_images)
    
    total_imgs = len(all_images)
    print(f"[INFO] Total images found: {total_imgs}")
    
    train_idx = int(total_imgs * train_r)
    val_idx = train_idx + int(total_imgs * val_r)
    datasets = {
        'train': all_images[:train_idx],
        'val': all_images[train_idx:val_idx],
        'test': all_images[val_idx:]
    }
    
    print("[INFO] Organizing files into train/val/test directories...")
    for split, images in datasets.items():
        processed = 0
        split_total = len(images)
        for img_path in images:
            img_basename = os.path.basename(img_path)
            shutil.copy2(img_path, os.path.join(base_dest_dir, split, 'images', img_basename))
            
            base_name = os.path.splitext(img_basename)[0]
            label_name = base_name + '.txt'
            src_label = os.path.join(source_label_dir, label_name)
            dest_label = os.path.join(base_dest_dir, split, 'labels', label_name)
            
            if os.path.exists(src_label):
                shutil.copy2(src_label, dest_label)
            else:
                open(dest_label, 'a').close()
                
            processed += 1
            if processed % 50 == 0 or processed == split_total:
                print(f"   -> {split.capitalize()}: copied {processed}/{split_total} files.")
                
    print("[SUCCESS] Dataset splitting and organization complete.")

def augment_image_and_labels(image: np.ndarray, bboxes: list):
    aug_image = image.copy()
    aug_bboxes = [list(box) for box in bboxes]
    h, w = aug_image.shape[:2]
    
    angle = random.uniform(-15, 15)
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    aug_image = cv2.warpAffine(aug_image, M, (w, h), borderValue=(0, 0, 0))
    
    new_bboxes = []
    for box in aug_bboxes:
        cls_id, xc, yc, bw, bh = box
        xc_abs, yc_abs = xc * w, yc * h
        bw_abs, bh_abs = bw * w, bh * h
        
        corners = np.array([[-bw_abs/2, -bh_abs/2], [bw_abs/2, -bh_abs/2], [bw_abs/2, bh_abs/2], [-bw_abs/2, bh_abs/2]])
        rot_mat = np.array([[M[0,0], M[0,1]], [M[1,0], M[1,1]]])
        rotated_corners = np.dot(corners, rot_mat.T)
        new_center = np.dot(M[:,:2], np.array([xc_abs, yc_abs])) + M[:,2]
        
        min_x, max_x = np.min(rotated_corners[:,0]), np.max(rotated_corners[:,0])
        min_y, max_y = np.min(rotated_corners[:,1]), np.max(rotated_corners[:,1])
        
        new_xc, new_yc = new_center[0] / w, new_center[1] / h
        new_bw, new_bh = (max_x - min_x) / w, (max_y - min_y) / h
        
        if 0 < new_xc < 1 and 0 < new_yc < 1:
            new_bboxes.append([cls_id, np.clip(new_xc, 0, 1), np.clip(new_yc, 0, 1), np.clip(new_bw, 0, 1), np.clip(new_bh, 0, 1)])
            
    aug_bboxes = new_bboxes
    if random.random() > 0.5:
        aug_image = cv2.flip(aug_image, 1)
        for box in aug_bboxes: box[1] = 1.0 - box[1] 
    if random.random() > 0.5:
        aug_image = cv2.flip(aug_image, 0)
        for box in aug_bboxes: box[2] = 1.0 - box[2]
    if random.random() > 0.5:
        aug_image = cv2.convertScaleAbs(aug_image, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-40, 40))
        
    return aug_image, aug_bboxes

def augment_defective_images(train_img_dir: str, train_label_dir: str, target_defect_count: int = 1000):
    print(f"\n[INFO] Starting dataset augmentation in '{train_img_dir}'...")
    
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    if not os.path.exists(train_img_dir):
        print(f"[ERROR] Directory '{train_img_dir}' does not exist.")
        return
        
    images = [f for f in glob.glob(os.path.join(train_img_dir, '**', '*.*'), recursive=True) if f.lower().endswith(valid_exts)]
    
    defective_pairs = []
    print("[INFO] Scanning for defective images (images with non-empty label files)...")
    for img_path in images:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(train_label_dir, base_name + '.txt')
        if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
            defective_pairs.append((img_path, label_path))
            
    current_count = len(defective_pairs)
    if current_count == 0:
        print("[WARNING] No defective images found. Ensure your dataset is properly structured before augmenting.")
        return
        
    print(f"[INFO] Found {current_count} defective images. Target total pool is {target_defect_count}.")
    
    augmentations_needed = target_defect_count - current_count
    if augmentations_needed <= 0:
        print("[INFO] Target defect count already reached. No further augmentation needed.")
        return
        
    print(f"[INFO] Generating {augmentations_needed} new augmented defective images...")
    generated = 0
    
    while generated < augmentations_needed:
        img_path, label_path = random.choice(defective_pairs)
        image = cv2.imread(img_path)
        if image is None: continue
            
        bboxes = []
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    try: bboxes.append([int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
                    except ValueError: continue
                        
        aug_img, aug_bboxes = augment_image_and_labels(image, bboxes)
        new_base_name = f"{os.path.splitext(os.path.basename(img_path))[0]}_aug_{generated}"
        cv2.imwrite(os.path.join(train_img_dir, new_base_name + ".jpg"), aug_img)
        
        with open(os.path.join(train_label_dir, new_base_name + ".txt"), 'w') as f:
            for box in aug_bboxes:
                f.write(f"{box[0]} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f} {box[4]:.6f}\n")
                
        generated += 1
        
        if generated % 50 == 0 or generated == augmentations_needed:
            print(f" -> Generating augmented image {generated}/{augmentations_needed}...")
            
    print(f"[SUCCESS] Augmentation complete! Expanded the defective training pool from {current_count} to {current_count + generated}.")

def create_val_split(split_ratio=0.2):
    print(f"\n[INFO] Creating validation split (Ratio: {split_ratio})...")
    train_img_dir = 'data/train/images'
    train_label_dir = 'data/train/labels'
    val_img_dir = 'data/val/images'
    val_label_dir = 'data/val/labels'
    
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)
    
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
    if not os.path.exists(train_img_dir):
        print(f"[WARNING] {train_img_dir} does not exist.")
        return
        
    images = [f for f in os.listdir(train_img_dir) if f.lower().endswith(valid_exts)]
    
    if not images:
        print(f"[WARNING] No images found in {train_img_dir} to split!")
        return
        
    random.seed(42)
    random.shuffle(images)
    
    split_idx = int(len(images) * split_ratio)
    val_images = images[:split_idx]
    
    print(f"[INFO] Moving {len(val_images)} images and labels to validation set...")
    
    moved = 0
    for img_name in val_images:
        src_img = os.path.join(train_img_dir, img_name)
        dst_img = os.path.join(val_img_dir, img_name)
        shutil.move(src_img, dst_img)
        
        base_name = os.path.splitext(img_name)[0]
        label_name = base_name + '.txt'
        src_label = os.path.join(train_label_dir, label_name)
        dst_label = os.path.join(val_label_dir, label_name)
        
        if os.path.exists(src_label):
            shutil.move(src_label, dst_label)
            
        moved += 1
        
    print(f"[SUCCESS] Moved {moved} items to validation set.")

if __name__ == "__main__":
    print("[INFO] Starting Manual Override...")
    
    # 1. Migrate defective images and create YOLO labels FIRST
    print("[INFO] Step 1: Migrating Defective Images & Converting Masks to Labels")
    migrate_and_convert_defective_data('data/test', 'data/ground_truth', 'data/train/images', 'data/train/labels')
    
    # 2. NOW that labels and images exist, run the augmentation
    print("[INFO] Step 2: Augmenting Defective Images")
    augment_defective_images('data/train/images', 'data/train/labels') 
    
    # 3. Create Validation Split
    print("[INFO] Step 3: Creating Validation Split")
    create_val_split()
    
    print("[SUCCESS] Manual Override Complete. Check your folders!")
