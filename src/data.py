from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

IMAGE_SIZE=(256,256)
VALID_EXTS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}

def paired_paths(root, split):
    image_dir=Path(root)/split/'images'; mask_dir=Path(root)/split/'masks'
    if not image_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(f'Expected {image_dir} and {mask_dir}')
    images=sorted(p for p in image_dir.iterdir() if p.suffix.lower() in VALID_EXTS)
    pairs=[]
    for image in images:
        mask=mask_dir/image.name
        if mask.exists(): pairs.append((image,mask))
    if not pairs: raise ValueError(f'No matching image/mask pairs found for split {split}')
    return pairs

def load_pair(image_path, mask_path):
    image=cv2.imread(str(image_path),cv2.IMREAD_COLOR)
    mask=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None: raise ValueError(f'Could not read pair: {image_path}, {mask_path}')
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    image=cv2.resize(image,IMAGE_SIZE,interpolation=cv2.INTER_AREA).astype('float32')/255.0
    mask=cv2.resize(mask,IMAGE_SIZE,interpolation=cv2.INTER_NEAREST)
    mask=(mask>0).astype('float32')[...,None]
    return image,mask

def make_dataset(root, split, batch_size, shuffle=False):
    pairs=paired_paths(root,split)
    def generator():
        for image_path,mask_path in pairs:
            yield load_pair(image_path,mask_path)
    ds=tf.data.Dataset.from_generator(generator,output_signature=(
        tf.TensorSpec((256,256,3),tf.float32),tf.TensorSpec((256,256,1),tf.float32)))
    if shuffle: ds=ds.shuffle(len(pairs),seed=42)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE),len(pairs)
