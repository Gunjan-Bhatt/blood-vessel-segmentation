import argparse
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from src.model import dice_coefficient, combined_loss

def main():
    parser=argparse.ArgumentParser(description='Predict a retinal vessel mask')
    parser.add_argument('--image',required=True); parser.add_argument('--output',default='prediction.png')
    parser.add_argument('--model',default='models/best_vessel_model.keras')
    args=parser.parse_args()
    if not Path(args.model).exists(): raise FileNotFoundError(f'Model not found: {args.model}. Train first.')
    image=cv2.imread(args.image,cv2.IMREAD_COLOR)
    if image is None: raise FileNotFoundError(args.image)
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    resized=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA).astype('float32')/255.0
    model=tf.keras.models.load_model(args.model,custom_objects={'combined_loss':combined_loss,'dice_coefficient':dice_coefficient})
    probability=model.predict(resized[None,...],verbose=0)[0,...,0]
    mask=(probability>=0.5).astype('uint8')*255
    output=cv2.resize(mask,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(args.output,output)
    print(f'Saved binary vessel mask to {args.output}')
if __name__=='__main__': main()
