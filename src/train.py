import argparse
from pathlib import Path
import tensorflow as tf
from src.data import make_dataset
from src.model import build_model, combined_loss, dice_coefficient

def main():
    parser=argparse.ArgumentParser(description='Train retinal vessel segmentation model')
    parser.add_argument('--data',default='data'); parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=4); parser.add_argument('--no-pretrained',action='store_true')
    args=parser.parse_args()
    train_ds,n_train=make_dataset(args.data,'train',args.batch_size,shuffle=True)
    val_ds,n_val=make_dataset(args.data,'val',args.batch_size)
    print(f'Train pairs: {n_train}; validation pairs: {n_val}')
    model=build_model(pretrained=not args.no_pretrained)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),loss=combined_loss,metrics=[dice_coefficient])
    out=Path('models'); out.mkdir(parents=True,exist_ok=True)
    callbacks=[tf.keras.callbacks.ModelCheckpoint(out/'best_vessel_model.keras',monitor='val_dice_coefficient',mode='max',save_best_only=True),tf.keras.callbacks.EarlyStopping(monitor='val_dice_coefficient',mode='max',patience=7,restore_best_weights=True)]
    history=model.fit(train_ds,validation_data=val_ds,epochs=args.epochs,callbacks=callbacks)
    model.save(out/'vessel_model_final.keras')
    print('Training complete. Best validation Dice is available in the training log/history.')
if __name__=='__main__': main()
