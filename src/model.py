import tensorflow as tf
from tensorflow.keras import layers, Model

def conv_block(x, filters, name):
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False, name=f'{name}_conv1')(x)
    x = layers.BatchNormalization(name=f'{name}_bn1')(x)
    x = layers.Activation('relu', name=f'{name}_relu1')(x)
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False, name=f'{name}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name}_bn2')(x)
    return layers.Activation('relu', name=f'{name}_relu2')(x)

def build_model(input_shape=(256, 256, 3), pretrained=True):
    weights = 'imagenet' if pretrained else None
    encoder = tf.keras.applications.ResNet50(include_top=False, weights=weights, input_shape=input_shape)
    encoder.trainable = True
    inputs = encoder.input
    skips = [encoder.get_layer(n).output for n in ['conv1_relu','conv2_block3_out','conv3_block4_out','conv4_block6_out']]
    x = encoder.output
    for filters, skip in zip([256,128,64,32], reversed(skips)):
        x = layers.UpSampling2D(interpolation='bilinear')(x)
        x = layers.Concatenate()([x, skip])
        x = conv_block(x, filters, f'decoder_{filters}')
    x = layers.UpSampling2D(size=2, interpolation='bilinear')(x)
    x = conv_block(x, 16, 'decoder_final')
    outputs = layers.Conv2D(1, 1, activation='sigmoid', name='vessel_probability')(x)
    return Model(inputs, outputs, name='resnet50_unet_vessel_segmentation')

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred >= 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
    denominator = tf.reduce_sum(y_true + y_pred, axis=[1,2,3])
    return tf.reduce_mean((2.0 * intersection + smooth) / (denominator + smooth))

def dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1,2,3])
    denominator = tf.reduce_sum(y_true + y_pred, axis=[1,2,3])
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - tf.reduce_mean(dice)

def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)
