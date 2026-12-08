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
    backbone = tf.keras.applications.ResNet50(
        include_top=False, weights=weights, input_shape=input_shape
    )
    backbone.trainable = True

    inputs = layers.Input(shape=input_shape, name='fundus_image')
    # Dataset loader supplies RGB values in [0, 1]; ResNet50 preprocessing
    # expects the original [0, 255] scale before channel-wise centering.
    scaled = layers.Rescaling(255.0, name='restore_pixel_scale')(inputs)
    preprocessed = tf.keras.applications.resnet50.preprocess_input(scaled)

    encoder = Model(
        backbone.input,
        [
            backbone.get_layer('conv1_relu').output,
            backbone.get_layer('conv2_block3_out').output,
            backbone.get_layer('conv3_block4_out').output,
            backbone.get_layer('conv4_block6_out').output,
            backbone.output,
        ],
        name='resnet50_encoder',
    )
    skip1, skip2, skip3, skip4, x = encoder(preprocessed)

    for filters, skip in zip([256, 128, 64, 32], [skip4, skip3, skip2, skip1]):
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
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    denominator = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
    return tf.reduce_mean((2.0 * intersection + smooth) / (denominator + smooth))

def dice_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    denominator = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - tf.reduce_mean(dice)

def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)
