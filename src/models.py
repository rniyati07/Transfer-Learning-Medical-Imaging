"""Scratch comparator and shared classification head."""
import tensorflow as tf
from src.data_pipeline import model_normalization


def classifier_head(x):
    layers = tf.keras.layers
    x = layers.GlobalAveragePooling2D(name='global_average_pool')(x)
    x = layers.Dense(128, activation='relu', name='head_dense')(x)
    x = layers.Dropout(0.3, name='head_dropout')(x)
    return layers.Dense(7, activation='softmax', name='class_probabilities')(x)


def build_custom_cnn():
    layers = tf.keras.layers
    inputs = tf.keras.Input((224, 224, 3), dtype='float32', name='rgb_image')
    x = model_normalization('custom_cnn')(inputs)
    for i, filters in enumerate((32, 64, 128), 1):
        x = layers.Conv2D(filters, 3, padding='same', strides=1,
                          use_bias=False, name=f'block{i}_conv')(x)
        x = layers.BatchNormalization(name=f'block{i}_bn')(x)
        x = layers.ReLU(name=f'block{i}_relu')(x)
        x = layers.MaxPooling2D(2, strides=2, name=f'block{i}_pool')(x)
    return tf.keras.Model(inputs, classifier_head(x), name='custom_cnn')
