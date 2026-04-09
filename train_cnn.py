import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models


def build_datasets(data_dir: str, img_size=(224, 224), batch_size=32):
    data_dir = Path(data_dir)
    train_dir = data_dir / 'train'
    val_dir = data_dir / 'validation'

    assert train_dir.exists(), f"Missing train dir: {train_dir}"
    assert val_dir.exists(), f"Missing validation dir: {val_dir}"

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='categorical',
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir,
        labels='inferred',
        label_mode='categorical',
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = train_ds.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


def build_model(num_classes: int, img_size=(224, 224), weights='imagenet'):
    if weights == 'none':
        weights = None
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*img_size, 3),
        include_top=False,
        weights=weights
    )
    base.trainable = False  # fine-tune later

    inputs = layers.Input(shape=(*img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model, base


def main():
    parser = argparse.ArgumentParser(description='Train CNN on expanded_dataset using transfer learning')
    parser.add_argument('--data_dir', type=str, default='expanded_dataset')
    parser.add_argument('--img_size', type=int, nargs=2, default=[224, 224])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--out_model', type=str, default='cnn_model.keras')
    parser.add_argument('--out_info', type=str, default='cnn_model_info.json')
    parser.add_argument('--weights', type=str, default='imagenet', choices=['imagenet', 'none'])
    args = parser.parse_args()

    train_ds, val_ds, class_names = build_datasets(
        args.data_dir, tuple(args.img_size), args.batch_size
    )

    model, base = build_model(num_classes=len(class_names), img_size=tuple(args.img_size), weights=args.weights)

    ckpt_path = 'checkpoints/cnn_best.keras'
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=3, mode='max', restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6, verbose=1
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    # Optional fine-tuning: unfreeze top layers of base model
    base.trainable = True
    # Freeze most layers, unfreeze last ~40 layers
    for layer in base.layers[:-40]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history_ft = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(5, args.epochs // 2),
        callbacks=callbacks
    )

    # Save final model
    model.save(args.out_model)

    # Evaluate
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)

    info = {
        'model_name': 'CNN Banana Leaf Disease Classifier',
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'img_size': args.img_size,
        'batch_size': args.batch_size,
        'epochs_initial': args.epochs,
        'epochs_finetune': max(5, args.epochs // 2),
        'val_accuracy': float(val_acc),
        'class_names': class_names,
        'checkpoint': ckpt_path,
        'model_path': args.out_model
    }

    with open(args.out_info, 'w') as f:
        json.dump(info, f, indent=2)

    print('\nTraining complete.')
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Saved model to: {args.out_model}")
    print(f"Saved info to: {args.out_info}")


if __name__ == '__main__':
    main()
