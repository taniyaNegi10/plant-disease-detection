
from pathlib import Path
import tensorflow as tf
from sklearn.model_selection import train_test_split

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
DATASET_PATH = Path("dataset")
SEED = 42


def get_dataset():

    class_names = sorted([
        folder.name for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    ])

    class_to_index = {
        name: index for index, name in enumerate(class_names)
    }

    image_paths = []
    labels = []

    for class_name in class_names:
        folder = DATASET_PATH / class_name

        for file in folder.iterdir():
            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                image_paths.append(str(file))
                labels.append(class_to_index[class_name])

    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(
            image, channels=3, expand_animations=False
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        image = image / 255.0

        return image, label

    def create_pipeline(paths, labels, training=False):

        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        if training:
            dataset = dataset.shuffle(
                buffer_size=len(paths),
                seed=SEED
            )

        dataset = dataset.map(
            load_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        dataset = dataset.batch(BATCH_SIZE)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    train_ds = create_pipeline(X_train, y_train, True)
    val_ds = create_pipeline(X_val, y_val)
    test_ds = create_pipeline(X_test, y_test)

    print("Classes:", len(class_names))
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Testing images:", len(X_test))

    return train_ds, val_ds, test_ds, class_names, y_train


if __name__ == "__main__":
    train_ds, val_ds, test_ds, class_names, y_train = get_dataset()

    for images, labels in train_ds.take(1):
        print("Batch image shape:", images.shape)
        print("Batch label shape:", labels.shape)

    print("Data pipeline working!")
