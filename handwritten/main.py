import tensorflow as tf
from tensorflow.keras import layers, models

def train_and_save():
    # Load and Normalize
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # Architecture
    model = models.Sequential([
        layers.Flatten(input_shape=(28, 28)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("Starting training...")
    model.fit(x_train, y_train, epochs=5)
    
    print("\nFinal Evaluation:")
    model.evaluate(x_test, y_test)
    
    # Keeping it simple for the user
    print("\nModel trained successfully!")

if __name__ == "__main__":
    train_and_save()