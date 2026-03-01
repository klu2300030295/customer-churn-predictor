import tensorflow as tf
from sklearn.model_selection import train_test_split
from preprocess import load_and_preprocess
import numpy as np

# --------------------------------------------------
# Load Dataset (4 Features Only)
# --------------------------------------------------

X, y, feature_names = load_and_preprocess(
    r"C:\Users\hp\Downloads\archive (4)"
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# Build Improved Model
# --------------------------------------------------

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),   # Proper input layer (removes warning)
    
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(16, activation='relu'),

    tf.keras.layers.Dense(1, activation='sigmoid')
])

# --------------------------------------------------
# Compile Model
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --------------------------------------------------
# Add Early Stopping (Prevents Overfitting)
# --------------------------------------------------

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# --------------------------------------------------
# Train Model
# --------------------------------------------------

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# --------------------------------------------------
# Evaluate Model
# --------------------------------------------------

loss, acc = model.evaluate(X_test, y_test, verbose=0)

print("\n----------------------------------------")
print(f"Test Accuracy: {acc:.4f}")
print("----------------------------------------\n")

# --------------------------------------------------
# Save Model
# --------------------------------------------------

model.save("model.h5")

print("✅ Improved model trained and saved successfully!")