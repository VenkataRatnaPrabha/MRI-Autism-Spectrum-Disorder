import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, Dense, Dropout, BatchNormalization, Add, Flatten
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Sample simulated data
selected_features = ['surface_area', 'homogeneity', 'brain_regions_3D_shape']
df = pd.DataFrame(np.random.rand(1000, len(selected_features)), columns=selected_features)

def generate_labels(X):
    conditions = [
        (X['surface_area'] < 0.3),
        (X['surface_area'] >= 0.3) & (X['surface_area'] < 0.7),
        (X['surface_area'] >= 0.7)
    ]
    choices = ['mild', 'moderate', 'severe']
    return np.select(conditions, choices, default='mild')

y = generate_labels(df[selected_features])

# Prepare features and labels for training
X_selected = df[selected_features]
y_encoded = pd.Series(y).map({'mild': 0, 'moderate': 1, 'severe': 2}).to_numpy()
y_categorical = to_categorical(y_encoded)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X_selected, y_categorical, test_size=0.2, random_state=42)

# Reshape the input data to 3D, suitable for CNN (samples, features, 1 channel)
X_train_reshaped = X_train.values.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_reshaped = X_test.values.reshape(X_test.shape[0], X_test.shape[1], 1)

# Define the Hybrid CNN model
def HybridCNN(input_shape, num_classes=3):
    inputs = Input(shape=input_shape)

    # 1D Convolutional Layers to learn local patterns
    x = Conv1D(64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.4)(x)

    x = Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.4)(x)

    # Flatten the features and add fully connected layers
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)

    # Residual connection: connect the input to the Dense layer
    residual = Dense(256)(inputs)
    x = Add()([x, residual])

    # Final classification layer with Softmax activation
    outputs = Dense(num_classes, activation='softmax')(x)

    # Model
    model = Model(inputs, outputs)
    return model

# Compile the model
model = HybridCNN(input_shape=(X_train_reshaped.shape[1], 1))
model.compile(optimizer=Adam(learning_rate=0.0001), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

# Callbacks
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train the model
history = model.fit(X_train_reshaped, y_train, epochs=100, batch_size=64, validation_split=0.2,
                    callbacks=[early_stopping, reduce_lr])

# Predict and calculate metrics
y_pred = model.predict(X_test_reshaped)
y_pred_classes = np.argmax(y_pred, axis=1)
y_test_classes = np.argmax(y_test, axis=1)

# Calculate metrics
accuracy = accuracy_score(y_test_classes, y_pred_classes)
precision = precision_score(y_test_classes, y_pred_classes, average='weighted')
recall = recall_score(y_test_classes, y_pred_classes, average='weighted')
f1 = f1_score(y_test_classes, y_pred_classes, average='weighted')
roc_auc = roc_auc_score(y_test, y_pred, multi_class='ovr')

# Print metrics
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"AUC: {roc_auc:.4f}")
