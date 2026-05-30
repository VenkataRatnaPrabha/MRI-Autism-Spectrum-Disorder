import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization, Add, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import InceptionV3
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

# Define the GoogleNet (InceptionV3) model
def GoogleNet_Model(input_shape, num_classes=3):
    inputs = Input(shape=input_shape)
    
    # Use InceptionV3 as a feature extractor
    base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False  # Freeze the base model layers
    
    # Add custom layers on top of InceptionV3
    x = base_model(inputs)
    x = GlobalAveragePooling2D()(x)  # Global pooling to reduce dimensionality
    x = Dense(256, activation='relu', kernel_regularizer='l2')(x)
    x = Dropout(0.4)(x)

    x = Dense(128, activation='relu', kernel_regularizer='l2')(x)
    x = Dropout(0.4)(x)

    x = Dense(64, activation='relu', kernel_regularizer='l2')(x)
    x = Dropout(0.4)(x)

    # Residual Connection
    residual = Dense(64, activation='relu')(x)
    x = Add()([x, residual])

    # Final classification layer with Softmax
    outputs = Dense(num_classes, activation='softmax')(x)

    # Model
    model = Model(inputs, outputs)
    return model

# Define the input shape based on your feature data (e.g., 32x32x3)
# If you're using tabular data, InceptionV3 is designed for image inputs, so you might want to reshape your data accordingly
input_shape = (32, 32, 3)  # Assuming you reshape or modify your features to be image-like

# Compile the model
model = GoogleNet_Model(input_shape=input_shape, num_classes=3)
model.compile(optimizer=Adam(learning_rate=0.0001), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit(X_train, y_train, epochs=100, batch_size=64, validation_split=0.2,
                    callbacks=[early_stopping, reduce_lr])

# Predict and calculate metrics
y_pred = model.predict(X_test)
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
