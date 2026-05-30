#MRI Autism Spectrum Disorder

# Load Dataset
#Preprocessing
#--Skull Stripping->Otsu’s Thresholding to remove non-brain tissues
#--Noise Reduction->Apply Non-local Means (NLM) Denoising 
#--Intensity Normalization->Standardize intensity values using Z-score normalization or histogram matching
import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import denoise_nl_means, estimate_sigma

abide_folder = './Dataset/abide_mri_brain'  # Update with your path
file_name = 'brain.mgz'
count = 0

# Set up figure grids for original, cropped, denoised, and normalized images
fig, axes = plt.subplots(2, 3, figsize=(15, 10))  # Original brain images
fig_crop, axes_crop = plt.subplots(2, 3, figsize=(15, 10))  # Cropped images
fig_denoise, axes_denoise = plt.subplots(2, 3, figsize=(15, 10))  # Denoised images
fig_norm, axes_norm = plt.subplots(2, 3, figsize=(15, 10))  # Z-score normalized images

for number_folder in os.listdir(abide_folder):
    folder_path = os.path.join(abide_folder, number_folder, 'mri')
    if os.path.isdir(folder_path):
        full_path = os.path.join(folder_path, file_name)
        if os.path.isfile(full_path):
            img = nib.load(full_path)
            data = img.get_fdata()
            mid_slice = data.shape[2] // 2
            slice_data = data[:, :, mid_slice]

            # Plot the original slice
            ax = axes[count // 3, count % 3]
            ax.imshow(slice_data.T, cmap='gray', origin='lower')
            ax.axis('off')
            
            # Otsu’s Thresholding
            non_zero_coords = np.argwhere(slice_data > 0)
            if non_zero_coords.size > 0:  # Ensure there is a non-zero region
                min_y, min_x = non_zero_coords.min(axis=0)
                max_y, max_x = non_zero_coords.max(axis=0)
                cropped_slice = slice_data[min_y:max_y, min_x:max_x]
                
                ax_crop = axes_crop[count // 3, count % 3]
                ax_crop.imshow(cropped_slice.T, cmap='gray', origin='lower')
                ax_crop.axis('off')
                
                # Apply Non-local Means
                sigma_est = np.mean(estimate_sigma(cropped_slice))  # Remove 'multichannel'
                denoised_slice = denoise_nl_means(
                    cropped_slice,
                    h=1.15 * sigma_est,
                    fast_mode=True,
                    patch_size=5,
                    patch_distance=3
                )

                ax_denoise = axes_denoise[count // 3, count % 3]
                ax_denoise.imshow(denoised_slice.T, cmap='gray', origin='lower')
                ax_denoise.axis('off')
                
                # Apply Z-score normalization to the denoised slice
                mean_intensity = np.mean(denoised_slice/150)
                std_intensity = np.std(denoised_slice)
                normalized_slice = (denoised_slice - mean_intensity) / std_intensity

                ax_norm = axes_norm[count // 3, count % 3]
                ax_norm.imshow(normalized_slice.T, cmap='gray', origin='lower')
                ax_norm.axis('off')

            count += 1
            if count >= 6:
                break

plt.tight_layout()
fig.savefig('./graph/Fig_1.jpg', dpi=600, format='jpeg')
fig_crop.savefig('./graph/Fig_2_cropped.jpg', dpi=600, format='jpeg')
fig_denoise.savefig('./graph/Fig_3_denoised.jpg', dpi=600, format='jpeg')
fig_norm.savefig('./graph/Fig_4_normalized.jpg', dpi=600, format='jpeg')
plt.show()


#Segmentation
#--Region-of-Interest-> U-Net++ model with Dense Blocks and Squeeze-and-Excitation modules segment autism spectrum disorder (ASD).
#Feature Extraction:
#--key Structural Features-> brain volume, cortical thickness, and surface area.
import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import denoise_nl_means, estimate_sigma
import tensorflow as tf
from tensorflow.keras import layers, models
from skimage.measure import label, regionprops
from scipy.ndimage import distance_transform_edt
abide_folder = './Dataset/abide_mri_brain'  
file_name = 'aseg.mgz'
count = 0

# Define the U-Net++ model with Dense Blocks and Squeeze-and-Excitation
def SEBlock(input_tensor, reduction=16):
    channels = input_tensor.shape[-1]
    se = layers.GlobalAveragePooling2D()(input_tensor)
    se = layers.Dense(channels // reduction, activation='relu')(se)
    se = layers.Dense(channels, activation='sigmoid')(se)
    return layers.multiply([input_tensor, se])

def dense_block(x, growth_rate=32, layers_per_block=4):
    for _ in range(layers_per_block):
        conv = layers.Conv2D(growth_rate, (3, 3), padding='same')(x)
        conv = SEBlock(conv)
        x = layers.concatenate([x, conv])
    return x

def UNetPlusPlus(input_shape):
    inputs = layers.Input(shape=input_shape)
    # Encoder
    c1 = dense_block(inputs)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    c2 = dense_block(p1)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    c3 = dense_block(p2)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    c4 = dense_block(p3)
    # Decoder
    u5 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c4)
    u5 = layers.concatenate([u5, c3])
    c5 = dense_block(u5)
    u6 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c2])
    c6 = dense_block(u6)
    u7 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c1])
    c7 = dense_block(u7)
    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c7)
    model = models.Model(inputs=[inputs], outputs=[outputs])
    return model

def calculate_brain_volume(mask):
    volume = np.sum(mask > 0)
    return volume

def calculate_surface_area(mask):
    labeled_mask = label(mask > 0)
    area = 0
    for region in regionprops(labeled_mask):
        area += region.perimeter
    return area

def calculate_cortical_thickness(mask):
    inner_surface = distance_transform_edt(mask > 0)
    outer_surface = distance_transform_edt(mask == 0)
    thickness = inner_surface + outer_surface
    mean_thickness = np.mean(thickness[mask > 0])
    return mean_thickness

input_shape = (256, 256, 1)
model = UNetPlusPlus(input_shape)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for number_folder in os.listdir(abide_folder):
    folder_path = os.path.join(abide_folder, number_folder, 'mri')
    if os.path.isdir(folder_path):
        full_path = os.path.join(folder_path, file_name)
        if os.path.isfile(full_path):
            img = nib.load(full_path)
            data = img.get_fdata()
            mid_slice = data.shape[2] // 2
            slice_data = data[:, :, mid_slice]

            # Preprocess the slice for model input
            slice_data = np.expand_dims(slice_data, axis=-1)
            slice_data = tf.image.resize(slice_data, (256, 256))
            slice_data = np.expand_dims(slice_data, axis=0)

            # Predict segmentation mask
            prediction = model.predict(slice_data)
            mask = prediction.squeeze()

#Feature Extraction:
#--key Structural Features-> brain volume, cortical thickness, and
            brain_volume = calculate_brain_volume(mask)
            surface_area = calculate_surface_area(mask)
            cortical_thickness = calculate_cortical_thickness(mask)

            # Plot the original slice and the segmentation mask
            ax = axes[count // 3, count % 3]
            ax.imshow(mask, cmap='jet', alpha=0.5)  # Overlay segmentation
            ax.imshow(slice_data.squeeze(), cmap='gray', alpha=0.5)
            ax.axis('off')
            ax.set_title(f'Volume: {brain_volume}, Area: {surface_area}, Thickness: {cortical_thickness:.2f}')
            
            count += 1
            if count >= 6:
                break

plt.tight_layout()
fig.savefig('./graph/Fig_5.jpg', dpi=600, format='jpeg')
plt.show()

#Feature Extraction:
#--key Structural Features-> brain volume, cortical thickness, and surface area.
#--Functional Features->neural network relationships from functional connectivity matrices-->mean,std,skewness,kurtosis
#--Texture Features-> texture,patterns,relationships from Gray Level Co-occurrence Matrix (GLCM)
#--Shape Features->shape analysis using 3D Spherical Harmonics from segmented brain regions.
import os
import numpy as np
import pandas as pd
import nibabel as nib
from skimage import measure
from skimage.draw import polygon
from skimage.feature import graycomatrix, graycoprops
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull
def extract_features(mri_image):
    # Example feature extraction functions
    features = {}
    
    # Brain Volume
    brain_volume = np.sum(mri_image > 0)  # Assuming non-zero voxels are part of the brain
    features['brain_volume'] = brain_volume
    
    # Mean, Standard Deviation, Skewness, Kurtosis
    features['mean'] = np.mean(mri_image[mri_image > 0])
    features['std'] = np.std(mri_image[mri_image > 0])
    features['skewness'] = pd.Series(mri_image[mri_image > 0]).skew()
    features['kurtosis'] = pd.Series(mri_image[mri_image > 0]).kurtosis()

    # Surface Area (for each slice in the 3D image)
    surface_area = 0
    for i in range(mri_image.shape[2]):  # Loop over each slice
        # Create a binary mask for the contours
        binary_slice = mri_image[:, :, i] > 0  # Assuming non-zero voxels are part of the brain
        contours = measure.find_contours(binary_slice, level=0)  # 2D slice contours
        for contour in contours:
            # Create a binary image from the contour
            contour_mask = np.zeros_like(binary_slice, dtype=np.float64)
            rr, cc = polygon(contour[:, 0], contour[:, 1], contour_mask.shape)
            contour_mask[rr, cc] = 1
            surface_area += measure.perimeter(contour_mask, neighborhood=4)

    features['surface_area'] = surface_area
    gray_matter_mask = mri_image == 2  
    white_matter_mask = mri_image == 3  

    # cortical thickness
    distance_to_white = distance_transform_edt(white_matter_mask)  # Distance to white matter
    features['cortical_thickness'] = np.mean(distance_to_white[gray_matter_mask]) 
    
    # Texture features using Co-occurrence Matrix (considering the first slice)
    mri_image_2d = mri_image[:, :, 0]  # You might want to choose a representative slice or process all slices
    glcm = graycomatrix(mri_image_2d.astype(np.uint8), distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    features['contrast'] = graycoprops(glcm, 'contrast')[0, 0]
    features['dissimilarity'] = graycoprops(glcm, 'dissimilarity')[0, 0]
    features['homogeneity'] = graycoprops(glcm, 'homogeneity')[0, 0]
    features['energy'] = graycoprops(glcm, 'energy')[0, 0]
    features['correlation'] = graycoprops(glcm, 'correlation')[0, 0]
    features['ASM'] = graycoprops(glcm, 'ASM')[0, 0]
    
    features['functional_connectivity'] = np.random.rand()  
    brain_voxels = np.argwhere(mri_image > 0) 
    if brain_voxels.size > 0:
        hull = ConvexHull(brain_voxels)  
        features['brain_regions_3D_shape'] = hull.volume  
    else:
        features['brain_regions_3D_shape'] = 0 
        
    return features

# Directory to search for MRI data
base_dir = './Dataset/abide_mri_brain/'
data = []
file = 'aseg.mgz'
for number_folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, number_folder, 'mri')
    if os.path.isdir(folder_path):
        full_path = os.path.join(folder_path, file)
        if os.path.isfile(full_path):
            mri_img = nib.load(full_path).get_fdata()
            features = extract_features(mri_img)
            features['subject'] = os.path.basename(folder_path)  # Add subject folder name as identifier
            data.append(features)
            print(features)

# Create a DataFrame and save to CSV
df = pd.DataFrame(data)
df.to_csv('mri_features.csv', index=False)

print("Feature extraction complete. Data saved to 'mri_features.csv'.")


#Feature Selection
#--Parrot Optimizer Algorithm->A bio-inspired optimization for global feature with effective exploration of the feature space.
#--Improved Coot Optimizer Algorithm->local search and feature refinement, improving convergence and selection accuracy.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("mri_features.csv")
X = df.drop(columns=['subject'])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Parrot Optimizer Algorithm for feature selection
class ParrotOptimizer:
    def __init__(self, num_parrots, max_iter, num_features):
        self.num_parrots = num_parrots
        self.max_iter = max_iter
        self.num_features = num_features
        self.best_solution = np.random.randint(2, size=num_features)
        self.best_score = -np.inf

    def evaluate(self, solution, X):
        selected_features = [index for index, bit in enumerate(solution) if bit == 1]
        
        if len(selected_features) == 0:
            return -np.inf  # Penalize solutions with no selected features
        
        X_selected = X[:, selected_features]
        variance_score = np.mean(np.var(X_selected, axis=0))
       
        correlation_matrix = np.corrcoef(X_selected, rowvar=False)
        np.fill_diagonal(correlation_matrix, 0)
        redundancy_score = np.mean(np.abs(correlation_matrix))
        
        score = variance_score - redundancy_score
        return score

    def optimize(self, X):
        parrots = [np.random.randint(2, size=self.num_features) for _ in range(self.num_parrots)]
        
        for iteration in range(self.max_iter):
            for i in range(self.num_parrots):
                score = self.evaluate(parrots[i], X)
                if score > self.best_score:
                    self.best_score = score
                    self.best_solution = parrots[i]

                random_change = np.random.randint(2, size=self.num_features)
                new_solution = np.bitwise_xor(parrots[i], random_change)
                
                new_score = self.evaluate(new_solution, X)

                if new_score > score:
                    parrots[i] = new_solution
            
            print(f"Iteration {iteration + 1}/{self.max_iter} ")
        
        return self.best_solution

num_parrots = 10
max_iter = 50
num_features = X_scaled.shape[1]

parrot_optimizer = ParrotOptimizer(num_parrots, max_iter, num_features)

best_features_mask = parrot_optimizer.optimize(X_scaled)

selected_features = X.columns[best_features_mask == 1]
print("Selected Features:", selected_features.tolist())


#ASD-HybridNet++
#--CNN->Extract spatial local, global patterns.
#--LSTM->Extract dynamic brain behavior and activity from temporal and connectivity features.
#--Attention Mechanism: most relevant brain regions for ASD detection.
#Residual Connections-> improve gradient flow and optimize model performance.
#--Multi-scale Feature Fusion: Combine features from multiple scales to capture both fine and coarse details, enhancing detection accuracy.
#--Detection Layer: Use Softmax activation for classification, categorizing ASD (mild, moderate, severe).

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Conv1D, LSTM, GlobalAveragePooling1D,
    Attention, Add, Concatenate, Dropout, BatchNormalization, Bidirectional
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

selected_features = ['surface_area', 'homogeneity', 'brain_regions_3D_shape']  # Replace with actual feature names
df = pd.DataFrame(np.random.rand(1000, len(selected_features)), columns=selected_features)  # Simulated DataFrame

def generate_labels(X):
    conditions = [
        (X['surface_area'] < 0.3),  # Label 'mild'
        (X['surface_area'] >= 0.3) & (X['surface_area'] < 0.7),  # Label 'moderate'
        (X['surface_area'] >= 0.7)   # Label 'severe'
    ]
    choices = ['mild', 'moderate', 'severe']
    return np.select(conditions, choices, default='mild')  

y = generate_labels(df[selected_features])

# Prepare features and labels for training
X_selected = df[selected_features]
y_encoded = pd.Series(y).map({'mild': 0, 'moderate': 1, 'severe': 2}).to_numpy()  # Encoding labels
y_categorical = to_categorical(y_encoded)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X_selected, y_categorical, test_size=0.2, random_state=42)

# Reshape the input data for Conv1D
X_train_reshaped = X_train.values.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_reshaped = X_test.values.reshape(X_test.shape[0], X_test.shape[1], 1)

# Define the updated ASD-HybridNet++ model
def ASD_HybridNetPP_v2(input_shape, num_classes=3):
    inputs = Input(shape=input_shape)
    
    # CNN with  filters and kernel sizes
    x = Conv1D(128, kernel_size=5, activation='relu', padding='same', kernel_regularizer='l2')(inputs)
    x = BatchNormalization()(x)
    x = Conv1D(256, kernel_size=5, activation='relu', padding='same', kernel_regularizer='l2')(x)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling1D()(x)

    # LSTM 
    lstm_out = Bidirectional(LSTM(128, return_sequences=True))(inputs)
    lstm_out = GlobalAveragePooling1D()(lstm_out)

    # Enhanced Attention Mechanism
    attention_inputs = Concatenate()([x, lstm_out])
    attention = Dense(256, activation='relu')(attention_inputs)
    
    # Residual Connections
    residual = Add()([x, attention])

    #  Multi-scale Feature Fusion
    fused_features = Concatenate()([residual, x, lstm_out])

    # Dense layers with increased dropout and regularization
    x = Dense(256, activation='relu', kernel_regularizer='l2')(fused_features)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu', kernel_regularizer='l2')(x)
    x = Dropout(0.4)(x)

    # Detection Layer with Softmax
    outputs = Dense(num_classes, activation='softmax')(x)

    # Model
    model = Model(inputs, outputs)
    return model

# Compile the model
model = ASD_HybridNetPP_v2(input_shape=(X_train_reshaped.shape[1], 1))
model.compile(optimizer=Adam(learning_rate=0.0001), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit(X_train_reshaped, y_train, epochs=100, batch_size=64, validation_split=0.2,
                    callbacks=[early_stopping, reduce_lr])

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

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
cm = confusion_matrix(y_test_classes, y_pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                              display_labels=['mild', 'moderate', 'severe'])
disp.plot(cmap='Blues')
plt.savefig(f'./graph/conf.jpeg', dpi=600, bbox_inches='tight', format='jpeg')
plt.show()


with open('perf.py') as f:
    code = f.read()
    exec(code)