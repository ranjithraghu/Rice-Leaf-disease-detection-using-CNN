# Rice Leaf Disease Detection using CNN

## Overview

This project uses a Convolutional Neural Network (CNN) to detect and classify rice leaf diseases from image data. The model is trained to identify common rice plant diseases using deep learning techniques with TensorFlow and Keras.

The system classifies rice leaf images into the following categories:

- Bacterial Leaf Blight
- Brown Spot
- Leaf Smut

The objective of this project is to support early disease detection in agriculture and help improve crop health monitoring.

---

## Features

- Image classification using CNN
- Data preprocessing with image rescaling and validation split
- Training and validation accuracy tracking
- Visualization of model accuracy and loss
- Disease prediction for rice leaf images

---

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib

---

## Dataset Structure

```text
RiceLeaf/
│
├── Bacterial_leaf_blight/
├── Brown_spot/
└── Leaf_smut/
```

Each folder contains images belonging to the corresponding disease category.

---

## Project Workflow

### 1. Install Dependencies

```bash
pip install tensorflow
```

### 2. Import Libraries

The notebook imports required libraries for:
- Deep learning
- Image preprocessing
- Data handling
- Visualization

### 3. Load Dataset

```python
dataset_path = "/content/drive/MyDrive/PRCP-1001-RiceLeaf"
```

### 4. Data Preprocessing

```python
ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)
```

### 5. Generate Training and Validation Data

The dataset is loaded using `flow_from_directory()` with:
- Target image size: 128x128
- Batch size: 32
- Categorical labels

### 6. Build CNN Model

The CNN architecture includes:
- Convolution layers
- MaxPooling layers
- Flatten layer
- Dense fully connected layers
- Dropout layer
- Softmax output layer

### 7. Compile and Train Model

```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

Training is performed for 15 epochs.

### 8. Evaluate Model

The notebook evaluates:
- Validation accuracy
- Training loss
- Validation loss

Graphs are plotted using Matplotlib.

---

## Model Architecture

```text
Input Image (128x128x3)
        ↓
Conv2D + ReLU
        ↓
MaxPooling2D
        ↓
Conv2D + ReLU
        ↓
MaxPooling2D
        ↓
Conv2D + ReLU
        ↓
MaxPooling2D
        ↓
Flatten
        ↓
Dense Layer
        ↓
Dropout
        ↓
Softmax Output Layer
```

---

## Output

The model predicts the disease category of rice leaf images and displays:
- Training accuracy
- Validation accuracy
- Loss curves
- Final evaluation accuracy

---

## How to Run

1. Open the notebook in Jupyter Notebook or Google Colab.
2. Upload or connect the dataset.
3. Install required libraries.
4. Run all notebook cells sequentially.
5. Train the model and evaluate results.

---

## Future Improvements

- Add more disease categories
- Improve accuracy using transfer learning
- Deploy as a web or mobile application
- Add real-time image prediction

---

## License

This project is for educational and research purposes.

---

## Author

Developed as a deep learning project for rice leaf disease classification using CNN.
