# Banana Leaf Disease Prediction System

A comprehensive deep learning system for detecting and classifying banana leaf diseases using Convolutional Neural Networks (CNN). The system provides both a web interface and command-line tools for disease prediction.

## 🌟 Features

- **Deep Learning Model**: Advanced CNN architecture for accurate disease classification
- **Web Interface**: User-friendly HTML interface for image upload and prediction
- **Real-time Prediction**: Instant disease detection with confidence scores
- **Batch Processing**: Process multiple images at once
- **Comprehensive Analysis**: Detailed model performance metrics and visualizations
- **9 Disease Classes**: Detects various banana leaf conditions including healthy leaves

## 🦠 Detectable Diseases

1. **Anthracnose** - Fungal disease causing dark lesions
2. **Banana Fruit-Scarring Beetle** - Beetle damage on fruits
3. **Banana Skipper Damage** - Insect damage patterns
4. **Banana Split Peel** - Physical fruit damage
5. **Black and Yellow Sigatoka** - Leaf spot disease
6. **Chewing Insect Damage** - Various insect damages
7. **Healthy Banana** - Normal healthy fruits
8. **Healthy Banana Leaf** - Normal healthy leaves
9. **Panama Wilt Disease** - Devastating fungal disease

## 📋 Requirements

- Python 3.8+
- TensorFlow 2.13+
- Flask 2.3+
- Other dependencies listed in `requirements.txt`

## 🚀 Installation

1. **Clone or download the project**
   ```bash
   cd "banana leaf prediction new"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify dataset structure**
   ```
   SHOWROV AZAM BANANA RESEARCH/
   ├── train/
   │   ├── Anthracnose/
   │   ├── Banana Fruit-Scarring Beetle/
   │   ├── ... (other disease folders)
   ├── validation/
   │   ├── Anthracnose/
   │   ├── ... (other disease folders)
   └── test/
       ├── Anthracnose/
       └── ... (other disease folders)
   ```

## 🎯 Usage

### 1. Train the Model

First, train the CNN model on your dataset:

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Build the CNN architecture
- Train the model with data augmentation
- Save the trained model as `banana_leaf_model.h5`
- Generate performance metrics and visualizations
- Create `model_info.json` with model details

**Training time**: Approximately 2-4 hours depending on your hardware.

### 2. Run the Web Application

Start the Flask web server:

```bash
python app.py
```

Then open your browser and go to: `http://localhost:5000`

**Web Interface Features:**
- Drag & drop image upload
- Real-time prediction results
- Confidence scores for all classes
- Disease information and descriptions
- Model performance metrics
- Responsive design for mobile devices

### 3. Command Line Prediction

**Single Image Prediction:**
```bash
python predict_single.py path/to/your/image.jpg
```

**Batch Prediction:**
```bash
python batch_predict.py path/to/image/directory
```

**Batch Prediction with Options:**
```bash
python batch_predict.py path/to/images --output results.csv --batch_size 16
```

## 📊 Model Architecture

The CNN model features:

- **Input**: 224×224×3 RGB images
- **Convolutional Blocks**: 5 blocks with filters [32, 64, 128, 256, 512]
- **Regularization**: Batch Normalization + Dropout (0.25-0.5)
- **Pooling**: MaxPooling2D (2×2)
- **Dense Layers**: 512 → 256 → 9 classes
- **Activation**: ReLU (hidden), Softmax (output)
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Categorical Crossentropy

## 📈 Training Features

- **Data Augmentation**: Rotation, shifting, zooming, flipping
- **Early Stopping**: Prevents overfitting
- **Learning Rate Reduction**: Adaptive learning rate
- **Model Checkpointing**: Saves best model during training
- **Comprehensive Metrics**: Accuracy, loss, confusion matrix, classification report

## 🌐 Web Interface

The web application provides:

- **Home Page**: Upload and predict interface
- **Model Info**: Detailed model performance metrics
- **About Page**: Project information and disease descriptions
- **Responsive Design**: Works on desktop and mobile devices
- **Real-time Results**: Instant predictions with visual feedback

## 📁 File Structure

```
banana leaf prediction new/
├── app.py                          # Flask web application
├── train_model.py                  # Model training script
├── predict_single.py               # Single image prediction
├── batch_predict.py                # Batch prediction script
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── templates/                      # HTML templates
│   ├── base.html                   # Base template
│   ├── index.html                  # Main page
│   ├── about.html                  # About page
│   └── model_info.html             # Model information page
├── SHOWROV AZAM BANANA RESEARCH/   # Dataset directory
│   ├── train/                      # Training images
│   ├── validation/                 # Validation images
│   └── test/                       # Test images
├── banana_leaf_model.h5            # Trained model (after training)
├── model_info.json                 # Model metadata (after training)
├── confusion_matrix.png            # Confusion matrix plot
└── training_history.png            # Training history plot
```

## 🎨 Model Performance

After training, you can view:

- **Test Accuracy**: Overall model accuracy on test set
- **Confusion Matrix**: Visual representation of predictions vs actual
- **Classification Report**: Precision, recall, F1-score for each class
- **Training History**: Accuracy and loss curves over epochs
- **Class Distribution**: Number of samples per class

## 🔧 Customization

### Modify Model Architecture

Edit `train_model.py` to change:
- Number of convolutional layers
- Filter sizes and numbers
- Dense layer sizes
- Dropout rates
- Learning rate and optimizer

### Add New Disease Classes

1. Add new folders to the dataset directory
2. Update class names in the code
3. Retrain the model

### Adjust Training Parameters

Modify in `train_model.py`:
- `epochs`: Number of training epochs
- `batch_size`: Batch size for training
- `img_size`: Input image dimensions
- Data augmentation parameters

## 🚨 Troubleshooting

**Common Issues:**

1. **CUDA/GPU Issues**: If you encounter GPU errors, the model will automatically fall back to CPU training.

2. **Memory Errors**: Reduce batch size in training script:
   ```python
   batch_size = 16  # or 8 for very limited memory
   ```

3. **Dataset Path Issues**: Ensure the dataset folder structure matches exactly as shown above.

4. **Web Interface Not Loading**: Check that Flask is running on the correct port and no firewall is blocking it.

5. **Model Not Found**: Make sure to train the model first before running predictions.

## 📝 Tips for Best Results

1. **Image Quality**: Use clear, well-lit images of banana leaves
2. **Image Size**: While the model accepts any size, 224×224 or larger images work best
3. **Lighting**: Ensure good lighting conditions when taking photos
4. **Focus**: Make sure the diseased area is clearly visible and in focus
5. **Background**: Try to minimize background clutter in images

## 🤝 Contributing

To contribute to this project:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Dataset: SHOWROV AZAM BANANA RESEARCH
- TensorFlow and Keras teams for the deep learning framework
- Flask team for the web framework
- Bootstrap for the responsive UI components

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the error messages carefully
3. Ensure all dependencies are installed correctly
4. Verify the dataset structure matches the requirements

---

**Happy Disease Detection! 🍌🔬**