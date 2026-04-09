#!/usr/bin/env python3
"""
Test Expanded Model
Tests the newly trained model with expanded dataset
"""

import os
import pickle
import numpy as np
from PIL import Image
from pathlib import Path
import random

def load_model():
    """Load the trained model"""
    try:
        with open('lightweight_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def extract_features(image_path, target_size=(64, 64)):
    """Extract features from image (same as training)"""
    try:
        # Load and resize image
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img = img.resize(target_size)
        img_array = np.array(img)
        
        # Extract simple statistical features
        features = []
        
        # Color channel means
        features.extend(np.mean(img_array, axis=(0, 1)))
        
        # Color channel standard deviations
        features.extend(np.std(img_array, axis=(0, 1)))
        
        # Flatten a small portion of the image
        small_img = img.resize((8, 8))
        features.extend(np.array(small_img).flatten())
        
        return np.array(features).reshape(1, -1)
        
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def test_model_on_samples():
    """Test the model on sample images from the expanded dataset"""
    print("🧪 TESTING EXPANDED MODEL")
    print("="*50)
    
    # Load model
    model_data = load_model()
    if not model_data:
        print("❌ Could not load model")
        return
    
    model = model_data['model']
    scaler = model_data['scaler']
    class_names = model_data['class_names']
    
    print(f"Model loaded successfully!")
    print(f"Classes: {class_names}")
    print(f"Dataset size used for training: {model_data.get('dataset_size', 'Unknown')}")
    print(f"Model accuracy: {model_data.get('accuracy', 'Unknown'):.4f}")
    
    # Test on some images from the expanded dataset
    test_dir = Path("C:/Users/admin/OneDrive/Desktop/banana leaf prediction new/expanded_dataset/test")
    
    if not test_dir.exists():
        print(f"❌ Test directory not found: {test_dir}")
        return
    
    print(f"\n🔍 Testing on images from: {test_dir}")
    
    # Test a few images from each class
    total_correct = 0
    total_tested = 0
    
    for class_name in class_names:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue
            
        # Get image files
        image_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        
        if not image_files:
            continue
            
        # Test up to 5 random images from this class
        test_images = random.sample(image_files, min(5, len(image_files)))
        
        print(f"\n📁 Testing {class_name} ({len(test_images)} images):")
        
        class_correct = 0
        
        for img_path in test_images:
            # Extract features
            features = extract_features(img_path)
            if features is None:
                continue
                
            # Scale features
            if scaler:
                features = scaler.transform(features)
            
            # Make prediction
            prediction = model.predict(features)[0]
            probabilities = model.predict_proba(features)[0]
            
            predicted_class = class_names[prediction]
            confidence = probabilities[prediction]
            
            # Check if correct
            is_correct = predicted_class == class_name
            if is_correct:
                class_correct += 1
                total_correct += 1
            
            total_tested += 1
            
            status = "✅" if is_correct else "❌"
            print(f"   {status} {img_path.name}: {predicted_class} ({confidence:.3f})")
        
        class_accuracy = class_correct / len(test_images) if test_images else 0
        print(f"   Class accuracy: {class_accuracy:.3f} ({class_correct}/{len(test_images)})")
    
    overall_accuracy = total_correct / total_tested if total_tested > 0 else 0
    print(f"\n📊 Overall test accuracy: {overall_accuracy:.3f} ({total_correct}/{total_tested})")
    
    # Compare with training accuracy
    training_accuracy = model_data.get('accuracy', 0)
    print(f"📊 Training accuracy: {training_accuracy:.3f}")
    
    if overall_accuracy >= training_accuracy * 0.9:  # Within 10% of training accuracy
        print("🎉 Model performance looks good!")
    else:
        print("⚠️  Model performance on test set is lower than expected")

def test_specific_image(image_path):
    """Test the model on a specific image"""
    print(f"\n🔍 Testing specific image: {image_path}")
    
    # Load model
    model_data = load_model()
    if not model_data:
        print("❌ Could not load model")
        return
    
    model = model_data['model']
    scaler = model_data['scaler']
    class_names = model_data['class_names']
    
    # Extract features
    features = extract_features(image_path)
    if features is None:
        print("❌ Could not extract features")
        return
    
    # Scale features
    if scaler:
        features = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    predicted_class = class_names[prediction]
    confidence = probabilities[prediction]
    
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.3f}")
    
    # Show top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3]
    print(f"\nTop 3 predictions:")
    for i, idx in enumerate(top_indices):
        print(f"  {i+1}. {class_names[idx]}: {probabilities[idx]:.3f}")

if __name__ == "__main__":
    # Set random seed for reproducible results
    random.seed(42)
    
    # Test model on sample images
    test_model_on_samples()
    
    # Test on a specific image if available
    test_image = Path("C:/Users/admin/OneDrive/Desktop/banana leaf prediction new/expanded_dataset/test/Healthy")
    if test_image.exists():
        healthy_images = list(test_image.glob("*.jpg"))
        if healthy_images:
            test_specific_image(healthy_images[0])