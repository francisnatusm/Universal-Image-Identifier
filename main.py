import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import pickle
import os

print("=" * 50)
print("🐱 CAT vs DOG vs OTHER CLASSIFIER using PRE-TRAINED VGG16")
print("=" * 50)

# Load pre-trained VGG16 model
print("\n📂 Loading pre-trained VGG16 model...")
model = VGG16(weights='imagenet')
print("✅ Model loaded!")

# Define cat and dog breeds for classification
CAT_BREEDS = ['tabby', 'tiger_cat', 'Persian_cat', 'Siamese_cat', 'Egyptian_cat', 
              'cougar', 'leopard', 'cheetah', 'lynx', 'jaguar', 'snow_leopard',
              'lion', 'tiger', 'cat', 'kitty', 'kitten']

DOG_BREEDS = ['golden_retriever', 'Labrador_retriever', 'Chihuahua', 'Husky', 
              'German_shepherd', 'Rottweiler', 'Doberman', 'Beagle', 'Poodle',
              'Bulldog', 'Boxer', 'Siberian_husky', 'Alaskan_malamute', 'dog',
              'puppy', 'Great_Dane', 'Dachshund', 'Pomeranian', 'Shih-Tzu',
              'Yorkshire_terrier', 'Maltese_dog', 'Brittany_spaniel']

def classify_animal(image_path, cat_threshold=0.3, dog_threshold=0.3, show_details=True):
    """
    Classifies image as CAT, DOG, or OTHER using pre-trained VGG16.
    """
    try:
        # Load and preprocess image
        img = image.load_img(image_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        decoded = decode_predictions(predictions, top=5)[0]
        
        # Display image
        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.axis('off')
        plt.title("Your Image")
        plt.show()
        
        # Calculate cat and dog probabilities
        cat_probability = 0
        dog_probability = 0
        detected_label = None
        top_dog_label = None
        top_cat_label = None
        
        if show_details:
            print(f"\n📊 Top 5 predictions:")
        
        for i, (imagenet_id, label, score) in enumerate(decoded):
            if show_details:
                print(f"   {i+1}. {label}: {score:.2%}")
            
            # Check for cat-related labels
            if any(breed in label.lower() for breed in CAT_BREEDS):
                cat_probability += score
                if top_cat_label is None:
                    top_cat_label = label
            
            # Check for dog-related labels
            if any(breed in label.lower() for breed in DOG_BREEDS):
                dog_probability += score
                if top_dog_label is None:
                    top_dog_label = label
            
            if detected_label is None:
                detected_label = label
        
        # Cap probabilities at 1.0
        cat_probability = min(cat_probability, 1.0)
        dog_probability = min(dog_probability, 1.0)
        
        # Determine classification
        if cat_probability > cat_threshold and cat_probability >= dog_probability:
            classification = "CAT"
            confidence = cat_probability
            detected = top_cat_label or detected_label
        elif dog_probability > dog_threshold:
            classification = "DOG"
            confidence = dog_probability
            detected = top_dog_label or detected_label
        else:
            classification = "OTHER"
            confidence = max(1 - max(cat_probability, dog_probability), max(cat_probability, dog_probability))
            detected = detected_label
        
        return classification, confidence, cat_probability, dog_probability, decoded, detected
        
    except Exception as e:
        print(f"Error: {e}")
        return None, None, None, None, None, None

# Debug function
def debug_prediction(image_paths, cat_threshold=0.3, dog_threshold=0.3):
    """
    Debug function to see detailed VGG16 predictions.
    """
    print("\n" + "=" * 50)
    print("🔧 DEBUG MODE - VGG16 Raw Predictions")
    print("=" * 50)
    print(f"   Cat threshold: {cat_threshold}, Dog threshold: {dog_threshold}")
    
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    
    results = []
    for img_path in image_paths:
        try:
            # Load and preprocess
            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            
            # Make prediction
            predictions = model.predict(img_array, verbose=0)
            decoded = decode_predictions(predictions, top=5)[0]
            
            # Calculate probabilities
            cat_prob = 0
            dog_prob = 0
            
            for _, label, score in decoded:
                if any(breed in label.lower() for breed in CAT_BREEDS):
                    cat_prob += score
                if any(breed in label.lower() for breed in DOG_BREEDS):
                    dog_prob += score
            
            cat_prob = min(cat_prob, 1.0)
            dog_prob = min(dog_prob, 1.0)
            
            if cat_prob > cat_threshold and cat_prob >= dog_prob:
                classification = "CAT"
            elif dog_prob > dog_threshold:
                classification = "DOG"
            else:
                classification = "OTHER"
            
            print(f"\n📷 {img_path}")
            print(f"   Cat probability: {cat_prob:.4f}")
            print(f"   Dog probability: {dog_prob:.4f}")
            print(f"   Classification: {classification}")
            print(f"   Top prediction: {decoded[0][1]} ({decoded[0][2]:.2%})")
            
            results.append((img_path, classification, cat_prob, dog_prob, decoded))
            
        except Exception as e:
            print(f"\n❌ Error processing {img_path}: {e}")
    
    if len(results) > 1:
        print("\n" + "=" * 50)
        print("📊 DEBUG SUMMARY")
        print("=" * 50)
        cats = [r for r in results if r[1] == "CAT"]
        dogs = [r for r in results if r[1] == "DOG"]
        others = [r for r in results if r[1] == "OTHER"]
        
        print(f"🐱 CATS: {len(cats)}")
        for img_path, _, cat_prob, dog_prob, _ in cats:
            print(f"   - {img_path} (cat: {cat_prob:.3f}, dog: {dog_prob:.3f})")
        
        print(f"\n🐕 DOGS: {len(dogs)}")
        for img_path, _, cat_prob, dog_prob, _ in dogs:
            print(f"   - {img_path} (cat: {cat_prob:.3f}, dog: {dog_prob:.3f})")
        
        print(f"\n❓ OTHER: {len(others)}")
        for img_path, _, cat_prob, dog_prob, _ in others:
            print(f"   - {img_path} (cat: {cat_prob:.3f}, dog: {dog_prob:.3f})")
    
    return results

# Interactive menu
print("\n" + "=" * 50)
print("🖼️ CLASSIFY YOUR IMAGES")
print("=" * 50)
print("\n📌 This uses VGG16 trained on ImageNet (1.4M images)")
print("   Classifies images as CAT, DOG, or OTHER")
print("   Place your images in the 'images' folder")

while True:
    print("\n" + "-" * 40)
    print("Options:")
    print("1. Classify a single image")
    print("2. Classify multiple images")
    print("3. Debug mode (see raw probabilities)")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1/2/3/4): ").strip()
    
    if choice == '1':
        image_name = input("\n📁 Enter image filename: ").strip()
        image_path = f"images/{image_name}"
        
        print(f"\n🔍 Analyzing {image_name}...")
        classification, confidence, cat_prob, dog_prob, predictions, detected = classify_animal(
            image_path, cat_threshold=0.3, dog_threshold=0.3, show_details=True
        )
        
        if classification is not None:
            print(f"\n{'='*40}")
            if classification == "CAT":
                print(f"🐱 RESULT: This is a CAT!")
                print(f"📊 Cat probability: {cat_prob:.2%}")
                print(f"📊 Dog probability: {dog_prob:.2%}")
                print(f"😺 Meow! Cat detected!")
            elif classification == "DOG":
                print(f"🐕 RESULT: This is a DOG!")
                print(f"📊 Cat probability: {cat_prob:.2%}")
                print(f"📊 Dog probability: {dog_prob:.2%}")
                print(f"🐶 Woof! Dog detected!")
            else:
                print(f"❓ RESULT: This is OTHER (not cat or dog)!")
                print(f"📊 Cat probability: {cat_prob:.2%}")
                print(f"📊 Dog probability: {dog_prob:.2%}")
                if predictions:
                    print(f"   This appears to be: {predictions[0][1]} ({predictions[0][2]:.2%} confidence)")
            print(f"{'='*40}")
    
    elif choice == '2':
        print("\n📁 Enter image filenames separated by commas")
        print("   Example: cat.jpg, dog.jpg, bird.jpg, car.jpg")
        image_names = input("📁 Image filenames: ").strip().split(',')
        image_names = [name.strip() for name in image_names]
        
        print("\n" + "=" * 50)
        print("📸 CLASSIFICATION RESULTS")
        print("=" * 50)
        
        results = []
        for image_name in image_names:
            image_path = f"images/{image_name}"
            classification, confidence, cat_prob, dog_prob, predictions, detected = classify_animal(
                image_path, cat_threshold=0.3, dog_threshold=0.3, show_details=False
            )
            
            if classification is not None:
                results.append((image_name, classification, confidence, cat_prob, dog_prob, predictions))
                
                # Display just the result without detailed output
                img = Image.open(image_path)
                plt.figure(figsize=(3, 3))
                plt.imshow(img)
                plt.axis('off')
                plt.show()
                
                print(f"\n📷 {image_name}")
                if classification == "CAT":
                    print(f"   → 🐱 CAT ({confidence:.2%} confident)")
                elif classification == "DOG":
                    print(f"   → 🐕 DOG ({confidence:.2%} confident)")
                else:
                    if predictions:
                        print(f"   → ❓ OTHER (Detected: {predictions[0][1]})")
                    else:
                        print(f"   → ❓ OTHER")
        
        if results:
            print("\n" + "=" * 50)
            print("📊 SUMMARY")
            print("=" * 50)
            cats = [r for r in results if r[1] == "CAT"]
            dogs = [r for r in results if r[1] == "DOG"]
            others = [r for r in results if r[1] == "OTHER"]
            
            print(f"🐱 CATS found: {len(cats)}")
            for name, _, conf, _, _, _ in cats:
                print(f"   - {name} ({conf:.2%} confident)")
            
            print(f"\n🐕 DOGS found: {len(dogs)}")
            for name, _, conf, _, _, _ in dogs:
                print(f"   - {name} ({conf:.2%} confident)")
            
            print(f"\n❓ OTHER found: {len(others)}")
            for name, _, _, _, _, predictions in others:
                if predictions:
                    print(f"   - {name} (Detected: {predictions[0][1]})")
                else:
                    print(f"   - {name}")
    
    elif choice == '3':
        print("\n🔧 DEBUG MODE - Shows VGG16 raw predictions")
        print("   Cat threshold: 0.3, Dog threshold: 0.3")
        print("\nEnter image filenames separated by commas")
        print("Or enter 'all' to debug all images in 'images' folder")
        
        debug_input = input("📁 Image filenames: ").strip()
        
        if debug_input.lower() == 'all':
            if os.path.exists('images'):
                image_paths = [f"images/{f}" for f in os.listdir('images') 
                              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.jfif'))]
                if not image_paths:
                    print("❌ No images found in 'images' folder!")
                    continue
                debug_prediction(image_paths, cat_threshold=0.3, dog_threshold=0.3)
            else:
                print("❌ 'images' folder not found!")
        else:
            image_names = [name.strip() for name in debug_input.split(',')]
            image_paths = [f"images/{name}" for name in image_names]
            debug_prediction(image_paths, cat_threshold=0.3, dog_threshold=0.3)
    
    elif choice == '4':
        print("\n👋 Goodbye! Thanks for using the Cat-Dog-Other Classifier!")
        break
    
    else:
        print("\n❌ Invalid choice. Please enter 1, 2, 3, or 4.")

# Save the model (VGG16 is pre-trained, but we can save a reference)
save_model = input("\n💾 Save model configuration for future use? (y/n): ").strip().lower()
if save_model == 'y':
    model_info = {
        'model_name': 'VGG16',
        'weights': 'imagenet',
        'cat_breeds': CAT_BREEDS,
        'dog_breeds': DOG_BREEDS
    }
    with open('vgg16_classifier_config.pkl', 'wb') as f:
        pickle.dump(model_info, f)
    print("✅ Model configuration saved as 'vgg16_classifier_config.pkl'")
    print("   Note: VGG16 weights are from TensorFlow/Keras, not saved locally")

print("\n🎉 Program completed successfully!")