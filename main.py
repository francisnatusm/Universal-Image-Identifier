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
print("🐾 UNIVERSAL SPECIES CLASSIFIER using PRE-TRAINED VGG16")
print("=" * 50)

# Load pre-trained VGG16 model
print("\n📂 Loading pre-trained VGG16 model...")
model = VGG16(weights='imagenet')
print("✅ Model loaded!")

# Complete animal species lists from ImageNet
ANIMAL_SPECIES = {
    # Cats
    'cat': ['tabby', 'tiger_cat', 'Persian_cat', 'Siamese_cat', 'Egyptian_cat', 'cat', 'kitty', 'kitten'],
    'big_cat': ['lion', 'tiger', 'leopard', 'cheetah', 'cougar', 'jaguar', 'lynx', 'snow_leopard', 'panther'],
    
    # Dogs
    'dog': ['golden_retriever', 'Labrador_retriever', 'Chihuahua', 'Husky', 'German_shepherd', 
            'Rottweiler', 'Doberman', 'Beagle', 'Poodle', 'Bulldog', 'Boxer', 'Siberian_husky',
            'Alaskan_malamute', 'dog', 'puppy', 'Great_Dane', 'Dachshund', 'Pomeranian', 
            'Shih-Tzu', 'Yorkshire_terrier', 'Maltese_dog', 'Brittany_spaniel', 'wolf', 'fox',
            'coyote', 'jackal', 'dingo'],
    
    # Birds
    'bird': ['eagle', 'hawk', 'falcon', 'owl', 'parrot', 'macaw', 'cockatoo', 'pigeon', 'sparrow',
             'robin', 'cardinal', 'blue_jay', 'crow', 'raven', 'magpie', 'swan', 'goose', 'duck',
             'chicken', 'turkey', 'peacock', 'flamingo', 'penguin', 'ostrich', 'hummingbird',
             'woodpecker', 'kingfisher', 'canary', 'finch', 'stork', 'crane', 'heron', 'pelican'],
    
    # Marine Life
    'marine': ['fish', 'shark', 'whale', 'dolphin', 'orca', 'seal', 'walrus', 'octopus', 'squid',
               'jellyfish', 'crab', 'lobster', 'shrimp', 'starfish', 'coral', 'clam', 'oyster',
               'goldfish', 'koi', 'trout', 'salmon', 'tuna', 'mackerel', 'eel', 'stingray'],
    
    # Mammals (other)
    'mammal': ['bear', 'panda', 'elephant', 'giraffe', 'zebra', 'hippopotamus', 'rhinoceros',
               'kangaroo', 'koala', 'monkey', 'ape', 'gorilla', 'chimpanzee', 'orangutan',
               'deer', 'moose', 'elk', 'bison', 'buffalo', 'antelope', 'gazelle', 'camel',
               'llama', 'alpaca', 'horse', 'pony', 'donkey', 'mule', 'pig', 'cow', 'goat',
               'sheep', 'rabbit', 'hare', 'squirrel', 'chipmunk', 'beaver', 'mouse', 'rat',
               'hamster', 'guinea_pig', 'hedgehog', 'otter', 'weasel', 'badger', 'skunk',
               'raccoon', 'possum', 'bat', 'sloth', 'armadillo', 'anteater'],
    
    # Reptiles & Amphibians
    'reptile': ['snake', 'lizard', 'gecko', 'iguana', 'chameleon', 'alligator', 'crocodile',
                'turtle', 'tortoise', 'frog', 'toad', 'salamander', 'newt'],
    
    # Insects & Arachnids
    'insect': ['butterfly', 'moth', 'bee', 'wasp', 'ant', 'spider', 'scorpion', 'beetle',
               'dragonfly', 'ladybug', 'grasshopper', 'cricket', 'fly', 'mosquito', 'cockroach'],
    
    # Plants & Trees
    'plant': ['flower', 'rose', 'sunflower', 'tulip', 'daisy', 'orchid', 'lily', 'tree',
              'palm', 'oak', 'maple', 'pine', 'cactus', 'bamboo', 'grass', 'fern', 'moss'],
    
    # Fruits & Vegetables
    'food': ['apple', 'banana', 'orange', 'strawberry', 'watermelon', 'grape', 'pear', 'peach',
             'mango', 'pineapple', 'lemon', 'lime', 'cherry', 'blueberry', 'raspberry', 'tomato',
             'potato', 'carrot', 'broccoli', 'cauliflower', 'cucumber', 'lettuce', 'spinach',
             'onion', 'garlic', 'pepper', 'corn', 'pumpkin', 'mushroom'],
    
    # Vehicles
    'vehicle': ['car', 'truck', 'van', 'bus', 'train', 'airplane', 'helicopter', 'boat', 'ship',
                'submarine', 'bicycle', 'motorcycle', 'scooter', 'tractor', 'ambulance', 'fire_truck',
                'police_car', 'taxi', 'limousine', 'race_car', 'suv', 'pickup', 'minivan', 'yacht'],
    
    # Electronics
    'electronic': ['computer', 'laptop', 'phone', 'smartphone', 'tablet', 'television', 'monitor',
                   'keyboard', 'mouse', 'camera', 'printer', 'scanner', 'router', 'speaker', 'headphones',
                   'microwave', 'refrigerator', 'washing_machine', 'vacuum_cleaner', 'toaster'],
    
    # Furniture
    'furniture': ['chair', 'table', 'desk', 'bed', 'sofa', 'couch', 'wardrobe', 'cabinet', 'shelf',
                  'bookshelf', 'dresser', 'nightstand', 'bench', 'stool', 'recliner', 'ottoman'],
    
    # Musical Instruments
    'instrument': ['piano', 'guitar', 'violin', 'cello', 'drum', 'trumpet', 'flute', 'clarinet',
                   'saxophone', 'harp', 'accordion', 'banjo', 'ukulele', 'trombone', 'tuba'],
    
    # Clothing
    'clothing': ['shirt', 'dress', 'pants', 'jeans', 'shorts', 'skirt', 'jacket', 'coat', 'sweater',
                 'hoodie', 'hat', 'cap', 'helmet', 'shoe', 'boot', 'sandal', 'sneaker', 'glove', 'scarf'],
    
    # Sports & Recreation
    'sports': ['ball', 'football', 'basketball', 'baseball', 'soccer_ball', 'tennis_ball', 'golf_ball',
               'frisbee', 'skateboard', 'surfboard', 'snowboard', 'ski', 'racket', 'bat', 'club', 'stick',
               'helmet', 'glove', 'net', 'hoop', 'goal'],
}

def identify_species(image_path, confidence_threshold=0.2, show_details=True):
    """
    Identifies ANY species or object that VGG16 knows with detailed information.
    Returns: species type, specific label, confidence, and category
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
        
        if show_details:
            print(f"\n📊 Top 5 predictions:")
        
        # Analyze predictions
        result = {
            'top_label': None,
            'top_confidence': 0,
            'category': None,
            'all_predictions': [],
            'is_known': False
        }
        
        category_scores = {cat: 0 for cat in ANIMAL_SPECIES.keys()}
        
        for i, (imagenet_id, label, score) in enumerate(decoded):
            if show_details:
                print(f"   {i+1}. {label}: {score:.2%}")
            
            result['all_predictions'].append((label, score))
            
            if i == 0:
                result['top_label'] = label
                result['top_confidence'] = score
            
            # Check which category this belongs to
            for category, keywords in ANIMAL_SPECIES.items():
                for keyword in keywords:
                    if keyword.lower() in label.lower():
                        category_scores[category] += score
                        result['is_known'] = True
                        break
        
        # Find best matching category
        if result['is_known']:
            result['category'] = max(category_scores, key=category_scores.get)
            if result['top_confidence'] < confidence_threshold:
                result['is_known'] = False
                result['category'] = 'unknown'
        else:
            result['category'] = 'unknown'
        
        return result, decoded
        
    except Exception as e:
        print(f"Error: {e}")
        return None, None

# Function to get emoji for category
def get_category_emoji(category):
    emojis = {
        'cat': '🐱', 'big_cat': '🦁', 'dog': '🐕', 'bird': '🐦', 'marine': '🐟',
        'mammal': '🦊', 'reptile': '🐍', 'insect': '🦋', 'plant': '🌿', 'food': '🍎',
        'vehicle': '🚗', 'electronic': '💻', 'furniture': '🪑', 'instrument': '🎵',
        'clothing': '👕', 'sports': '⚽', 'unknown': '❓'
    }
    return emojis.get(category, '❓')

# Function to get category description
def get_category_description(category):
    descriptions = {
        'cat': 'Cat (domestic feline)',
        'big_cat': 'Big Cat (lion, tiger, leopard, etc.)',
        'dog': 'Dog (canine)',
        'bird': 'Bird species',
        'marine': 'Marine / Aquatic life',
        'mammal': 'Land mammal',
        'reptile': 'Reptile or Amphibian',
        'insect': 'Insect or Arachnid',
        'plant': 'Plant / Flower / Tree',
        'food': 'Fruit / Vegetable / Food item',
        'vehicle': 'Vehicle / Transportation',
        'electronic': 'Electronics / Device',
        'furniture': 'Furniture / Home item',
        'instrument': 'Musical instrument',
        'clothing': 'Clothing / Accessory',
        'sports': 'Sports equipment',
        'unknown': 'Unknown / Not in database'
    }
    return descriptions.get(category, 'Unknown')

# Debug function
def debug_prediction(image_paths, confidence_threshold=0.2):
    print("\n" + "=" * 50)
    print("🔧 DEBUG MODE - Complete Identification")
    print("=" * 50)
    
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    
    for img_path in image_paths:
        try:
            result, decoded = identify_species(img_path, confidence_threshold, show_details=False)
            
            # Display image
            img = Image.open(img_path)
            plt.figure(figsize=(3, 3))
            plt.imshow(img)
            plt.axis('off')
            plt.show()
            
            print(f"\n📷 {img_path}")
            if result and result['is_known']:
                emoji = get_category_emoji(result['category'])
                print(f"   {emoji} IDENTIFIED: {result['top_label']}")
                print(f"   Category: {get_category_description(result['category'])}")
                print(f"   Confidence: {result['top_confidence']:.2%}")
            else:
                print(f"   ❓ UNKNOWN: Could not identify with confidence")
                if result and result['top_label']:
                    print(f"   Best guess: {result['top_label']} ({result['top_confidence']:.2%})")
            
            print(f"\n   Top 5 predictions:")
            for i, (label, score) in enumerate(result['all_predictions']):
                print(f"      {i+1}. {label}: {score:.2%}")
                
        except Exception as e:
            print(f"\n❌ Error processing {img_path}: {e}")

# Interactive menu
print("\n" + "=" * 50)
print("🖼️ IDENTIFY ANY IMAGE")
print("=" * 50)
print("\n📌 This uses VGG16 trained on ImageNet (1.4M images)")
print("   Can identify over 1000 species and objects!")
print("   Place your images in the 'images' folder")
print("\n📋 CATEGORIES IT CAN IDENTIFY:")
print("   🐱 Cats, 🦁 Big Cats, 🐕 Dogs, 🐦 Birds, 🐟 Marine Life")
print("   🦊 Mammals, 🐍 Reptiles, 🦋 Insects, 🌿 Plants, 🍎 Food")
print("   🚗 Vehicles, 💻 Electronics, 🪑 Furniture, 🎵 Instruments")
print("   👕 Clothing, ⚽ Sports, and more!")

while True:
    print("\n" + "-" * 40)
    print("Options:")
    print("1. Identify a single image (detailed)")
    print("2. Identify multiple images")
    print("3. Debug mode (see raw predictions)")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1/2/3/4): ").strip()
    
    if choice == '1':
        image_name = input("\n📁 Enter image filename: ").strip()
        image_path = f"images/{image_name}"
        
        print(f"\n🔍 Analyzing {image_name}...")
        result, decoded = identify_species(image_path, confidence_threshold=0.2, show_details=True)
        
        if result:
            print(f"\n{'='*50}")
            print("🔍 IDENTIFICATION RESULT")
            print(f"{'='*50}")
            
            if result['is_known']:
                emoji = get_category_emoji(result['category'])
                print(f"{emoji} SPECIES: {result['top_label']}")
                print(f"📂 CATEGORY: {get_category_description(result['category'])}")
                print(f"📊 CONFIDENCE: {result['top_confidence']:.2%}")
                
                # Add specific message based on category
                if result['category'] == 'cat':
                    print("😺 This is a cat! Meow!")
                elif result['category'] == 'big_cat':
                    print("🦁 This is a big wild cat! Roar!")
                elif result['category'] == 'dog':
                    print("🐕 This is a dog! Woof!")
                elif result['category'] == 'bird':
                    print("🐦 This is a bird! Tweet!")
                elif result['category'] == 'marine':
                    print("🐟 This is marine life!")
                else:
                    print(f"✅ Identified as: {result['top_label']}")
            else:
                print("❓ UNKNOWN SPECIES/OBJECT")
                print(f"   Best guess: {result['top_label']} ({result['top_confidence']:.2%})")
                print("   This image contains something not in VGG16's 1000 categories")
                print("   Or the confidence is too low to be certain")
            print(f"{'='*50}")
    
    elif choice == '2':
        print("\n📁 Enter image filenames separated by commas")
        print("   Example: cat.jpg, dog.jpg, bird.jpg, car.jpg")
        image_names = input("📁 Image filenames: ").strip().split(',')
        image_names = [name.strip() for name in image_names]
        
        print("\n" + "=" * 50)
        print("📸 IDENTIFICATION RESULTS")
        print("=" * 50)
        
        results = []
        for image_name in image_names:
            image_path = f"images/{image_name}"
            result, decoded = identify_species(image_path, confidence_threshold=0.2, show_details=False)
            
            if result:
                results.append((image_name, result))
                
                # Display image
                img = Image.open(image_path)
                plt.figure(figsize=(3, 3))
                plt.imshow(img)
                plt.axis('off')
                plt.show()
                
                print(f"\n📷 {image_name}")
                if result['is_known']:
                    emoji = get_category_emoji(result['category'])
                    print(f"   {emoji} {result['top_label']} ({result['top_confidence']:.2%})")
                else:
                    print(f"   ❓ UNKNOWN (Best guess: {result['top_label']})")
        
        if results:
            print("\n" + "=" * 50)
            print("📊 SUMMARY")
            print("=" * 50)
            for name, result in results:
                if result['is_known']:
                    print(f"   ✅ {name}: {result['top_label']}")
                else:
                    print(f"   ❓ {name}: UNKNOWN")
    
    elif choice == '3':
        print("\n🔧 DEBUG MODE - Complete Analysis")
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
                debug_prediction(image_paths, confidence_threshold=0.2)
            else:
                print("❌ 'images' folder not found!")
        else:
            image_names = [name.strip() for name in debug_input.split(',')]
            image_paths = [f"images/{name}" for name in image_names]
            debug_prediction(image_paths, confidence_threshold=0.2)
    
    elif choice == '4':
        print("\n👋 Goodbye! Thanks for using the Universal Identifier!")
        break
    
    else:
        print("\n❌ Invalid choice. Please enter 1, 2, 3, or 4.")

print("\n🎉 Program completed successfully!")