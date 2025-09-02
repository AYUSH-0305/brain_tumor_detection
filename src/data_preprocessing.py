import os
import pandas as pd
import glob
import json
from sklearn.model_selection import train_test_split

def process_br35h(dataset_path):
    """
    Processes the Br35H dataset using a HYBRID approach for its inconsistent structure.
    It handles the flat TRAIN folder with JSON and the yes/no TEST/VAL folders.
    """
    print("Processing Br35H dataset (hybrid approach)...")
    all_data = []
    splits = ['TRAIN', 'TEST', 'VAL']

    for split in splits:
        split_path = os.path.join(dataset_path, split)
        
        # LOGIC FOR TEST/VAL: Uses 'yes'/'no' folders
        if split in ['TEST', 'VAL']:
            class_map = {'yes': 'tumor', 'no': 'no_tumor'}
            for class_folder, label in class_map.items():
                folder_path = os.path.join(split_path, class_folder)
                if not os.path.isdir(folder_path): continue
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    image_files = glob.glob(os.path.join(folder_path, ext))
                    for image_path in image_files:
                        relative_path = os.path.relpath(image_path).replace('\\', '/')
                        all_data.append({'image_path': relative_path, 'label': label})

        # LOGIC FOR TRAIN: Uses flat structure with JSON
        elif split == 'TRAIN':
            json_path = os.path.join(split_path, 'annotations_train.json')
            if not os.path.exists(json_path): continue
            with open(json_path, 'r') as f:
                annotations = json.load(f)
            
            annotation_map = {v['filename']: v for k, v in annotations.items()}
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                image_files.extend(glob.glob(os.path.join(split_path, ext)))
            
            for image_path in image_files:
                filename = os.path.basename(image_path)
                label = 'no_tumor'
                if filename in annotation_map:
                    if len(annotation_map[filename].get('regions', [])) > 0:
                        label = 'tumor'
                relative_path = os.path.relpath(image_path).replace('\\', '/')
                all_data.append({'image_path': relative_path, 'label': label})
                
    print(f"Found {len(all_data)} images in Br35H.")
    return pd.DataFrame(all_data)

def process_sartaj(dataset_path):
    """
    Processes the Sartaj dataset, looking for class folders inside the
    'Training' and 'Testing' subdirectories.
    """
    print("Processing Sartaj dataset...")
    all_data = []
    splits = ['Training', 'Testing']

    for split in splits:
        split_path = os.path.join(dataset_path, split)
        if not os.path.isdir(split_path): continue
        
        class_folders = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        for class_name in class_folders:
            class_folder_path = os.path.join(split_path, class_name)
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                image_files = glob.glob(os.path.join(class_folder_path, ext))
                for image_path in image_files:
                    relative_path = os.path.relpath(image_path).replace('\\', '/')
                    all_data.append({'image_path': relative_path, 'label': class_name})

    print(f"Found {len(all_data)} images in Sartaj dataset.")
    return pd.DataFrame(all_data)

def process_akbar(dataset_path):
    """
    Processes the Akbar dataset by reading the _annotations.csv file
    from each of the train, test, and valid subdirectories.
    """
    print("Processing Akbar dataset...")
    all_data = []
    splits = ['train', 'test', 'valid']

    for split in splits:
        folder_path = os.path.join(dataset_path, split)
        csv_path = os.path.join(folder_path, '_annotations.csv')
        if not os.path.exists(csv_path): continue
        annotations_df = pd.read_csv(csv_path)

        
        filename_col = 'filename' 
        label_col = 'class'       
        
        if filename_col not in annotations_df.columns or label_col not in annotations_df.columns:
            print(f"Error in {csv_path}: Missing required columns. Found: {list(annotations_df.columns)}")
            continue

        for _, row in annotations_df.iterrows():
            filename = row[filename_col].lstrip()
            image_path = os.path.join(folder_path, filename)
            if os.path.exists(image_path):
                relative_path = os.path.relpath(image_path).replace('\\', '/')
                all_data.append({'image_path': relative_path, 'label': row[label_col]})
    print(f"Found {len(all_data)} images in Akbar dataset.")
    return pd.DataFrame(all_data)

def standardize_labels(df):
    """ Standardizes labels to one of the four target classes. """
    print("Standardizing labels...")
    label_map = {
        'meningioma tumor': 'meningioma', 'meningioma': 'meningioma',
        'glioma tumor': 'glioma', 'glioma': 'glioma',
        'pituitary tumor': 'pituitary', 'pituitary': 'pituitary',
        'no tumor': 'no_tumor', 'notumor': 'no_tumor'
    }
    df['label'] = df['label'].astype(str).str.lower().str.strip().map(label_map)
    df.dropna(subset=['label'], inplace=True)
    return df

if __name__ == '__main__':
    br35h_path = 'data/raw/Br35H'
    sartaj_path = 'data/raw/Sartaj'
    akbar_path = 'data/raw/Akbar'
    
    br35h_df = process_br35h(br35h_path)
    sartaj_df = process_sartaj(sartaj_path)
    akbar_df = process_akbar(akbar_path)
    
    # DEBUGGING: Print raw labels before combining
    if not sartaj_df.empty: print("\nRaw labels found in Sartaj dataset:", sartaj_df['label'].unique())
    if not akbar_df.empty: print("Raw labels found in Akbar dataset:", akbar_df['label'].unique())
        
    # As per project plan, we only need the 4 specific classes, so we combine Akbar and Sartaj.
    print("\nCombining Akbar and Sartaj datasets...")
    combined_df = pd.concat([akbar_df, sartaj_df], ignore_index=True)
    combined_df = standardize_labels(combined_df)
    
    print("\nFinal label distribution before splitting:")
    print(combined_df['label'].value_counts())
    
    if not combined_df.empty:
        label_counts = combined_df['label'].value_counts()
        if (label_counts < 2).any():
            print("\nError: A class has fewer than 2 samples, cannot stratify.")
        else:
            train_df, temp_df = train_test_split(combined_df, test_size=0.30, random_state=42, stratify=combined_df['label'])
            valid_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df['label'])
            
            output_dir = 'data/processed'
            os.makedirs(output_dir, exist_ok=True)
            train_df.to_csv(os.path.join(output_dir, 'train_df.csv'), index=False)
            valid_df.to_csv(os.path.join(output_dir, 'valid_df.csv'), index=False)
            test_df.to_csv(os.path.join(output_dir, 'test_df.csv'), index=False)
            
            print(f"\nSuccessfully processed and saved splits to '{output_dir}'")
    else:
        print("\nNo data was processed. Please check label standardization and Akbar column names.")