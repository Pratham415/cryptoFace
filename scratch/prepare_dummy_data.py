import os
import io
import pickle
import numpy as np
from PIL import Image

def generate_dummy_bin(output_path, num_pairs=600):
    bins = []
    issame = np.random.randint(0, 2, size=(num_pairs,)).astype(bool)
    
    for i in range(num_pairs * 2):
        img_array = np.random.randint(0, 256, (112, 112, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        bins.append(buf.getvalue())
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump((bins, issame), f)
    print(f"Generated synthetic dataset: {output_path} ({num_pairs} image pairs)")

if __name__ == "__main__":
    test_dir = "./data/test"
    for dataset_name in ["lfw", "cplfw", "agedb_30", "calfw"]:
        bin_path = os.path.join(test_dir, f"{dataset_name}.bin")
        generate_dummy_bin(bin_path, num_pairs=600)
    
    # cfp_fp has 700 pairs
    bin_path = os.path.join(test_dir, "cfp_fp.bin")
    generate_dummy_bin(bin_path, num_pairs=700)
