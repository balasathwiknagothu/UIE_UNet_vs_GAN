"""
# > Script for testing FUnIE-GAN 
# > Corrected version with fixed paths and syntax to run from the root project directory.
"""
import os
import time
import ntpath
import numpy as np
from PIL import Image
from os.path import join, exists
from tensorflow.keras.models import model_from_json
## local libs
from utils.data_utils import getPaths, read_and_resize, preprocess, deprocess

## --- CORRECTED PATHS ---
## Paths are now relative to the main 'FUnIE-GAN' folder

# Path to the folder with the input test images
data_dir = "data/test/A/"

# Path to the folder where results will be saved
samples_dir = "data/output/"

# Correct paths to the model files, located inside the TF-Keras subfolder
model_h5 = "TF-Keras/models/gen_p.h5"
model_json = "TF-Keras/models/gen_p.json"


# --- SCRIPT START ---

# Get the list of test images from the defined data directory
test_paths = getPaths(data_dir)
print ("{0} test images are loaded".format(len(test_paths)))

# Create the output directory if it doesn't exist
if not exists(samples_dir): 
    os.makedirs(samples_dir)
    print(f"Created output directory: {samples_dir}")

# Sanity check: make sure the model files exist at the specified paths
print(f"Looking for model weights at: {model_h5}")
print(f"Looking for model architecture at: {model_json}")
assert (exists(model_h5) and exists(model_json)), "ERROR: Model files not found! Please ensure 'gen_p.h5' and 'gen_p.json' are inside the 'FUnIE-GAN/TF-Keras/models/' folder."

# load model
with open(model_json, "r") as json_file:
    loaded_model_json = json_file.read()
funie_gan_generator = model_from_json(loaded_model_json)
# load weights into new model
funie_gan_generator.load_weights(model_h5)
print("\nLoaded data and model successfully!")

# --- TESTING LOOP ---
times = [] # <--- THIS LINE IS NOW CORRECTED
for img_path in test_paths:
    # prepare data
    inp_img = read_and_resize(img_path, (256, 256))
    im = preprocess(inp_img)
    im = np.expand_dims(im, axis=0) # (1,256,256,3)
    
    # generate enhanced image
    s = time.time()
    gen = funie_gan_generator.predict(im)
    gen_img = deprocess(gen)
    tot = time.time()-s
    times.append(tot)
    
    # save output images
    img_name = ntpath.basename(img_path)
    # Save only the enhanced image
    out_img = gen_img[0].astype('uint8') 
    Image.fromarray(out_img).save(join(samples_dir, img_name))
    print(f"Processed and saved: {img_name}")

# --- STATISTICS ---
num_test = len(test_paths)
if (num_test==0):
    print ("\nFound no images for test")
else:
    print ("\nTotal images: {0}".format(num_test)) 
    # accumulate frame processing times
    if len(times) > 1:
        Ttime, Mtime = np.sum(times[1:]), np.mean(times[1:]) 
        print ("Time taken: {0:.2f} sec at {1:.2f} fps".format(Ttime, 1./Mtime))
    elif len(times) == 1:
        print(f"Time taken for one image: {np.sum(times):.2f} sec")
    print("\nSaved generated images in {0}\n".format(samples_dir))