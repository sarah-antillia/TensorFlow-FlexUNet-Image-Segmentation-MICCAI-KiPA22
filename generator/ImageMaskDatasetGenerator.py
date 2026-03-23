# Copyright 2026 antillia.com Toshiyuki Arai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ImageMaskDatasetGenerator.py
# 2026/03//21

import os
import glob
import cv2
import shutil
import numpy as np
import nibabel as nib
import traceback


class ImageMaskDatasetGenerator:
  def __init__(self, size=512, blur=False):
    pass
    self.file_format = ".png"
    self.RESIZE      = (size, size)
    self.blur = blur
    self.BLUR_SIZE   = (5,5)

  def normalize(self, image):
    min = np.min(image)/255.0
    max = np.max(image)/255.0
    scale = (max - min)
    image = (image - min) / scale
    image = image.astype(np.uint8) 
    return image   

 
  def colorize_mask(self, mask):
    h, w = mask.shape[:2]
    colorized = np.zeros((h, w, 3), dtype=np.uint8) 
    """
   labels_map = {"1": "renal vein",    blue     (0, 0,255)
                 "2": "kidney",        brown    (205,133,63
                 "3": "renal artery",  dark red (180, 40,40) 
                 "4": "kidney tumor"}  violet   (113, 89,166)
    """
    #              1             2            3             4              
    rgb_colors = [(0, 0, 255),(205,133,63), (180,40,40), (113,89, 166), ]
  
    index = 1
    for color in rgb_colors:
      (r, g, b) =color
      colorized[np.equal(mask,index)] = (b, g, r)
      index += 1

    return colorized  

  def generate(self, images_dir, masks_dir, output_images_dir, output_masks_dir): 
    index = 10000
  
    image_files = sorted(glob.glob(images_dir + "/*.nii.gz"))
    mask_files  = sorted(glob.glob(masks_dir  + "/*.nii.gz"))

    num_images = len(image_files)
    num_masks  = len(mask_files)
    print(num_images, num_masks)
    num = min(num_images, num_masks)
    print(num)
    input("HIT")
    for i in range(num):
        index += 1
        #input("HIT any key")    
        idata  = nib.load(image_files[i])
        mdata  = nib.load(mask_files[i])
        images = idata.get_fdata()
        masks  = mdata.get_fdata()
        print(images.shape)
        print(masks.shape)
      
        h, w, n = images.shape
              
        for j in range(n):
          image = images[:,:,j]
          mask  = masks [:,:,j] 
          if mask.any() > 0:
            print(image.shape)
            min1, max1 = image.min(), image.max()
            if max1 > min1:
              image = (image - min1) / (max1 - min1) * 255.0
            else:
              image = image * 0

            image = image.astype("uint8") 
            image = cv2.resize(image, self.RESIZE)
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        
            out_filename = str(index) + "_" + str(j+1) + ".png"
            out_imagefilepath = os.path.join(output_images_dir, out_filename )   
            cv2.imwrite(out_imagefilepath, image)
            print("Savd {}".format(out_imagefilepath))

            mask = cv2.resize(mask, self.RESIZE)
            colorized = self.colorize_mask( mask)
            if self.blur:
              colorized = cv2.blur(colorized, self.BLUR_SIZE)
            colorized = cv2.rotate(colorized, cv2.ROTATE_90_CLOCKWISE)
            out_maskfilepath = os.path.join(output_masks_dir, out_filename )   
            cv2.imwrite(out_maskfilepath, colorized)
            print("Savd {}".format(out_maskfilepath))
          else:
            print("Skipped an empty mask")

if __name__ == "__main__":
  try:
    images_dir   = "./train/image/"   
    masks_dir    = "./train/label/"

    output_dir   = "./MICCAI-KiPA22-256x256"
    if os.path.exists(output_dir):
      shutil.rmtree(output_dir)
      os.makedirs(output_dir)
    
    output_images_dir = os.path.join(output_dir, "images")
    output_masks_dir  = os.path.join(output_dir, "masks")
  
    os.makedirs(output_images_dir)
    os.makedirs(output_masks_dir)
  
    generator = ImageMaskDatasetGenerator(size=256)
    generator.generate(images_dir,
                        masks_dir,
                        output_images_dir, 
                        output_masks_dir,)
  except:
    traceback.print_exc()