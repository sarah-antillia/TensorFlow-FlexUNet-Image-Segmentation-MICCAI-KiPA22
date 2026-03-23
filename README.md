<h2>TensorFlow-FlexUNet-Image-Segmentation-MICCAI-KiPA22 (2026/03/23)</h2>
Sarah T. Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>MICCAI-KiPA22</b> (<b>K</b>idney <b>PA</b>rsing Challenge 20<b>22</b>) 
 based on 
our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>), and a 256x256 pixels PNG
 <a href="https://drive.google.com/file/d/1ZGiBHAXyWYCdDr14k9mZBSU4MneguOS5/view?usp=sharing">
MICCAI-KiPA22-ImageMask-Dataset.zip</a> (<a href="https://interoperable-europe.ec.europa.eu/licence/creative-commons-attribution-40-international-cc-40">
CC BY 4.0
</a>), which was derived by us from <br><br>
 70 subjects training dataset of  
<a href="https://huggingface.co/datasets/YongchengYAO/KiPA22">
<b>KiPA22</b>
</a> on the huggingface.co
<br><br>
<hr>
<b>Actual Image Segmentation for MICCAI-KiPA22 Images of 256x256 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks.
<br><br>
<a href="#color-class-mapping-table">Color class mapping table</a>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10001_96.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10001_96.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10001_96.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10019_95.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10019_95.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10019_95.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10028_110.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10028_110.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10028_110.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here has been taken from the training dataset <br><br> 
<a href="https://huggingface.co/datasets/YongchengYAO/KiPA22">
<b>KiPA22</b>
</a> on the fuggingface.co.
<br><br>
, which is a redistribution of the <a href="https://kipa22.grand-challenge.org/">KiPA22 dataset.</a>
<br><br>
The following explanation was taken from <a href="https://kipa22.grand-challenge.org/">KiPA22 dataset</a> in 
<b>kipa22.grand-challenge.org</b>
<br><br>
<b>Task</b><br>
Based on the great clinical significance, we organize a new challenge named Kidney Parsing (KiPA) for Renal Cancer Treatment 2022 Challenge.
<br><br>
The KiPA challenge is an important step in the development of reliable, valid, and reproducible methods that 
<b>segment four kidney-related structures</b> on CTA images to promote surgery-based renal cancer treatment.
<br><br>
The targe structure are:<br>
<ul>
</ul>
<li><b><i>Kidney-Abnormal organ</i></b>:
Kidney structures are damaged by the tumors, losing their normal shape and making a large challenge in shape variations. </li>
<li><b><i>Tumor-Multi-subtype lesion</i></b>:
Five sub-tumor types with different appearances are in the dataset, leading to a large challenge in distribution variation. 
</li>
<li><b><i>Renal Artery-Very-thin structure</i></b>:
Renal arteries are thin structures that only account for 0.27% of the whole image, leading to a large challenge in class imbalance</li>
<li><b><i>Renal Vein-Low-significant region</i></b>:
Only a small amount of contrast agent has entered the veins making low-significant vein regions, leading to a large challenge to distinguish them from the background.</li>
</ul>
<br>
<b>Citation</b><br>
[1] He, Y., Yang, G., Yang, J., Ge, R., Kong, Y., Zhu, X., Shao,P., Shu H., Dillenseger, J.L., Li, S.,<br>
 2021. Meta grayscale adaptive network for 3D integrated renal 
structures segmentation. Medical image analysis 71, 102055. 
[<a href="https://www.sciencedirect.com/science/article/abs/pii/S1361841521001018">paper</a>]
<br><br>
[2] He, Y., Yang, G., Yang, J., Chen, Y., Kong, Y., Wu, J., Tang, L., Zhu, X., Dillenseger, J.L., Shao, P., Zhang, S., Shu, H., 
Coatrieux, J.L., Li, S., <br>
2020. Dense biased networks withs deep priori anatomy and hard region adaptation: 
Semisupervised learning for fine renal artery segmentation. Medical Image Analysis 63, 101722. 
[<a href="https://www.sciencedirect.com/science/article/abs/pii/S1361841520300864">paper</a>]
<br><br>
[3] Shao, P., Qin, C., Yin, C., Meng, X., Ju, X., Li, J., Lv, Q., Zhang, W., Xu,Z., <br>
2011. Laparoscopic partial nephrectomy with segmental renal artery clamping: technique and clinical outcomes. 
European urology 59, 849–855. 
[<a href="https://www.sciencedirect.com/science/article/abs/pii/S0302283810011395">paper</a>]
<br><br>
[4] Shao, P., Tang, L., Li, P., Xu, Y., Qin, C., Cao, Q., Ju, X., Meng, X., Lv, Q., Li, J., et al.,<br> 
2012. Precise segmental renal artery clamping under the guidance of dual-source computed tomography angiography 
during laparoscopic partial nephrectomy. European urology 62, 1001–1008. 
[<a href="https://www.sciencedirect.com/science/article/abs/pii/S0302283812006409">paper</a>]
<br><br>
<b>License</b><br>
<a href="https://interoperable-europe.ec.europa.eu/licence/creative-commons-attribution-40-international-cc-40">
CC BY 4.0
</a>
<br>
<br>
<h3>
<a id="2">
2 MICCAI-KiPA22 ImageMask Dataset
</a>
</h3>
 If you would like to train this MICCAI-KiPA22 Segmentation model by yourself,
 please download the dataset from the google drive  
 <a href="https://drive.google.com/file/d/1ZGiBHAXyWYCdDr14k9mZBSU4MneguOS5/view?usp=sharing">
MICCAI-KiPA22-ImageMask-Dataset.zip</a> (<a href="https://interoperable-europe.ec.europa.eu/licence/creative-commons-attribution-40-international-cc-40">
CC BY 4.0
</a>)
, expand the downloaded ImageMaskDataset and put it under <b>./dataset</b> folder to be
<br>
<pre>
./dataset
└─MICCAI-KiPA22
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>MICCAI-KiPA22 Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/MICCAI-KiPA22_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for the
 training set of our segmentation model.
<br>
<br>
We used the following 4 classes and colors mapping table to generate our PNG dataset with colorized masks from the original NIfTI training dataset 
by using a simple Python script <a href="./generator/ImageMaskDatasetGenerator.py">ImageMaskDatasetGenerator.py</a>.<br><br>
<a id="color-class-mapping-table"><b>MICCAI-KiPA22 color class mapping table</b></a>
<table border=1 style='border-collapse:collapse;' cellpadding='5'>
<tr><th>Indexed Color</th><th>Color</th><th>RGB</th><th>Class</th></tr>
<tr><td>1</td><td with='80' height='auto'><img src='./color_class_mapping/renal vein.png' widith='40' height='25'></td><td>(0, 0, 255)</td><td>Renal Vein</td></tr>
<tr><td>2</td><td with='80' height='auto'><img src='./color_class_mapping/kidney.png' widith='40' height='25'></td><td>(205, 133, 63)</td><td>Kidney</td></tr>
<tr><td>3</td><td with='80' height='auto'><img src='./color_class_mapping/renal artery.png' widith='40' height='25'></td><td>(180, 40, 40)</td><td>Renal Artery</td></tr>
<tr><td>4</td><td with='80' height='auto'><img src='./color_class_mapping/kidney tumor.png' widith='40' height='25'></td><td>(113, 89, 166)</td><td>Kidney Tumor</td></tr>
</table>
<br>
<br>
<b>Train_images_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_masks_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/train_masks_sample.png" width="1024" height="auto">
<br>

<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained MICCAI-KiPA22 TensorFlowFlexUNet Model by using the 
<a href="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/MICCAI-KiPA22 and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters = 16 </b> and large <b>base_kernels = (9,9)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large num_layers (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
image_width    = 256
image_height   = 256
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 5
base_filters   = 16
base_kernels   = (9,9)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (3,3)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specifed rgb color map dict for MICCAI-KiPA22 1+4 classes.<br>
<pre>
[mask]
mask_datatype= "categorized"
mask_file_format = ".png"
;MICCAI-KiPA22 rgb color map dict for 1+4 classes.
rgb_map = {(0,0,0):0, (0,0,255):1,(205,133,63):2,(180,40,40):3,(113,89,166):4, }
</pre>
<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>
By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
As shown below, early in the model training, the predicted masks from our UNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br> 
<br>
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 37,38,39)</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>

<b>Epoch_change_inference output at ending (epoch 75,76,77)</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>

In this experiment, the training process was stopped at epoch 77 by EarlyStopping callback.<br><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/train_console_output_at_epoch77.png" width="1024" height="auto"><br>
<br>

<a href="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/MICCAI-KiPA22</b> folder,<br>
and run the following bat file to evaluate TensorFlowUNet model for MICCAI-KiPA22.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer_aug.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/evaluate_console_output_at_epoch77.png" width="1024" height="auto">
<br><br>Image-Segmentation-MICCAI-KiPA22

<a href="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this <b>MICCAI-KiPA22/test</b> was low and dice_coef_multiclass was high as shown below.
<br>
<pre>
categorical_crossentropy,0.0205
dice_coef_multiclass,0.9889
</pre>
<br>
<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/MICCAI-KiPA22</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowUNet model for MICCAI-KiPA22.<br>
<pre>
./3.infer.bat
</pre>
This simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer_aug.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks of MICCAI-KiPA22 Images of 256x256 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks.
<br><br>
<a href="#color-class-mapping-table">Color class mapping table</a>
<br><br>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10001_85.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10001_85.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10001_85.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10004_113.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10004_113.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10004_113.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10008_124.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10008_124.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10008_124.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10015_65.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10015_65.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10015_65.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10020_116.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10020_116.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10020_116.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/images/10025_151.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test/masks/10025_151.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/MICCAI-KiPA22/mini_test_output/10025_151.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. Kidney PArsing Challenge 2022:</b><br>
Multi-Structure Segmentation for Renal Cancer Treatment<br>
<a href="https://kipa22.grand-challenge.org/">https://kipa22.grand-challenge.org</a>
<br><br>
<b>2. Official repository of MICCAI 2022 Challenge: KiPA22.</b><br>
<a href="https://github.com/KiPA2022/kipa22">
https://github.com/KiPA2022/kipa22</a>
<br><br>
<b>3. KiPA22 Report: U-Net with Contour Regularization for Renal Structures Segmentation</b><br>
Kangqing Ye, Peng Liu, Xiaoyang Zou, Qin Zhou and Guoyan Zheng<br>
<a href="https://arxiv.org/pdf/2208.05772v2">https://arxiv.org/pdf/2208.05772v2</a>
<br><br>
<b>4. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai @antillia.com<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model</a>
<br><br>

