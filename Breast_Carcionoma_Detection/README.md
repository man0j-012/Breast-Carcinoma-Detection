# Breast Cancer Image Segmentation

### Semantic Segmentation of Triple Negative Breast Cancer(TNBC) Dataset using U-Net CNN architecture

For main implementation see `Main.ipynb`

## Outline

1. [Introduction](#introduction)
   - [Triple Negative Breast Cancer](#triple-negative-breast-cancer)
   - [U-Net](#u-net)
2. [Dataset](#dataset)
3. [Results](#results)
   - [Model's prediction comparision on different datasets](comparision-of-model's-prediction-trained-on-standard-and-canny-"overlayed"-dataset)
   - [Activation Maps](activation-map)
4. [Getting Started](#getting-started)
   - [Requirements](#requirements)
   - [Installation](#installation)
   - [Dataset Directory Structure](#dataset-directory-structure)
5. [Deployments](#deployment)
6. [References](#references)

# Introduction

## Triple Negative Breast Cancer

🧬 Triple Negative Breast Cancer
Triple-negative breast cancer (TNBC) makes up about 10–15% of all breast cancers. It is more common in women under 40 and African-American women.

Unlike other invasive breast cancers, TNBC grows and spreads faster, offers fewer treatment options, and is linked with a poorer prognosis.
— American Cancer Society

Because of its aggressive nature, early detection is crucial. Delayed diagnosis often leads to limited treatment outcomes and increased mortality.
Semantic segmentation of cancer cell images allows for detailed, pixel-level identification of cancer regions, helping pathologists make faster and more accurate decisions. This project explores one such approach.

## U-Net

U-Net is a specialized Convolutional Neural Network (CNN) built for biomedical image segmentation.

It features a contracting path to capture image context and an expanding path for precise localization. This makes it highly effective in medical scenarios where structure and position matter.

In this implementation:

It uses "same" padding instead of the original "valid" padding

The output segmentation mask matches the input image dimensions

It works with images of arbitrary size as a Fully Convolutional Network (FCN)

This U-Net model is the core of our segmentation pipeline, tailored to assist in the early detection of TNBC.

<img src="img/U-Net_arch.png">

# Dataset

### Sample image from the dataset

|      Original Image       | Ground Truth Segmentation Label |
| :-----------------------: | :-----------------------------: |
| ![](img/sample_image.png) |    ![](img/sample_label.png)    |

### Sample image from the Canny edge "overlayed" dataset

|       Original Image        |  Canny Overlayed Image   |
| :-------------------------: | :----------------------: |
| ![](img/original_image.png) | ![](img/canny_image.png) |

# Results

### Comparision of model's prediction trained on Standard and Canny "overlayed" Dataset

<img src="img/compare.png">

Note: The text labels for the 3rd and 4th images (from the left) in the comparison above are swapped. Also, both the Predicted Mask and the Binary Mask shown correspond to the model trained on the Original dataset.

It is evident that the model trained on the Canny edge-enhanced dataset performs better than the one trained on the original dataset.

These results are particularly impressive given the limited size of the training set — only 33 images. Despite the data constraints, the model demonstrates strong segmentation performance.

### Activation Map

For more information and implementation see [plots.py](https://github.com/Adarsh-K/Breast-Cancer-Image-Segmentation/blob/master/plots.py)

The following visuals represent Activation Maps — also known as feature activations or layer outputs — from different layers and channels of the U-Net architecture.

These maps help us understand what the CNN is actually learning at various stages of the network. They also offer insights into other biological or medical features present in the input image that the model deems relevant.

Since the colormap used here is jet:

🔴 Red regions indicate high activation

🔵 Blue regions show low activation

🟡🟢 Yellow/Green regions represent moderate activation

These visualizations are a valuable interpretability tool, bridging the gap between deep learning and real-world medical understanding.

<img src="img/Activation_Map_1.png">

As clearly seen above, this filter has learned to segment cancer cells effectively.
The overlaid image distinctly highlights the difference between cancerous and non-cancerous regions, providing strong visual confirmation of the model’s learning.
<img src="img/Activation_Map_2.png">

This filter appears to have learned to identify empty or background regions in the image.
Interestingly, the cancer cells are marked in blue in the activation map, indicating low activation — suggesting that this filter is learning to ignore cancerous regions!

Such behavior is not uncommon — even though the entire model is trained to segment cancer cells, individual filters may specialize in learning complementary features like background suppression or boundary detection.

# Getting Started

I've aggressively documented and commented all modules as well as the main notebook (Main.ipynb), making it very easy to follow the codebase step-by-step.

To enhance clarity and deepen understanding:

🔗 I've included relevant links to external discussions ( Stack Overflow threads) to explain key concepts and implementation choices.

📈 Multiple training-related plots are provided to help you visualize the training curve, spot anomalies, and diagnose potential issues during training.

### Requirements

1. [TensorFlow_1.x](https://www.tensorflow.org/versions)
2. [Keras](https://keras.io/)
3. [Matplotlib](https://matplotlib.org/3.1.3/users/installing.html)
4. [Pillow](https://pypi.org/project/Pillow/)
5. [Numpy](https://pypi.org/project/numpy/)

**Note:** I'd suggest using [Google Colab](https://colab.research.google.com/notebooks/intro.ipynb) or [Kaggle Notebook](https://www.kaggle.com/notebooks) then you **don't need to worry about the set-up!** Plus you get **_free GPUs!_**

### Train/Test Dataset

Download the dataset from [here](https://zenodo.org/record/1175282#.Xl_4nZMzZQJ) and I used an arbitrary 33/17 split

You can also go with a standard 70:30 or 80:20 split — your choice.

Once split, make sure to arrange the directories exactly as shown below.
This structure is crucial for the proper functioning of ImageDataGenerator.flow_from_directory() in Keras:

_train, images, label, img_ are all directories and _img_ has all the images/labels. The structure below is crucial for correct working of **ImageDataGenerator.flow_from_directory()**

```bash
├── train
│   ├── images
│       ├── img
└── ├── label
        ├── img
```

Do the same for test dataset as well.

### Canny Edge Overlayed dataset

Here we are gonna produce a new dataset from the original dataset we downloaded above. Run `canny_edge_overlay.m` script.

Example for training set at location say `/home/Desktop/train`:

```At line 7 change the file path from /Users/adarshkumar/Desktop/data1/test/images/img/%d.png -> /home/Desktop/train/images/img/%d.png
Also change end index of for loop to number of examples in train dataset
Note: Change file path at line 10 to where you want the Canny Edge "overlayed" images to be saved.
```

Repeat the same steps for test dataset as well. As you might have already realised you require `MATLAB` for this but the **same can also be achieved** using [OpenCV: Canny Edge](https://docs.opencv.org/trunk/da/d22/tutorial_py_canny.html)

### Performance Evaluation Dataset

This dataset is essentially same as the Test dataset, but the dataset directory structure is quite different. _Reason explained_ in `utils.py`. The structure should be as below:

```bash
├── test2
│   ├── 0
│       ├── 0
│           ├── 0.png
├── ├── 1
│       ├── 1
│           ├── 1.png
│
│
.
.
.
```

### Running Main.ipynb

Before you run the Main.py notebook you should change the path of directories(**test, train, test2**) accordingly in modules: **augmentation.py, utils.py, plots.py**. Now we're all set! Simply run the notebook `Main.ipynb` and fine-tune the Hyper-parameters(learning rate, epoaches, steps per epoches, etc.)

# Deployment

Training a model for any other task is pretty straight forward, simply change the train/test datasets according to your need and arrange it in the structure described above, then run `Main.ipynb`. **_The plots will help you diagonse possible errors_**

You could **improve the performance on some other Bio-medical** task by using the weights saved for the original dataset in the 2 .hdf5 files we get after running `Main.ipynb` and use it as _pre-trained_ weights for the other Bio-medical tasks.

## References

1. [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
2. [Triple Negative Breast Cancer- American Cancer Society](https://www.cancer.org/cancer/breast-cancer/understanding-a-breast-cancer-diagnosis/types-of-breast-cancer/triple-negative.html)
3. [Deep Learning for Cancer Cell Detection and Segmentation: A Survey](https://www.researchgate.net/publication/334080872_Deep_Learning_for_Cancer_Cell_Detection_and_Segmentation_A_Survey)
4. [Transfusion: Understanding Transfer Learning for Medical Imaging](https://arxiv.org/abs/1902.07208)
5. [Dataset](https://zenodo.org/record/1175282#.Xl_4nZMzZQJ)

**Note:** Not an exhaustive list
