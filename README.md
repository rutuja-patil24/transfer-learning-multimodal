<div align="center">

# 🔁 Transfer Learning Across Modalities

**Contrastive learning, transfer learning for images and audio, zero-shot classification with CLIP, and chest X-ray pneumonia detection**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

🎥 [Demo walkthrough video](https://youtu.be/_CgO2JLY32M)

</div>

---

## 📊 At a glance

| | Topic | Notebook | Dataset | Model | Result |
|:-:|---|---|---|---|---|
| 🧲 | Contrastive learning | [Supervised contrastive](contrastive-learning/01_Supervised_Contrastive_Learning_.ipynb) | Fashion-MNIST | Encoder trained with supervised contrastive loss + linear classifier | **87.9%** test |
| 🐶 | Image transfer learning | [Cats vs. dogs](transfer-learning/02_a_image_transfer_learning_feature_extraction.ipynb) | Cats vs. Dogs | **MobileNetV2** feature extractor | **98.5%** val. |
| 🔊 | Pretrained audio model | [YAMNet](transfer-learning/02_c_audio_transfer_learning_yamnet.ipynb) | ESC-50 clip | **YAMNet** (inference) | Qualitative |
| 🎯 | Zero-shot classification | [CLIP](zero-shot-clip/03_a_Zero_Shot_Classification.ipynb) | CIFAR-10 images | **CLIP** | 4 of 5 correct |
| 🔢 | Image benchmark | [MNIST](image-benchmarks/04_a_mnist_cnn.ipynb) | MNIST | Small CNN | **98.6%** val. |
| 👕 | Image benchmark | [Fashion-MNIST](image-benchmarks/04_b_fashionmnist_mobilenetv2.ipynb) | Fashion-MNIST | **MobileNetV2** transfer | **88.8%** |
| 🖼️ | Image benchmark | [CIFAR-10](image-benchmarks/04_c_cifar10_mobilenetv2.ipynb) | CIFAR-10 | **MobileNetV2** transfer | **80.2%** test |
| 🩻 | Medical imaging | [Pneumonia X-rays](medical-imaging/05_a_xray_pneumonia_convnet.ipynb) | Chest X-ray (5,216 train / 624 test) | CNN vs. **EfficientNetB0** | **74.5%** test (CNN) |

All numbers are the final results printed in each notebook.

---

## 🧲 Contrastive learning

Folder: [`contrastive-learning`](contrastive-learning) · [Open in Colab](https://colab.research.google.com/drive/1yojm8TRBjLXe7UI7Fg5ZQLq8Zofm-VAW?usp=sharing)

An encoder is first trained with a **supervised contrastive loss** (NT-Xent with labels), which pulls images of the same class together in embedding space and pushes different classes apart. A linear classifier is then trained on the learned embeddings, reaching **87.9%** test accuracy on Fashion-MNIST.

<div align="center">
<img src="images/contrastive-pca.png" alt="PCA of raw data vs. contrastive embeddings" width="90%">
<br><sub>PCA of the raw test images (left) vs. the contrastive embeddings (right): classes separate into clear clusters</sub>
</div>

## 🐶🔊 Transfer learning for images and audio

Folder: [`transfer-learning`](transfer-learning)

| Notebook | What it does | Colab |
|---|---|---|
| [Cats vs. dogs](transfer-learning/02_a_image_transfer_learning_feature_extraction.ipynb) | Frozen **MobileNetV2** (ImageNet) as a feature extractor, with a small classification head. **98.5%** validation accuracy. | [Open](https://colab.research.google.com/drive/1B9gxi8iWaCmmzgJKChZ37gqPj1x2P2ur?usp=sharing) |
| [YAMNet audio](transfer-learning/02_c_audio_transfer_learning_yamnet.ipynb) | Runs Google's pretrained **YAMNet** sound classifier (521 AudioSet classes) on an ESC-50 clip, with a waveform plot. Inference only, no training. | [Open](https://colab.research.google.com/drive/1OHNM4NtQlQYoKmd3g3Kk--PwHTkb09aQ?usp=sharing) |

## 🎯 Zero-shot classification with CLIP

Folder: [`zero-shot-clip`](zero-shot-clip) · [Open in Colab](https://colab.research.google.com/drive/1xyea-uHyMWmgO0isuZiZvfU53jDMueXr?usp=sharing)

**CLIP** classifies CIFAR-10 images by comparing each image to text prompts such as *"a photo of a ship"*, with **no training on CIFAR-10 at all**. It got 4 of 5 sample images right; the miss (an airplane labeled "bird") shows how low-resolution images can confuse it.

<div align="center">
<img src="images/clip-zero-shot.png" alt="CLIP zero-shot predictions" width="95%">
</div>

## 🔢 Image benchmarks

Folder: [`image-benchmarks`](image-benchmarks)

| Dataset | Model | Result | Colab |
|---|---|---|---|
| [MNIST](image-benchmarks/04_a_mnist_cnn.ipynb) | Small CNN trained from scratch (two conv layers) | 98.6% val. accuracy | [Open](https://colab.research.google.com/drive/1_6BzQkJmzZNkFDNYW0hm-dOjRcdT7VRa?usp=sharing) |
| [Fashion-MNIST](image-benchmarks/04_b_fashionmnist_mobilenetv2.ipynb) | MobileNetV2 transfer learning | 88.8% accuracy | [Open](https://colab.research.google.com/drive/1I0d04oweXxDbTzD7DxkYdPyQWxVEX_eR?usp=sharing) |
| [CIFAR-10](image-benchmarks/04_c_cifar10_mobilenetv2.ipynb) | MobileNetV2 transfer learning | 80.2% test accuracy | [Open](https://colab.research.google.com/drive/157vpZkgt7CPXlPXkJUkjewT4gpIgYpKx?usp=sharing) |

## 🩻 Medical imaging: pneumonia from chest X-rays

Folder: [`medical-imaging`](medical-imaging) · [Open in Colab](https://colab.research.google.com/drive/10iUk56ka-HUJ7KAWqxPRX1x39jof9021?usp=sharing)

Classifies chest X-rays as **normal** or **pneumonia** (5,216 training images, 624 test images), comparing three approaches:

| Approach | Test accuracy |
|---|---|
| CNN trained from scratch | **74.5%** |
| EfficientNetB0, frozen backbone | 76.1% validation (not evaluated on test) |
| EfficientNetB0, fine-tuned | 61.7% |

<div align="center">
<img src="images/xray-efficientnet-training.png" alt="EfficientNet frozen vs. fine-tuned training curves" width="85%">
<br><sub>Fine-tuning EfficientNetB0: training accuracy climbs to ~96% while validation accuracy dips and ends below the frozen model, a sign of overfitting</sub>
</div>

---

## 💡 Lessons learned

- **Pretrained isn't automatically better.** On the X-ray task, fine-tuning EfficientNetB0 reached ~96% training accuracy but only 61.7% on the test set, worse than a simple CNN (74.5%). With a small medical dataset, unfreezing a large pretrained model let it memorize the training images. Fixes to try next: unfreeze fewer layers, lower the learning rate, add augmentation and class weights.
- **Validation and test sets can disagree.** The scratch CNN scored much higher on its validation split than on the separate test set, which suggests the validation images were too similar to the training images. A held-out test set gives the honest number.
- **Contrastive pretraining changes the embedding space.** The PCA plots show classes forming clear clusters after contrastive training, which makes even a linear classifier effective.
- **Zero-shot models are powerful but imperfect.** CLIP classified images it was never trained on, but low-resolution CIFAR images caused at least one mistake.

---

<div align="center">
<sub>Built as part of CMPE 258 (Deep Learning) · MS Software Engineering · San José State University · Spring 2025</sub>
</div>
