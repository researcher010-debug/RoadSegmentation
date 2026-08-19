## **A Multi-Scale Hybrid Mamba–Transformer Framework for Automatic Road Segmentation from High-Resolution Remote Sensing Images**

---

# **1. Introduction**

Semantic road segmentation from high-resolution remote sensing imagery has become an important research area in computer vision, remote sensing, and geospatial intelligence because of its extensive applications in intelligent transportation systems, autonomous navigation, digital map generation, disaster management, infrastructure monitoring, military surveillance, and Geographic Information Systems (GIS). Accurate extraction of road networks enables efficient urban planning, rapid map updating, emergency route planning, and large-scale monitoring of transportation infrastructure. Consequently, the development of robust and automated road segmentation techniques has attracted considerable attention in both academia and industry.

Despite the remarkable progress achieved by deep learning-based semantic segmentation models, automatic road extraction from remote sensing imagery remains a challenging task. Roads exhibit significant variations in width, orientation, texture, illumination, and surface materials. Furthermore, complex urban environments introduce additional challenges such as shadows, vegetation occlusions, parked vehicles, buildings, road intersections, and background objects with similar spectral characteristics. Thin roads and discontinuous road segments further increase the difficulty of preserving structural continuity during segmentation.

Convolutional Neural Networks (CNNs) have demonstrated excellent capability in learning hierarchical local feature representations through convolution operations. However, the inherently limited receptive field of convolutional layers restricts their ability to model long-range contextual dependencies, which are essential for accurately identifying continuous road structures over large spatial regions. Although deeper convolutional architectures improve semantic representation, they often increase computational complexity while still providing limited global contextual understanding.

Transformer-based architectures have recently shown remarkable performance in various computer vision tasks by employing self-attention mechanisms capable of capturing long-range dependencies. Among them, the Swin Transformer introduces shifted-window self-attention, enabling hierarchical representation learning with improved computational efficiency for high-resolution images. Nevertheless, transformer models primarily focus on global contextual information and may lose fine local spatial details that are crucial for accurate road boundary localization.

Recently, state-space models have emerged as an efficient alternative for large-scale vision applications. The Mamba architecture introduces selective state-space modeling that efficiently captures long-range dependencies while maintaining linear computational complexity. The recently proposed MambaOut architecture extends this capability to vision tasks by effectively preserving both local texture information and global structural relationships. Compared with conventional transformers, MambaOut offers improved computational efficiency while maintaining highly discriminative feature representations.

Considering the complementary strengths of state-space modeling and transformer-based contextual learning, integrating both paradigms provides significant potential for improving semantic road segmentation. MambaOut effectively preserves local structural continuity and sequential spatial information, whereas the Swin Transformer captures global contextual dependencies across complex scenes. Combining these complementary feature representations can substantially improve segmentation accuracy and robustness.

Motivated by these observations, this research proposes a **Multi-Scale Hybrid Mamba–Transformer Framework** for automatic road segmentation from high-resolution remote sensing images. The proposed framework employs a **dual-encoder architecture** consisting of a **MambaOut encoder** and a **Swin Transformer encoder** operating simultaneously to extract complementary multi-scale feature representations. These features are integrated using an **Adaptive Multi-Scale Feature Fusion module**, enabling effective interaction between local structural information and global contextual semantics. The fused representations are subsequently refined through a **Feature Pyramid Network (FPN)** to aggregate semantic information across multiple spatial resolutions, thereby improving the segmentation of roads with varying widths and complex geometrical structures. Finally, a lightweight **U-Net decoder** progressively reconstructs high-resolution feature representations using hierarchical skip connections, while a segmentation head generates accurate pixel-wise road probability maps.

The proposed framework combines the advantages of **state-space modeling**, **hierarchical transformer learning**, **adaptive feature fusion**, and **multi-scale semantic aggregation** within a unified segmentation architecture. This integrated design aims to improve segmentation accuracy, preserve road continuity, enhance boundary localization, and achieve robust generalization across diverse remote sensing environments.

---

# **2. Dataset**

## **2.1 Dataset Name**

**TGRS Road Detection Dataset**

---

## **2.2 Dataset Link**

**Kaggle Dataset**

[https://www.kaggle.com/datasets/ipythonx/tgrs-road/data](https://www.kaggle.com/datasets/ipythonx/tgrs-road/data)

---

## **2.3 Dataset Description**

The proposed framework is evaluated using the **TGRS Road Detection Dataset**, a publicly available benchmark dataset developed for semantic road segmentation from high-resolution remote sensing imagery. The dataset consists of aerial and satellite images together with manually annotated binary road masks representing the corresponding ground-truth segmentation.

The dataset contains diverse geographical environments, including urban, suburban, and rural regions. Road networks exhibit considerable variations in width, orientation, pavement texture, illumination conditions, vegetation coverage, shadows, surrounding buildings, and complex road intersections. Such diversity makes the dataset highly suitable for evaluating the robustness and generalization capability of deep semantic segmentation models under realistic operating conditions.

The original dataset is organized into three subsets:

* **Training**
* **Validation**
* **Testing**

To maximize data utilization, all available samples are merged into a unified dataset. Each satellite image is automatically paired with its corresponding binary road mask using unique numerical identifiers extracted from the filenames. The complete dataset is then randomly shuffled using a fixed random seed and divided into:

* **Training Set : 70%**
* **Testing Set : 30%**

This unified splitting strategy improves sample diversity, eliminates inconsistencies introduced by predefined dataset partitions, and ensures reproducible experimental evaluation.

---

## **2.4 Dataset Preparation**

The dataset preparation process consists of the following sequential steps:

1. Collection of high-resolution satellite images and corresponding road masks.
2. Automatic matching of image–mask pairs using numerical filename identifiers.
3. Merging of the original training, validation, and testing subsets into a unified dataset.
4. Random shuffling using a fixed random seed.
5. Division of the dataset into **70% training** and **30% testing** subsets.
6. Storage of paired images and masks using a unified naming convention for efficient loading during network training.

Let the complete dataset be represented as

$$
D={(I_i,M_i)}_{i=1}^{N}
$$

where

* $(I_i)$ represents the $(i^{th})$ satellite image,
* $(M_i)$ represents the corresponding binary road mask,
* $(N)$ denotes the total number of image–mask pairs.

The dataset is partitioned as

$$
D=D_{train}\cup D_{test}
$$

such that

$$
|D_{train}|=0.7N,\qquad
|D_{test}|=0.3N
$$

where

* $(D_{train})$ denotes the training dataset.
* $(D_{test})$ denotes the testing dataset.

---

# **3. Research Novelty**

The proposed research introduces several significant contributions toward automatic road segmentation from high-resolution remote sensing imagery.

### **• Novel Hybrid Dual-Encoder Architecture**

A novel semantic segmentation framework integrating **MambaOut** and **Swin Transformer** is proposed to simultaneously learn local structural features and long-range contextual dependencies.

---

### **• Adaptive Multi-Scale Feature Fusion**

Instead of directly concatenating encoder features, an adaptive fusion strategy is introduced that learns complementary feature interactions at multiple hierarchical levels using learnable channel projection.

For the $(i^{th}$)$ feature level,

$$
F_i^{Fusion}
=

\phi
\left(
Conv_{1\times1}
(F_i^{M}\oplus F_i^{S})
\right)
$$

where

* $(F_i^{M})$ denotes MambaOut features,
* $(F_i^{S})$ denotes Swin Transformer features,
* $(\oplus)$ represents channel-wise concatenation,
* $(\phi(\cdot))$ denotes Batch Normalization followed by ReLU activation.

---

### **• Multi-Scale Semantic Learning**

A Feature Pyramid Network (FPN) is employed to aggregate semantic information across multiple resolutions, enabling robust detection of both narrow roads and wide highways.

The pyramid feature generation is defined as

$$
P_i
=

L_i(F_i^{Fusion})
+
Up(P_{i+1})
$$

where

* $(L_i(\cdot))$ represents lateral convolution,
* $(Up(\cdot))$ denotes bilinear upsampling.

---

### **• Hierarchical Feature Reconstruction**

A lightweight U-Net decoder progressively reconstructs high-resolution feature maps through hierarchical skip connections, improving localization of fine road boundaries and preserving structural continuity.

---

### **• Comprehensive Structural Learning**

The framework incorporates multiple complementary loss functions to evaluate segmentation quality, including Binary Cross-Entropy Loss, Dice Loss, Boundary Loss, and Topology Loss, allowing simultaneous assessment of region overlap, boundary consistency, and structural connectivity.

---

### **• Extensive Experimental Validation**

The proposed framework will be validated through comprehensive quantitative evaluation, qualitative visualization, and extensive ablation studies to analyze the contribution of each major architectural component.

---

# **4. Proposed Methodology**

The proposed **Multi-Scale Hybrid Mamba–Transformer Framework** is designed to accurately segment road regions from high-resolution remote sensing images by integrating complementary feature representations learned through state-space modeling and transformer-based contextual learning. The framework consists of four sequential stages: **image preprocessing, dual-encoder feature extraction, adaptive multi-scale feature fusion, feature pyramid learning, hierarchical decoder reconstruction, and road segmentation prediction**. The overall architecture is illustrated in Figure X.

---

# **4.1 Image Preprocessing**

Prior to feature extraction, all satellite images undergo a standardized preprocessing pipeline to enhance image quality, normalize intensity distributions, and suppress unwanted artifacts.

Let the input satellite image be

$$
I \in \mathbb{R}^{H\times W\times3}
$$

where $(H)$ and $(W)$ denote image height and width.

Initially, median filtering is applied to suppress impulse noise while preserving important road boundaries.

$$
I_1=Median(I)
$$

The filtered image is transformed into the LAB color space

$$
I_{LAB}=RGB2LAB(I_1)
$$

where the luminance component is enhanced using Contrast Limited Adaptive Histogram Equalization (CLAHE)

$$
L'=CLAHE(L)
$$

The enhanced image is converted back into RGB space

$$
I_2=LAB2RGB(L',A,B)
$$

Finally,

$$
I_p=Resize(I_2)
$$

where $(I_p)$ represents the preprocessed image used for training.

Similarly, each ground-truth road mask is resized, binarized, and refined using morphological opening and closing operations

$$
M_p
=

Close(Open(Binary(Resize(M))))
$$

This preprocessing pipeline improves local contrast while preserving road continuity and removing isolated artifacts.

---

# **4.2 Dual-Encoder Feature Extraction**

To simultaneously capture local spatial information and long-range contextual dependencies, the proposed framework employs two complementary feature extraction branches operating in parallel.

---

## **4.2.1 MambaOut Encoder**

The first branch utilizes the **MambaOut encoder**, which is based on state-space modeling.

Unlike conventional CNNs, MambaOut efficiently models long-range spatial dependencies while maintaining linear computational complexity.

Given the input image

$$
I_p
$$

the Mamba encoder extracts four hierarchical feature maps

$$
F_i^{M}
=

\mathcal{M}(I_p),
\qquad
i=1,2,3,4
$$

where

* $(F_1^{M})$ contains low-level spatial features,
* $(F_2^{M})$ captures intermediate semantic representations,
* $(F_3^{M})$ models higher semantic structures,
* $(F_4^{M})$ contains rich global representations.

---

## **4.2.2 Swin Transformer Encoder**

In parallel, the second encoder employs the **Swin Transformer**, which performs hierarchical representation learning through shifted-window self-attention.

The extracted features are represented as

$$
F_i^{S}
=

\mathcal{S}(I_p),
\qquad
i=1,2,3,4
$$

where each stage progressively enlarges the receptive field while preserving computational efficiency.

The MambaOut encoder effectively captures structural continuity, whereas the Swin Transformer models global contextual relationships, making both feature representations highly complementary.

---

# **4.3 Adaptive Multi-Scale Feature Fusion**

The feature maps extracted from both encoders are fused at every hierarchical level.

For each feature level,

$$
F_i^{Fusion}
=

\phi
\left(
Conv_{1\times1}
\left[
F_i^{M}
\oplus
F_i^{S}
\right]
\right)
$$

where

* $(\oplus)$ denotes channel-wise concatenation,

* $(Conv_{1\times1})$ performs learnable channel projection,

* $(\phi(\cdot))$ denotes Batch Normalization followed by ReLU activation.

This adaptive fusion strategy effectively combines

* local structural information,

* long-range contextual information,

* discriminative semantic representations,

while simultaneously reducing redundant channels.

Unlike conventional concatenation-based fusion, the proposed adaptive fusion module learns optimal feature interactions across multiple spatial scales.

---

# **4.4 Multi-Scale Feature Aggregation**

Although fused feature maps contain rich semantic information, they exist at different resolutions.

To integrate these representations, a **Feature Pyramid Network (FPN)** is employed.

Initially,

$$
P_4=L_4(F_4^{Fusion})
$$

where (L_i) represents lateral convolution.

Higher-level semantic information is propagated downward using

$$
P_i
=

L_i(F_i^{Fusion})
+
Up(P_{i+1}),
\qquad
i=3,2,1
$$

where

* $(Up(\cdot))$ denotes bilinear interpolation.

Each pyramid feature is refined using convolutional blocks

$$
P_i'
=

Conv(P_i)
$$

This process enables effective semantic aggregation across multiple resolutions, improving segmentation of

* narrow roads,

* wide roads,

* road intersections,

* discontinuous road structures.

---

# **4.5 Hierarchical Decoder Reconstruction**

The aggregated pyramid features are progressively reconstructed using a lightweight **U-Net decoder**.

At every decoder stage,

$$
D_i
=

Conv
\left(
Up(D_{i+1})
\oplus
P_i'
\right)
$$

where

* $(D_i)$ denotes decoder features,

* $(P_i')$ represents refined pyramid features,

* $(Conv(\cdot))$ denotes Double Convolution,

* $(Up(\cdot))$ denotes bilinear interpolation.

Hierarchical skip connections preserve fine spatial information while progressively recovering high-resolution feature representations.

Consequently, thin road boundaries and small road segments can be reconstructed more accurately.

---

# **4.6 Road Segmentation Head**

The reconstructed decoder feature is forwarded into the segmentation head for pixel-wise prediction.

The segmentation head consists of

* 3×3 Convolution

* ReLU Activation

* 1×1 Convolution

Mathematically,

$$
Z
=

Conv_{1\times1}
\left(
ReLU
\left(
Conv_{3\times3}(D_1)
\right)
\right)
$$

The probability map is computed using

$$
P
=

\sigma(Z)
$$

where

$(\sigma(\cdot))$ denotes the sigmoid activation.

Finally,

$$
\hat{Y}(x)
=

\begin{cases}
1,&P(x)\ge0.5\
0,&P(x)<0.5
\end{cases}
$$

where

* 1 denotes road,

* 0 denotes background.

---

# **4.7 Model Optimization**

The proposed framework is optimized using Binary Cross-Entropy Loss.

$$
L_{BCE}
=

*

\frac1N
\sum_{i=1}^{N}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
$$

where

* $(y_i)$ denotes the ground-truth label,

* $(p_i)$ denotes the predicted probability.

To monitor segmentation quality, three additional losses are computed.

### Dice Loss

$$
L_{Dice}
=

1-
\frac
{2|P\cap G|+\epsilon}
{|P|+|G|+\epsilon}
$$

which evaluates segmentation overlap.

---

### Boundary Loss

$$
L_{Boundary}
=

|
\nabla P
--------

\nabla G
|_1
$$

which measures boundary consistency.

---

### Topology Loss

$$
L_{Topology}
=

|
AvgPool(P)
----------

AvgPool(G)
|_2^2
$$

which evaluates structural continuity of the road network.

Although **Binary Cross-Entropy Loss** is used for network optimization, Dice, Boundary, and Topology losses provide complementary assessment of segmentation quality during training.

---

# **5. Performance Evaluation**

The effectiveness of the proposed **Multi-Scale Hybrid Mamba–Transformer Framework** is evaluated using both quantitative and qualitative analyses. Quantitative evaluation measures the segmentation accuracy of the proposed model, whereas qualitative evaluation assesses the visual quality of the predicted road masks. All experiments are performed using the testing dataset, and the predicted segmentation masks are compared with the corresponding ground-truth annotations.

---

## **5.1 Evaluation Metrics**

The proposed framework is evaluated using standard semantic segmentation metrics.

### **Pixel Accuracy (PA)**

Pixel Accuracy measures the percentage of correctly classified pixels.

$$
PA=\frac{TP+TN}{TP+TN+FP+FN}
$$

where

* $(TP)$: True Positive
* $(TN)$: True Negative
* $(FP)$: False Positive
* $(FN)$: False Negative

---

### **Precision**

Precision evaluates the proportion of predicted road pixels that are actually road pixels.

$$
Precision=\frac{TP}{TP+FP}
$$

---

### **Recall (Sensitivity)**

Recall measures the percentage of actual road pixels correctly detected.

$$
Recall=\frac{TP}{TP+FN}
$$

---

### **Specificity**

Specificity measures the percentage of correctly identified background pixels.

$$
Specificity=\frac{TN}{TN+FP}
$$

---

### **F1-Score**

The F1-score represents the harmonic mean of Precision and Recall.

$$
F1=
\frac{2\times Precision \times Recall}
{Precision+Recall}
$$

---

### **Intersection over Union (IoU)**

IoU measures the overlap between the predicted and ground-truth segmentation.

$$
IoU=
\frac{TP}{TP+FP+FN}
$$

---

### **Dice Score**

Dice Score evaluates segmentation similarity.

$$
Dice=
\frac{2TP}
{2TP+FP+FN}
$$

---

### **Binary Cross-Entropy Loss**

$$
L_{BCE}
=

*

\frac1N
\sum_{i=1}^{N}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
$$

---

### **Dice Loss**

$$
L_{Dice}
========

1-
\frac
{2|P\cap G|+\epsilon}
{|P|+|G|+\epsilon}
$$

---

## **5.2 Qualitative Evaluation**

Besides quantitative metrics, qualitative analysis is performed using visual inspection of the generated segmentation outputs.

The proposed framework generates:

* Binary road segmentation masks
* Road probability maps
* Training and testing prediction results
* Training and validation loss curves
* Learning-rate schedule
* Performance comparison graphs
* Confusion matrices

These visualizations provide comprehensive insights into segmentation accuracy, boundary preservation, and structural continuity.

---

# **6. Ablation Study**

To validate the effectiveness of each component of the proposed framework, extensive ablation experiments are conducted. Each experiment progressively introduces a new architectural component while keeping the remaining settings unchanged.

| **Model**          | **Configuration**                                                                                                   | **Objective**                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| **M1**             | MambaOut Encoder + U-Net Decoder                                                                                    | Evaluates the capability of state-space modeling alone for road segmentation.     |
| **M2**             | Swin Transformer Encoder + U-Net Decoder                                                                            | Evaluates transformer-based global contextual feature learning.                   |
| **M3**             | MambaOut + Swin Transformer + U-Net Decoder                                                                         | Investigates the benefit of combining complementary dual-encoder representations. |
| **M4**             | MambaOut + Swin Transformer + Adaptive Feature Fusion + U-Net Decoder                                               | Evaluates the contribution of the proposed adaptive feature fusion module.        |
| **M5**             | MambaOut + Swin Transformer + Adaptive Feature Fusion + Feature Pyramid Network + U-Net Decoder                     | Measures the effectiveness of multi-scale semantic aggregation.                   |
| **Proposed Model** | MambaOut + Swin Transformer + Adaptive Feature Fusion + Feature Pyramid Network + U-Net Decoder + Segmentation Head | Evaluates the complete hybrid road segmentation framework.                        |

The contribution of each module is analyzed by comparing Pixel Accuracy, Precision, Recall, Specificity, F1-score, IoU, Dice Score, BCE Loss, and Dice Loss.

---

# **7. Expected Research Contributions**

The proposed research is expected to make the following contributions to automatic road segmentation from high-resolution remote sensing imagery.

### **Contribution 1**

Development of a **novel Multi-Scale Hybrid Mamba–Transformer Framework** that combines state-space modeling and transformer-based contextual learning within a unified semantic segmentation architecture.

---

### **Contribution 2**

Design of a **dual-encoder feature extraction strategy** capable of simultaneously learning local structural information and long-range contextual dependencies for robust road representation.

---

### **Contribution 3**

Introduction of an **Adaptive Multi-Scale Feature Fusion module** that effectively integrates complementary representations extracted from heterogeneous encoders while suppressing redundant information.

---

### **Contribution 4**

Integration of a **Feature Pyramid Network (FPN)** for hierarchical semantic aggregation, improving segmentation performance across roads with different widths, orientations, and complex topological structures.

---

### **Contribution 5**

Development of a lightweight **U-Net decoder** capable of progressively reconstructing high-resolution feature representations while preserving fine road boundaries and structural continuity.

---

### **Contribution 6**

Comprehensive evaluation of segmentation quality using multiple quantitative metrics, qualitative visualizations, and extensive ablation studies to demonstrate the effectiveness of each architectural component.

---

# **8. Complete Architecture Pipeline**

```text
Input High-Resolution Remote Sensing Image
                     │
                     ▼
┌─────────────────────────────────────────────────────┐
│                Image Preprocessing                  │
│ • Median Filtering                                  │
│ • LAB Color Space Conversion                        │
│ • CLAHE Enhancement                                 │
│ • RGB Conversion                                    │
│ • Image Resizing                                    │
│ • Binary Thresholding                               │
│ • Morphological Opening                             │
│ • Morphological Closing                             │
└─────────────────────────────────────────────────────┘
                     │
                     ▼
        ┌────────────────────────────────┐
        │    Dual-Encoder Feature        │
        │        Extraction              │
        └────────────────────────────────┘
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
  MambaOut Encoder      Swin Transformer
  (Stage 1–4)           (Stage 1–4)
          │                     │
          └──────────┬──────────┘
                     ▼
     Adaptive Multi-Scale Feature Fusion
 (Concatenation + 1×1 Conv + BN + ReLU)
                     │
                     ▼
      Feature Pyramid Network (FPN)
     (Top-Down Multi-Scale Aggregation)
                     │
                     ▼
          U-Net Decoder Reconstruction
 (Upsampling + Skip Connections + Double Conv)
                     │
                     ▼
          Road Segmentation Head
      (3×3 Conv → ReLU → 1×1 Conv)
                     │
                     ▼
          Pixel-wise Road Probability Map
                     │
               Sigmoid Activation
                     │
                     ▼
          Binary Road Segmentation Mask
                     │
                     ▼
┌─────────────────────────────────────────────────────┐
│             Performance Evaluation                  │
│ • BCE Loss                                          │
│ • Dice Loss                                         │
│ • Pixel Accuracy                                    │
│ • Precision                                         │
│ • Recall                                            │
│ • Specificity                                       │
│ • F1-Score                                          │
│ • IoU                                               │
│ • Dice Score                                        │
│ • Prediction Masks                                  │
│ • Probability Maps                                  │
│ • Confusion Matrix                                  │
│ • Learning Curves                                   │
│ • Comparative Performance Graphs                    │
└─────────────────────────────────────────────────────┘
```