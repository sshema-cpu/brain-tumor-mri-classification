# Brain Tumor MRI Classification Using Deep Learning

**Ethan Paredez and Sam Shema** | Texas Christian University | Deep Learning, Fall 2026

## Overview

Can deep learning reliably distinguish meningioma, glioma, and pituitary tumors from MRI images of previously unseen patients? We compare a CNN trained from scratch with a pretrained ResNet-18, investigate patient-level data leakage, and evaluate training-only data augmentation.

This project is for educational and research purposes, not clinical diagnosis.

## Research questions

1. How does a scratch CNN compare with pretrained ResNet-18?
2. How does augmentation affect generalization?
3. How does patient-level versus image-level splitting affect evaluation reliability?

## Dataset

We use the [Figshare Brain Tumor Dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427): 3,064 MRI images from 233 patients. The notebook downloads the dataset directly using the Figshare API and extracts the MATLAB HDF5 files in Colab. No shared Google Drive folder is needed for downloading or training.

| Tumor type | Images |
|---|---:|
| Meningioma | 708 |
| Glioma | 1,426 |
| Pituitary tumor | 930 |
| Total | 3,064 |

## Methodology

### Data splitting

Patients are stratified by tumor category with seed 42. All images belonging to one patient remain in the same partition.

| Partition | Patients | Images |
|---|---:|---:|
| Training | 163 | 2,150 |
| Validation | 35 | 494 |
| Testing | 35 | 420 |

Training updates model weights; validation selects the best checkpoint; testing measures performance on held-out images. The notebook verifies that patient IDs do not overlap across these partitions. For comparison, an intentionally leakage-prone image-level split contains 2,144 training, 460 validation and 460 test images.

### Preprocessing

- Read grayscale MRI images with h5py.
- Apply per-image min-max scaling to [0, 1] before resizing to 224 × 224.
- Convert labels from 1–3 to 0–2.
- For ResNet-18, repeat grayscale into three channels and apply ImageNet mean/std normalization.
- Use full images rather than tumor masks.

### Architectures

**Scratch CNN:** Three 3 × 3 convolutional layers with 16, 32 and 64 output channels, ReLU activations, and 2 × 2 max pooling. Spatial dimensions decrease from 224 to 112 to 56 to 28. Global average pooling produces 64 features, followed by a linear layer with three output logits. The model has 23,491 trainable parameters.

**Pretrained ResNet-18:** ImageNet-pretrained residual network with eight residual blocks. Skip connections help gradients flow through the network and allow blocks to learn residual changes. Replace the final classifier with a 512-to-3 linear layer and fine-tune the entire network (approximately 11.18 million trainable parameters).

### Training settings

| Setting | CNN | ResNet-18 |
|---|---|---|
| Epoch budget | 25 | 10 |
| Learning rate | 0.001 | 0.0001 |
| Batch size | 16 | 16 |
| Optimizer | Adam | Adam |
| Weight decay | 0.0001 | 0.0001 |
| Loss | Cross-entropy | Cross-entropy |
| Seed | 42 | 42 |

The CNN learns from random initialization; the lower ResNet learning rate helps preserve pretrained features during fine-tuning. The epoch with highest validation macro-F1 is restored before testing. These settings were not established as globally optimal through a systematic hyperparameter search.

### Augmentation

Only training images receive random augmentation. Validation and test images receive consistent preprocessing without random transformations.

- None: standard preprocessing.
- Geometric: random affine rotation up to ±10 degrees and translation up to 5% in each direction, bilinear interpolation and zero fill.
- Intensity: brightness and contrast jitter of 0.15.
- Combined: geometric followed by intensity augmentation.

### Evaluation metrics

Accuracy measures overall correct predictions. Macro-F1 averages the F1 scores of all three tumor classes equally, preventing the largest class from dominating the summary. F1 is the harmonic mean of precision and recall. Per-class recall and confusion matrices help identify which tumor types are missed. A majority-class baseline always predicts glioma.

## Final test results

| Model | Split | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Majority class | Patient | 44.8% | 20.6% |
| Scratch CNN | Patient | 69.0% | 68.4% |
| Pretrained ResNet-18 | Patient | **88.6%** | **87.4%** |
| CNN + geometric | Patient | 69.8% | 69.4% |
| ResNet-18 + intensity | Patient | 87.9% | 86.6% |
| Scratch CNN | Image | 70.9% | 68.7% |
| ResNet-18 | Image | 97.6% | 97.3% |

Full results, including class recall, are in [results/final_results.csv](results/final_results.csv).

### Data leakage

In the image-level split, 180 of 184 test patients also appeared in training, and 455 of 460 test images (98.9%) came from patients represented in training. ResNet-18 scored 9.0 percentage points higher in accuracy on the image-level split. This suggests that patient overlap can inflate apparent generalization; it does not prove memorization or isolate leakage as the sole cause because test compositions differ.

### Augmentation results

| Strategy | CNN best validation F1 (epoch) | ResNet best validation F1 (epoch) |
|---|---:|---:|
| None | 0.632 (24) | 0.946 (2) |
| Geometric | 0.644 (12) | 0.955 (8) |
| Intensity | 0.609 (18) | 0.963 (7) |
| Combined | 0.592 (18) | 0.938 (4) |

Geometric augmentation was selected for CNN and intensity for ResNet-18 using validation macro-F1. CNN test accuracy increased by 0.8 percentage points; ResNet test accuracy decreased by 0.7 points. More augmentation did not necessarily improve generalization. These small changes are not established as statistically significant. Combined augmentation was compared on validation, not tested.

The baseline validation entries above are corrected from the latest training logs; the notebook's manually entered Step 22 summary retained earlier baseline values. See [results/augmentation_summary.csv](results/augmentation_summary.csv).

## Reproducing the experiments

1. Clone or download this repository and open the research `.ipynb` notebook in Google Colab.
2. Select a GPU runtime (recommended). CPU fallback is supported but slower.
3. Install missing dependencies from `requirements.txt` if needed. Colab normally provides most dependencies, including PyTorch.
4. Run the notebook in order. It downloads and extracts the dataset automatically and downloads ImageNet weights when needed. Internet access and sufficient disk space are required.
5. The final optional export cells use `/content/drive/MyDrive/brain_tumor_results`; mount your own Google Drive first or change `output_dir` to `/content/brain_tumor_results`.

Recorded environment: PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130. Other package versions were not recorded. Use a compatible PyTorch/torchvision pair for your platform. Fixed seeds and deterministic cuDNN settings improve reproducibility but do not guarantee identical results across hardware and software versions.

The raw dataset and trained weights are intentionally excluded from Git. The CSV files preserve recorded results without requiring GPU access.

## Limitations and future work

- No external validation or systematic repeated-seed evaluation; clinical readiness is not demonstrated.
- Predictions are made per MRI slice, not aggregated per patient.
- The dataset contains three known tumor types and no healthy control class.
- Architecture, parameter count, pretraining and training settings differ between models, so their individual contributions cannot be isolated.
- Baseline test results were inspected before the augmentation experiments; an independent untouched holdout would strengthen future evaluation.
- Compare scratch and pretrained ResNet-18, investigate other depths, compare full images with tumor masks, aggregate slice predictions by patient, and test independent datasets.

## Conclusion

Pretrained ResNet-18 provided the strongest observed patient-disjoint test performance. Patient-level splitting is more informative for evaluating generalization to new patients than an image split with substantial patient overlap. Augmentation effects were modest and model-dependent. The results are promising for research but do not establish clinical reliability.

## References

- J. Cheng, Brain tumor dataset, Figshare. https://doi.org/10.6084/m9.figshare.1512427
- J. Cheng et al., Enhanced performance of brain tumor classification via tumor region augmentation and partition, PLOS ONE, 2015. https://doi.org/10.1371/journal.pone.0140381
- K. He et al., Deep Residual Learning for Image Recognition, CVPR, 2016. https://arxiv.org/abs/1512.03385
- E. Yagis et al., Effect of data leakage in brain MRI classification using 2D convolutional neural networks, Scientific Reports, 2021. https://doi.org/10.1038/s41598-021-01681-w
- C. Shorten and T. M. Khoshgoftaar, A survey on image data augmentation for deep learning, 2019. https://doi.org/10.1186/s40537-019-0197-0
