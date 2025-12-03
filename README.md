# Lab 2.4: CNNs in Action

## Introduction

Welcome to Lab 2.4! You've mastered fully-connected neural networks—now it's time to learn architectures specifically designed for images. Convolutional Neural Networks (CNNs) exploit spatial structure in images, achieving dramatically better performance with fewer parameters. You'll build a CNN from scratch for FashionMNIST, understanding the critical convolution, pooling, and flatten operations that make CNNs powerful.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Understand why CNNs outperform fully-connected networks for images
- Explain the principles of translation invariance and spatial hierarchy
- Implement convolutional layers with proper channel handling
- Apply max-pooling for downsampling and hierarchy building
- Master the critical flatten operation between conv and dense layers
- Track tensor shapes through convolutional architectures
- Build a complete CNN: Conv → ReLU → Pool → Conv → ReLU → Pool → Flatten → Dense
- Achieve 90%+ accuracy on FashionMNIST (vs 85% FNN baseline)
- Debug common CNN errors (shape mismatches, channel conflicts)

---

## Getting Started

### Prerequisites

Before beginning this lab, ensure you have:
- Completed Labs 2.1-2.3 (especially Lab 2.3 for PyTorch proficiency)
- Understanding of neural network basics and training loops
- Familiarity with PyTorch tensors, nn.Module, and DataLoaders
- Python 3.9 or higher installed
- A code editor or Jupyter environment

### Setup Instructions

**Option 1: Local Setup**

1. Navigate to the lab directory: `cd lab2_4_cnns_action`
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch Jupyter notebook:
   ```bash
   jupyter notebook lab2_4_cnns_action.ipynb
   ```

**Option 2: Google Colab**

1. Upload the `lab2_4_cnns_action.ipynb` file to Google Drive
2. Open with Google Colab
3. Run first cell to verify PyTorch installation
4. FashionMNIST will auto-download when needed

### Lab Structure

Files included:
- `README.md` - This file with lab instructions
- `lab2_4_cnns_action.ipynb` - Main notebook with exercises
- `requirements.txt` - Python dependencies
- `instructor_guide.md` - 120-minute theory session

---

## Exercise Overview

You'll build a classic CNN architecture for FashionMNIST (10 clothing categories). The key challenge is understanding how tensor shapes transform through convolutional and pooling layers, culminating in the critical flatten operation before fully-connected layers. Your CNN will significantly outperform a fully-connected baseline while using fewer parameters.

### Why FashionMNIST?

- More realistic than MNIST digits
- Same 28×28 format (easy transition)
- 10 classes: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- Challenging enough to see CNN advantages
- Industry-standard benchmark

### CNN Architecture You'll Build

```
Input: (batch, 1, 28, 28)
    ↓
Conv2d(1→32, 3×3, padding=1) → (batch, 32, 28, 28)
    ↓
ReLU
    ↓
MaxPool2d(2×2) → (batch, 32, 14, 14)
    ↓
Conv2d(32→64, 3×3, padding=1) → (batch, 64, 14, 14)
    ↓
ReLU
    ↓
MaxPool2d(2×2) → (batch, 64, 7, 7)
    ↓
Flatten → (batch, 3136)  [3136 = 64 × 7 × 7]
    ↓
Linear(3136→128) → (batch, 128)
    ↓
ReLU
    ↓
Linear(128→10) → (batch, 10)
    ↓
Output (logits)
```

### Progression from Previous Labs

| Aspect | Lab 2.3 (FNN) | Lab 2.4 (CNN) |
|--------|---------------|---------------|
| **Architecture** | Fully-connected | Convolutional |
| **Layer Types** | Linear only | Conv2d + MaxPool + Linear |
| **Parameters** | ~150K | ~100K (more efficient!) |
| **MNIST Accuracy** | 98% | 99%+ |
| **FashionMNIST Accuracy** | ~85% | 90-92% |
| **Key Concept** | Deep networks | Spatial structure |

---

## Key Concepts

### Translation Invariance

**Problem:** Fully-connected networks treat shifted images as completely different
- A cat moved 10 pixels right looks totally different to an FNN
- Every pixel is independent—no concept of "nearby"

**Solution:** CNNs use sliding filters
- Same filter scans entire image
- Detects patterns regardless of position
- Like using a rubber stamp—works anywhere on the page

### Spatial Hierarchy

**Problem:** FNNs can't understand that objects are built from parts
- Pixels → edges → shapes → objects
- FNNs connect everything to everything—no hierarchy

**Solution:** CNNs build hierarchical representations
- Layer 1: Detects edges and textures
- Layer 2: Combines edges into shapes (circles, corners)
- Layer 3: Combines shapes into object parts (eyes, wheels)
- Final layers: Complete objects (faces, cars)

### Convolution Operation

**What it is:** Sliding a 3×3 filter across the image

**How it works:**
1. Place filter at top-left
2. Multiply filter values × pixel values element-wise
3. Sum products → single output value
4. Slide filter one pixel right, repeat
5. Continue across entire image

**Key parameters:**
- `kernel_size=3`: Filter is 3×3
- `in_channels`: Input channels (1 for grayscale, 3 for RGB)
- `out_channels`: Number of filters (32 means 32 different patterns)
- `padding=1`: Add border of zeros to preserve spatial size

**What it learns:**
- Filters are initialized randomly
- Backpropagation learns what patterns to detect
- Might learn: horizontal edges, vertical edges, circles, textures

### Max-Pooling

**What it is:** Downsampling by taking max value in 2×2 grids

**Why we do it:**
1. **Build hierarchy:** After pooling, filters "see" larger regions
2. **Efficiency:** Reduces size by 75% (28×28 → 14×14 → 7×7)
3. **Robustness:** Small shifts don't change max value

**How it works:**
- Divide image into non-overlapping 2×2 squares
- Take maximum value from each square
- Result is half the width and half the height

### The Critical Flatten Operation

**Problem:** Conv layers output 4D tensors `(batch, channels, height, width)`  
**Need:** Linear layers expect 2D tensors `(batch, features)`  
**Solution:** Flatten spatial dimensions

**Example:**
```
(batch, 64, 7, 7)  →  (batch, 64×7×7)  →  (batch, 3136)
```

**Calculation:**
- After second pooling: 64 channels, 7×7 spatial size
- Flatten: 64 × 7 × 7 = 3136 features
- This is the `in_features` for the first Linear layer

**PyTorch code:**
```python
x = x.view(x.size(0), -1)  # Flatten all except batch dimension
# OR
x = torch.flatten(x, start_dim=1)  # Flatten from dimension 1 onward
```

---

## What to Expect

### Expected Performance

| Model | FashionMNIST Accuracy | Parameters | Training Time (CPU) |
|-------|----------------------|------------|---------------------|
| FNN Baseline | ~85% | ~150K | 3-4 min/epoch |
| CNN (this lab) | 90-92% | ~100K | 4-5 min/epoch |
| Pre-trained CNN | 95%+ | Millions | Variable |

### Training Configuration

- **Epochs:** 5 (enough to see CNN power)
- **Batch size:** 64
- **Optimizer:** Adam (lr=0.001)
- **Loss:** CrossEntropyLoss

### Key Observations

1. **CNN converges faster** than FNN (fewer epochs needed)
2. **Higher accuracy** with fewer parameters (more efficient)
3. **Better generalization** (smaller train-test gap)
4. **First layers learn edge detectors** (can visualize)

---

## Common Issues and Troubleshooting

### Issue: "RuntimeError: mat1 and mat2 shapes cannot be multiplied"

**Cause:** Missing or incorrect flatten operation  
**Solution:**
1. Check that you flatten before first Linear layer
2. Verify flatten size calculation: `channels × height × width`
3. Example: After two 2×2 pools on 28×28: `64 × 7 × 7 = 3136`

**Debug tip:** Print shapes!
```python
print(f"Before flatten: {x.shape}")  # Should be (batch, 64, 7, 7)
x = x.view(x.size(0), -1)
print(f"After flatten: {x.shape}")   # Should be (batch, 3136)
```

### Issue: "Expected input[1] to have 32 channels, but got 1 channels"

**Cause:** Channel mismatch between layers  
**Solution:**
- First Conv2d: `in_channels=1` (grayscale input), `out_channels=32`
- Second Conv2d: `in_channels=32` (must match first's output!), `out_channels=64`

### Issue: "Size mismatch: expected 3136, got 6272"

**Cause:** Flatten size calculation wrong  
**Solution:**
- Trace spatial dimensions: 28 → Pool → 14 → Pool → 7
- Calculate: `out_channels_last_conv × 7 × 7`
- If you forgot padding: dimensions shrink (e.g., 28 → 26 → 24)

### Issue: Model accuracy stuck at ~10% (random guessing)

**Cause:** Multiple possibilities  
**Solution checklist:**
1. Forgot ReLU activations? (Add after Conv and Linear)
2. Wrong loss function? (Should be CrossEntropyLoss)
3. Labels not LongTensor? (Convert with `.long()`)
4. Optimizer not updating? (Check `zero_grad()`, `backward()`, `step()`)

### Issue: Memory error / CUDA out of memory

**Cause:** Batch size too large  
**Solution:** Reduce batch_size from 64 to 32 or 16

---

## Lab Workflow

```
1. Load FashionMNIST dataset
   - Transform: ToTensor()
   - Visualize samples from each class
   ↓
2. Create DataLoaders
   - Train and test sets
   - Batch size 64, shuffle train
   ↓
3. Define CNN Architecture
   - Conv(1→32) → ReLU → Pool
   - Conv(32→64) → ReLU → Pool
   - Flatten
   - Linear(3136→128) → ReLU
   - Linear(128→10)
   ↓
4. Implement forward() with shape tracking
   - Print shapes after each layer initially
   - Verify flatten calculation
   ↓
5. Setup training
   - Loss: CrossEntropyLoss
   - Optimizer: Adam (lr=0.001)
   ↓
6. Train for 5 epochs
   - Monitor loss and accuracy
   - Compare with FNN baseline
   ↓
7. Evaluate on test set
   - Classification report
   - Confusion matrix
   - Visualize predictions
   ↓
8. Experiments
   - Try different filter counts
   - Try deeper networks
   - Try different kernel sizes
```

---

## Experiments to Try

After completing the basic lab:

### 1. Vary Filter Counts
- Try `(16, 32)` instead of `(32, 64)`
- Try `(64, 128)` for more capacity
- Observe effect on accuracy and training time

### 2. Add More Layers
- Add a third conv block: Conv → ReLU → Pool
- Update flatten size accordingly
- Does it improve accuracy?

### 3. Change Kernel Sizes
- Try 5×5 filters instead of 3×3
- Need to adjust padding: `padding=2` for 5×5
- Compare receptive field and parameters

### 4. Remove Pooling
- What if you skip pooling layers?
- Spatial dimensions don't shrink
- Flatten size becomes HUGE
- Observe impact on memory and training

### 5. Data Augmentation
```python
transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])
```
- Does augmentation improve accuracy?
- Prevents overfitting on small datasets

---

## Shape Tracking Guide

**Critical Skill:** Always know your tensor shapes!

### Input
```
(batch, 1, 28, 28)
↓
```

### After Conv2d(1→32, 3×3, padding=1)
```
Channels: 1 → 32
Spatial: 28×28 (preserved by padding=1)
Result: (batch, 32, 28, 28)
↓
```

### After MaxPool2d(2×2)
```
Spatial: 28×28 → 14×14 (halved)
Result: (batch, 32, 14, 14)
↓
```

### After Conv2d(32→64, 3×3, padding=1)
```
Channels: 32 → 64
Spatial: 14×14 (preserved)
Result: (batch, 64, 14, 14)
↓
```

### After MaxPool2d(2×2)
```
Spatial: 14×14 → 7×7 (halved)
Result: (batch, 64, 7, 7)
↓
```

### After Flatten
```
64 × 7 × 7 = 3136
Result: (batch, 3136)
↓
```

### After Linear(3136→128)
```
Result: (batch, 128)
↓
```

### After Linear(128→10)
```
Result: (batch, 10)  [10 class logits]
```

---

## Tips for Success

- **Print shapes obsessively** during development: `print(f"After conv1: {x.shape}")`
- **Calculate flatten size on paper** before coding
- **Start simple** - get basic architecture working first
- **Use padding=1 with 3×3 kernels** to preserve dimensions
- **Match channels** - output of one layer = input of next
- **Visualize early layers** - see what filters learn
- **Compare with FNN** - appreciate CNN efficiency
- **Don't forget ReLU** after conv and linear layers
- **Use `model.eval()`** before testing (disables dropout if added)

---

## Comparison with Previous Labs

### Performance Summary

| Lab | Dataset | Model | Accuracy | Key Concept |
|-----|---------|-------|----------|-------------|
| 2.1 | MNIST | 1-2 layer FNN | 95-97% | Neural networks basics |
| 2.2 | MNIST | Transfer learning (ResNet) | 98-99% | Pre-trained models |
| 2.3 | MNIST | 3-layer FNN + Dropout | 98%+ | Robust training |
| 2.4 | **FashionMNIST** | **CNN** | **90-92%** | **Spatial structure** |

### What Makes CNNs Special

**vs Fully-Connected (Lab 2.3):**
- ✅ Exploit spatial structure (nearby pixels related)
- ✅ Translation invariant (recognize patterns anywhere)
- ✅ Fewer parameters (weight sharing through filters)
- ✅ Hierarchical features (edges → shapes → objects)
- ✅ Better for images (domain-specific architecture)

**vs Transfer Learning (Lab 2.2):**
- ✅ You build from scratch (deep understanding)
- ✅ No pre-training needed (train on your data)
- ✅ Full control over architecture
- ❌ Lower accuracy than pre-trained models (but impressive for scratch!)

---

## Additional Resources

### Must-See:
- **[CNN Explainer](https://poloclub.github.io/cnn-explainer/)** - Interactive visualization of CNN operations
- **[CS231n: CNNs for Visual Recognition](http://cs231n.stanford.edu/)** - Stanford course materials

### PyTorch Documentation:
- [nn.Conv2d](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
- [nn.MaxPool2d](https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
- [Vision Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)

### Deep Dives:
- [Understanding Convolutions](https://colah.github.io/posts/2014-07-Understanding-Convolutions/)
- [FashionMNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [Deep Learning Book - Chapter 9](https://www.deeplearningbook.org/contents/convnets.html)

---

Good luck building your first CNN from scratch! Remember: understanding tensor shapes is 90% of CNN debugging. Print shapes, calculate carefully, and appreciate how much CNNs accomplish with elegant architectural design. 🚀
