# **Module Name: Neural Network Architectures - CNNs in Action**

**Module Time:** 120 minutes

---

**What This Module is About:**  
This module explores different neural network architectures optimized for specific data types, with deep focus on Convolutional Neural Networks (CNNs) for computer vision. Students learn why spatial architectures matter, how convolutions and pooling preserve hierarchical structure, and implement a complete CNN from scratch for image classification.

**Core Objectives:**  
- Differentiate between architecture types: Feed-forward (tabular), CNNs (spatial/images), RNNs (sequential)
- Explain CNN mechanics: kernels, pooling, spatial hierarchies, and dimensionality reduction
- Design and implement multi-layer CNNs in PyTorch with proper tensor shape handling
- Understand translation invariance and spatial hierarchy principles in computer vision
- Debug the critical flatten operation between convolutional and dense layers

**Must-Hit Topics:**  
- Computer vision problem categories (classification, segmentation, detection)
- Translation invariance and spatial hierarchy principles
- Convolution operation with learnable filters
- Max-pooling for downsampling and hierarchy building
- CNN architecture: Conv → ReLU → Pool → Flatten → Dense
- Tensor shape tracking through convolutional layers
- Comparison with fully-connected baselines

---

## 1. **Traditional Deep Learning Architectures**
**(Time: ~10 minutes)**

-   **Purpose:** Establish the landscape of neural network architectures and why different data types require different designs.

-   **Talking Points:**
    -   **Architecture as data-specific design:** Just like you wouldn't use a hammer to tighten a screw, you don't use the same neural network for all data types
    -   **Three traditional families:**
        -   **Feedforward Neural Networks (FNNs):** For structured/tabular data (spreadsheets, databases)
            -   Examples: Credit risk prediction, fraud detection, house price prediction
            -   What we built in Lab 2.3—fully connected layers
        -   **Convolutional Neural Networks (CNNs):** For spatial data (images, medical scans, satellite imagery)
            -   Examples: Object recognition, medical image analysis, facial recognition
            -   Today's focus—exploiting spatial structure
        -   **Recurrent Neural Networks (RNNs):** For sequential data (time series, text, speech)
            -   Examples: Stock prediction, speech recognition, language translation
            -   Brief overview today, deeper dive in Unit 3
    -   **Why architecture matters:**
        -   FNNs treat pixels as independent features (ignores spatial relationships)
        -   CNNs understand that nearby pixels are related (preserves structure)
        -   RNNs understand that order matters (sequential dependencies)
    -   **The evolution:** Early computer vision used FNNs (poor results) → CNNs revolutionized the field (2012 AlexNet breakthrough) → Now CNNs dominate all computer vision tasks

-   **Teaching Tips:**
    -   Visual diagram: Show the same data (image) being processed by FNN vs CNN
    -   Concrete example: "An FNN sees pixel 1, pixel 2, pixel 3... A CNN sees 'this group of pixels forms an edge'"
    -   Connect to previous labs: "Lab 2.3 was an FNN. Today we add convolutional layers to leverage image structure"
    -   Preview power: "A simple CNN will outperform our best FNN from Lab 2.3 with fewer parameters"
    -   Address confusion: "CNNs aren't 'smarter'—they're specialized. Like how a sports car isn't better than a truck, just optimized for different tasks"

---

## 2. **Deep Dive: Convolutional Neural Networks (CNNs)**
**(Time: ~25 minutes)**

-   **Purpose:** Build deep understanding of why CNNs work for images through two fundamental principles, then explain the mechanics of convolutions and pooling.

-   **Talking Points:**
    -   **What is Computer Vision?**
        -   Field of computer science dealing with image understanding
        -   Dominated by deep learning (CNNs) since ~2012
        -   Three main problem categories:
            1. **Image Classification:** "Is this a cat or dog?" (entire image → single label)
            2. **Image Segmentation:** "Label every pixel" (pixel-level understanding)
            3. **Object Detection:** "Where are the objects?" (bounding boxes + labels)
        -   Today: Focus on classification, but concepts apply to all three
    
    -   **Principle #1: Translation Invariance**
        -   The visual world doesn't change meaning when shifted
        -   A cat moved 10 pixels to the right is still a cat
        -   **Problem with FNNs:** Every pixel is a separate feature. If image shifts, all features change → model confused
        -   **CNN solution:** Convolutions scan the entire image, finding patterns regardless of position
        -   Analogy: "Like using a rubber stamp—doesn't matter where you stamp, the pattern is recognized"
    
    -   **Principle #2: Spatial Hierarchy**
        -   Visual recognition is hierarchical: pixels → edges → shapes → objects
        -   A face is made of eyes, nose, mouth (which are made of curves and edges)
        -   **Problem with FNNs:** Every pixel connects to every neuron—no concept of "nearby"
        -   **CNN solution:** Convolutional layers build hierarchical representations
            -   Layer 1: Detects edges and textures
            -   Layer 2: Combines edges into shapes
            -   Layer 3: Combines shapes into object parts
            -   Final layers: Complete objects
    
    -   **The Convolution Operation:**
        -   **What it is:** Sliding a small matrix (filter/kernel) across the image
        -   **Filter specifications:**
            -   Size: Usually 3×3 (sometimes 5×5, rarely larger)
            -   Number: We specify how many filters (e.g., 32 filters = 32 output channels)
            -   Weights: Learned during training (not hand-designed)
        -   **How it works:**
            1. Place 3×3 filter at top-left of image
            2. Element-wise multiply filter values with pixel values underneath
            3. Sum all products → single output value
            4. Slide filter one pixel right, repeat
            5. Continue sliding across entire image
        -   **What it learns:** Each filter learns to detect a specific pattern
            -   Filter 1 might learn horizontal edges
            -   Filter 2 might learn vertical edges
            -   Filter 3 might learn circular shapes
        -   **Key insight:** Same filter scans entire image (translation invariance!)
    
    -   **Channels and Feature Maps:**
        -   Input: Grayscale = 1 channel, RGB = 3 channels
        -   After first conv layer with 32 filters → 32 feature maps (32 channels)
        -   Each channel is one filter's response across the whole image
        -   Second conv layer takes 32 input channels, outputs 64 channels (64 filters)
    
    -   **Max-Pooling Operation:**
        -   **What it is:** Downsampling by taking maximum value in each 2×2 grid
        -   **Why we do it:**
            1. **Build spatial hierarchy:** After pooling, each filter "sees" a larger region
            2. **Efficiency:** Reduces size by 75% (quarters each dimension)
            3. **Robustness:** Small shifts don't change max value
        -   **How it works:**
            -   Divide image into non-overlapping 2×2 grids
            -   Take max value from each grid
            -   28×28 → 14×14 (first pool) → 7×7 (second pool)
        -   **Alternative:** Average pooling (less common, max usually better)
    
    -   **Padding:**
        -   **Problem:** Convolution shrinks image (28×28 with 3×3 filter → 26×26)
        -   **Solution:** Add border of zeros around image
        -   `padding=1` with 3×3 kernel preserves size: 28×28 → 28×28
        -   Keeps spatial dimensions manageable

-   **Teaching Tips:**
    -   **Live visualization:** Use CNN Explainer website (https://poloclub.github.io/cnn-explainer/) to show filters in action
    -   **Draw on board:** 3×3 filter sliding over small 5×5 image grid, compute one convolution step
    -   **Show real learned filters:** Display early-layer filters from trained CNN (they look like edge detectors)
    -   **Address confusion:** "Filters aren't hand-designed. We just say 'create 32 filters' and backpropagation figures out what patterns to detect"
    -   **Shape tracking exercise:** Start with 28×28, walk through: Conv(3×3,padding=1) → 28×28, Pool(2×2) → 14×14
    -   **Channel intuition:** "Think of channels like color channels (R,G,B). Each channel is a different 'view' of the image"
    -   **Common misconception:** "Students often think filters are fixed (like edge detection from classical CV). Emphasize they're learned!"
    -   **Preview lab:** "You'll implement this architecture and watch it learn to see"

---

## 3. **Lab: Building a CNN from Scratch in PyTorch**
**(Time: ~50 minutes, includes 15 min intro + 35+ min hands-on)**

-   **Purpose:** Students implement a complete CNN for FashionMNIST, focusing on the critical transition from 2D feature maps to 1D dense layers, and understanding tensor shape transformations.

-   **Lab Overview:**
    -   **Dataset:** FashionMNIST (10 clothing categories: T-shirts, trousers, dresses, etc.)
    -   **Why FashionMNIST?** More challenging than MNIST digits, more realistic, same 28×28 format
    -   **Architecture:** Conv(32) → ReLU → Pool → Conv(64) → ReLU → Pool → Flatten → Dense(128) → Dense(10)
    -   **Goal:** Achieve 90%+ accuracy (baseline FNN ~85%)
    -   **Key learning:** The flatten operation and shape calculations

-   **Step-by-Step Implementation Guide:**

    **Step 1: Setup & Data (10 minutes)**
    -   Use `torchvision.datasets.FashionMNIST`
    -   Transform: `transforms.ToTensor()` (normalizes to [0,1])
    -   Create train and test DataLoaders (batch_size=64)
    -   Visualize samples: Show what clothing categories look like
    
    **Step 2: CNN Architecture Design (15 minutes)**
    -   **Layer 1 (First Convolutional Block):**
        -   `nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)`
            -   Input: 1 channel (grayscale), Output: 32 feature maps
            -   3×3 kernel with padding=1 preserves spatial size
        -   `nn.ReLU()`: Non-linearity
        -   `nn.MaxPool2d(kernel_size=2, stride=2)`: Downsamples 28×28 → 14×14
        -   **Shape checkpoint:** (batch, 1, 28, 28) → (batch, 32, 14, 14)
    
    -   **Layer 2 (Second Convolutional Block):**
        -   `nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)`
            -   Must take 32 input channels (output of layer 1)
            -   Outputs 64 feature maps
        -   `nn.ReLU()`
        -   `nn.MaxPool2d(2)`: Downsamples 14×14 → 7×7
        -   **Shape checkpoint:** (batch, 32, 14, 14) → (batch, 64, 7, 7)
    
    -   **The Critical Flatten Step:**
        -   **Problem:** Conv layers output 4D tensors (batch, channels, height, width)
        -   **Need:** Linear layers expect 2D tensors (batch, features)
        -   **Solution:** Flatten spatial dimensions: (batch, 64, 7, 7) → (batch, 64×7×7) = (batch, 3136)
        -   **Calculation:** 64 channels × 7 pixels × 7 pixels = 3136 features
        -   Use `x.view(x.size(0), -1)` or `torch.flatten(x, start_dim=1)`
    
    -   **Fully Connected Layers:**
        -   `nn.Linear(3136, 128)`: First dense layer
        -   `nn.ReLU()`
        -   `nn.Linear(128, 10)`: Output layer (10 classes)

    **Step 3: Forward Pass with Shape Debugging (10 minutes)**
    -   **Critical practice:** Print tensor shapes at each step
    -   Recommend: `print(f"After conv1: {x.shape}")` between layers
    -   Verify shape calculations match expectations
    -   Common error: Wrong flatten size causes dimension mismatch
    
    **Step 4: Training & Evaluation (15 minutes)**
    -   Loss: `nn.CrossEntropyLoss()`
    -   Optimizer: `Adam(lr=0.001)`
    -   Train for 5 epochs (enough to see CNN power)
    -   Compare with FNN baseline (~85% accuracy)
    -   CNN should reach 90-92% accuracy

-   **Common Pitfalls to Address:**
    -   **Forgetting to flatten:** "RuntimeError: mat1 and mat2 shapes cannot be multiplied"
        -   Solution: Add flatten operation before first Linear layer
    -   **Wrong flatten size:** "size mismatch, expected 3136 but got X"
        -   Solution: Recalculate: channels × height × width after pooling
    -   **Channel mismatch:** "Expected 32 channels but got 1"
        -   Solution: Second conv layer `in_channels` must match first layer `out_channels`
    -   **Not using padding:** Image shrinks too much, flatten size wrong
        -   Solution: Add `padding=1` to preserve dimensions
    -   **Forgetting ReLU:** Model trains but slowly, poor performance
        -   Solution: Add ReLU after each Conv and Linear layer

-   **Teaching Tips:**
    -   **Start with shape tracking:** Before any coding, walk through shape transformations on board
    -   **Checkpoint questions:** "After first pooling, what's the spatial size? (14×14)"
    -   **Live debugging demo:** Intentionally forget flatten, show error, fix it together
    -   **Comparison moment:** Train both FNN and CNN, show side-by-side accuracy (CNN wins)
    -   **Visualization:** Plot sample predictions, show which classes CNN gets right/wrong
    -   **Extension questions:** "What if we used 3×3 pooling? 1×1 convolutions? Why are those less common?"
    -   **Real-world connection:** "This same architecture (with more layers) is used in medical image analysis, satellite imagery, autonomous vehicles"

---

## 4. **Deep Dive: Recurrent Neural Networks (RNNs)**
**(Time: ~25 minutes)**

-   **Purpose:** Introduce sequential architectures as contrast to spatial CNNs, explain the vanishing gradient problem, and preview advanced solutions (LSTM/GRU) without deep implementation (Unit 3 will cover in detail).

-   **Talking Points:**
    -   **What is Time Series Data?**
        -   Sequences where order matters: stock prices, speech, text, sensor data
        -   Example: [115.2, 116.1, 117.9, 116.6, 117.2, ?] - predict next stock price
        -   **Why FNNs fail:** They treat each element independently, no concept of sequence
        -   **Why CNNs fail:** They look for spatial patterns, not temporal dependencies
    
    -   **RNN Intuition:**
        -   Process sequences step-by-step, maintaining "memory"
        -   At each timestep: combine current input with previous state
        -   Simplified loop: `state_t = f(input_t, state_t-1)`
        -   **Key idea:** Output becomes next input's state (carries information forward)
    
    -   **Simple RNN Architecture:**
        -   Hidden state h_t acts as short-term memory
        -   Formula: h_t = tanh(W_h × h_{t-1} + W_x × x_t)
        -   **Problem:** Vanishing gradients in long sequences
        -   Gradients shrink exponentially as they propagate backwards through time
        -   Can't learn long-term dependencies (can't remember info from 100 steps ago)
    
    -   **LSTM (Long Short-Term Memory):**
        -   Designed specifically to solve vanishing gradient problem
        -   **Key innovation:** Cell state C_t (separate from hidden state)
        -   Cell state is a "highway" for information to flow unchanged
        -   **Three gates control information flow:**
            1. **Forget gate:** What to remove from cell state
            2. **Input gate:** What new information to add
            3. **Output gate:** What to output from cell state
        -   Gates learn when to remember and when to forget
        -   Can learn dependencies over hundreds of timesteps
    
    -   **GRU (Gated Recurrent Unit):**
        -   Simplified LSTM (fewer parameters, faster training)
        -   Merges cell state and hidden state into one
        -   **Two gates instead of three:**
            1. **Reset gate:** How much past to forget
            2. **Update gate:** Balance between old and new state
        -   Often comparable performance to LSTM with less computation
    
    -   **Comparison Table:**
        | Feature | RNN | LSTM | GRU |
        |---------|-----|------|-----|
        | Complexity | Low | High | Medium |
        | Memory | Short-term only | Long-term | Long-term |
        | Training Speed | Fast | Slow | Faster than LSTM |
        | Best for | Simple patterns | Complex sequences, large data | Smaller datasets |
        | PyTorch | `nn.RNN` | `nn.LSTM` | `nn.GRU` |
    
    -   **When to use which:**
        -   Start with LSTM (most stable, standard choice)
        -   Try GRU if speed matters or data is limited
        -   Avoid simple RNN (vanishing gradients make training hard)

-   **Teaching Tips:**
    -   **Unrolling visualization:** Draw RNN unrolled through time (show same cell repeated)
    -   **Analogy for memory:** "RNN is like goldfish (forgets quickly), LSTM is like elephant (remembers long-term)"
    -   **Don't go too deep on math:** Focus on intuition, not equations
    -   **Preview Unit 3:** "We'll implement LSTM for text classification in Unit 3. Today, just understand the concept"
    -   **Contrast with CNN:** "CNNs look for spatial patterns (what's nearby in space), RNNs look for temporal patterns (what came before in time)"
    -   **Vanishing gradient intuition:** "Imagine whispering a message through 100 people—by the end it's garbled. Same problem with gradients"
    -   **Modern note:** "Transformers are replacing RNNs for many tasks, but RNNs still useful for streaming data and resource-constrained applications"

---

## 5. **The Rise of Transformers**
**(Time: ~5 minutes in wrap-up)**

-   **Purpose:** Brief preview of the next evolution in deep learning architectures.

-   **Talking Points:**
    -   **Limitation of RNNs:** Sequential processing (can't parallelize)
    -   **Transformer innovation:** Self-attention mechanism
        -   Processes entire sequence in parallel (much faster)
        -   Directly models relationships between all positions
    -   **Impact:** Revolutionized NLP (GPT, BERT, T5)
    -   **Beyond NLP:** Vision Transformers (ViTs) for images
    -   **Note:** Unit 3 will cover Transformers in depth

-   **Teaching Tips:**
    -   Keep this brief (5 min max)
    -   Emphasize: "Transformers are why ChatGPT exists"
    -   "We'll cover these deeply in Unit 3 when we do LLMs"

---

## 6. **Wrap-Up and Reflection**
**(Time: ~10 minutes)**

-   **Key Takeaways:**

    -   Different neural network architectures are optimized for different data types: Feed-forward networks for tabular data, CNNs for spatial data like images, and RNNs/LSTMs for sequential data like time series or text, with each architecture exploiting the specific structure of its target domain.
    -   CNNs leverage two fundamental principles of computer vision: translation invariance (patterns are recognized regardless of position through sliding filters) and spatial hierarchy (complex objects are built from simpler parts through progressive layers), making them dramatically more efficient than fully-connected networks for image tasks.
    -   The most critical debugging skill in CNNs is tensor shape tracking: understanding how dimensions transform through Conv2d (preserves or reduces spatial size), MaxPool2d (quarters size), and the essential flatten operation (converts 4D tensors to 2D for fully-connected layers), with the flattened size calculated as channels × height × width.

-   **Reflection Questions for Students:**
    1.  "Why did we need 64 output channels in our second convolutional layer? What does increasing channels allow the network to learn?"
        -   Answer: More channels = more filters = ability to detect more diverse patterns. 64 filters can learn 64 different features.
    
    2.  "If you wanted to use our FashionMNIST CNN on color images (CIFAR-10), which single parameter in the first layer must change?"
        -   Answer: `in_channels=1` → `in_channels=3` (for RGB)
    
    3.  "Why would a standard RNN struggle to classify the sentiment of a 500-word movie review?"
        -   Answer: Vanishing gradients—can't remember information from beginning of review by the time it reaches the end. LSTM solves this.

-   **Next Steps:** In Unit 3, you'll apply RNNs and Transformers to text data, building on today's architectural understanding. You now have the complete toolkit: FNNs for structured data, CNNs for images, and conceptual understanding of RNNs for sequences.

---

## **Additional Instructor Notes**

### Pre-Lab Checklist:

Students should:
- [ ] Completed Lab 2.3 (comfortable with PyTorch training loops)
- [ ] Understand tensor shapes and basic PyTorch operations
- [ ] Know how to use DataLoaders
- [ ] Comfortable with nn.Module pattern

### Important Reminders:

- **Shape debugging is essential:** Encourage `print(x.shape)` after every layer initially
- **Flatten calculation:** Most common error - emphasize the arithmetic (64 × 7 × 7)
- **Channel matching:** Output channels of one layer = input channels of next
- **Padding importance:** Without padding, spatial dimensions shrink too much

### Demo Ideas:

1. **Filter visualization:** Show what learned filters look like from trained CNN
2. **Feature map visualization:** Display intermediate layer outputs (show edge detection, shapes)
3. **Wrong flatten size:** Intentionally mess up to show the error message
4. **FNN vs CNN comparison:** Train both on FashionMNIST, compare accuracy and convergence

### Extension Topics:

- Batch normalization in CNNs
- Residual connections (ResNet)
- Depthwise separable convolutions
- 1×1 convolutions for channel reduction
- Global average pooling vs flatten
- Data augmentation for computer vision

### Troubleshooting Guide:

| Problem | Cause | Solution |
|---------|-------|----------|
| "mat1 and mat2 shapes..." | Missing flatten | Add `x.view(x.size(0), -1)` before Linear |
| "size mismatch, expected 3136" | Wrong flatten calculation | Recalculate: channels × H × W |
| "Expected 32 channels got 1" | Channel mismatch | Fix `in_channels` of second conv |
| Model trains but accuracy stuck | Forgot ReLU | Add ReLU after conv/linear layers |
| Memory error | Batch size too large | Reduce batch_size to 32 or 16 |

---

## **Session Resources**

### Must-See:
- [CNN Explainer (Interactive)](https://poloclub.github.io/cnn-explainer/) - Best CNN visualization tool
- [PyTorch CNN Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [CS231n: CNNs for Visual Recognition](http://cs231n.stanford.edu/)

### RNN Resources:
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [The Unreasonable Effectiveness of RNNs](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- [PyTorch LSTM Documentation](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html)

### Additional:
- [Deep Learning Book - Chapter 9 (CNNs)](https://www.deeplearningbook.org/contents/convnets.html)
- [FashionMNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)

This comprehensive session transforms students from understanding basic neural networks to grasping the architectural principles that power modern computer vision and sequence modeling systems.
