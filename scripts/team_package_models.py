"""Model-specific facts for the six team packages (used by scripts/build_team_packages.py).

Every number here is either a property of the architecture (from the original papers / timm) or was
measured by the project's own code (parameter counts: models.count_params with the 10-class head,
checked on 2026-12-11). No training result appears here: results exist only in executed notebooks.
"""

MODELS = {
    "resnet50": dict(
        member="Ali", folder="Ali_ResNet50", display="ResNet50", study_note="ali_resnet50_integration.md",
        other_roles="Team Leader and Integration (repository, README, results scripts, FastAPI bonus)",
        timm="resnet50", tag="tv_in1k", batch=64, layer="layer4", layer_shape="7×7×2048",
        params="23,528,522", fe_params="20,490 (2048 × 10 weights + 10 biases)", feat_dim=2048,
        paper="He, Zhang, Ren & Sun (2015), *Deep Residual Learning for Image Recognition* (CVPR 2016)",
        head="global average pooling → `fc` (2048 → 1000 on ImageNet, replaced by 2048 → 10)",
        summary="a 50-layer convolutional network built from residual (skip-connection) bottleneck blocks",
        how="""
ResNet50 is a deep convolutional neural network (CNN). An image passes through a 7×7 convolution
"stem" with max-pooling, then through **four stages** of *bottleneck residual blocks* (3, 4, 6 and 3
blocks; 16 blocks × 3 convolutions + stem + classifier ≈ 50 weighted layers). Each stage halves the
spatial size and increases the number of channels, so the 224×224 input ends as a 7×7×2048 feature map.
Global average pooling turns that map into one 2048-number vector, and a fully connected layer turns
the vector into one score per class.

**The key idea: the residual (skip) connection.** Each block computes y = F(x) + x: the block's
convolutions learn only a *correction* F(x) that is added to the unchanged input x. Before ResNet,
simply stacking more layers made networks train *worse* (the "degradation problem"), because the
gradient signal had to pass through every layer. The identity path gives the gradient a short-cut to
early layers, so very deep networks become trainable.

**The bottleneck block:** 1×1 convolution (reduces channels, e.g. 256 → 64) → 3×3 convolution (the
spatial work, on few channels, so it is cheap) → 1×1 convolution (expands back, 64 → 256), each followed
by BatchNorm, ReLU after the first two and after the addition. When the shape changes (new stage) the
short-cut uses a 1×1 convolution with stride 2 ("projection short-cut").""",
        components=[
            "**Stem:** 7×7 convolution, stride 2 (224 → 112) + 3×3 max-pooling (112 → 56).",
            "**Bottleneck residual blocks** (1×1 → 3×3 → 1×1) with **identity / projection short-cuts**.",
            "**Four stages** `layer1`–`layer4` with 256, 512, 1024, 2048 output channels.",
            "**Batch normalisation** after every convolution (has running mean/variance statistics).",
            "**Global average pooling** + fully connected classifier `fc`.",
        ],
        advantages=[
            "The standard, well-studied transfer-learning backbone; behaviour is predictable.",
            "Residual connections make fine-tuning stable even when all 50 layers are unfrozen.",
            "Mid-sized (≈23.5 M parameters with our head): a fair middle point between the mobile models and VGG16.",
            "Good GPU throughput: dense, regular convolutions run efficiently on a T4.",
        ],
        limitations=[
            "Much larger and slower on a CPU than MobileNetV2 / EfficientNetB0 for similar ImageNet accuracy.",
            "BatchNorm statistics depend on batch size; very small batches would make them noisy.",
            "Older design than ConvNeXt (no large kernels, no LayerNorm, ReLU instead of GELU).",
        ],
        relevance="""
Waste classes differ in **texture and material** (corrugated cardboard, crumpled paper, shiny metal,
transparent glass, woven clothes). ResNet50's deep hierarchy of features (edges → textures → parts →
objects) learned on 1.28 M ImageNet photos transfers well to such cues, and ImageNet already contains
bottles, cans, shoes and clothing. It is the "reference" model against which the newer and the smaller
architectures are compared in notebook 08.""",
        qa=[
            ("What problem do skip connections solve?",
             "The degradation problem: plain networks get *higher training error* when made deeper, because the gradient has to pass through every layer and the layers must learn identity mappings explicitly. With y = F(x) + x the identity is free (F can be ≈0) and the gradient flows back through the short-cut, so deep networks train well."),
            ("Why is it called a *bottleneck* block?",
             "The first 1×1 convolution shrinks the channels (e.g. 256 → 64), the 3×3 convolution works on the thin representation, and the last 1×1 convolution expands it again (64 → 256). Doing the expensive 3×3 work on few channels makes the 50-layer network affordable."),
            ("Which layer did you replace and how many parameters train in stage 1?",
             "`fc`, the final fully connected layer: 2048 → 1000 became 2048 → 10 (timm does this with `num_classes=10`). In stage 1 only that layer trains: 2048 × 10 + 10 = 20,490 parameters out of 23,528,522."),
            ("Why is BatchNorm kept in eval mode during feature extraction?",
             "In stage 1 the backbone is a fixed ImageNet feature extractor. If BatchNorm layers were in train mode their running mean/variance would drift towards our small dataset's statistics although the convolution weights are frozen, which changes the features. `set_train_mode` puts BN layers in eval mode, so the backbone is truly frozen."),
            ("Why Grad-CAM on `layer4`?",
             "It is the last convolutional stage (7×7×2048 for a 224 input): it has the most class-specific features while still keeping spatial positions, which Grad-CAM needs to draw a heat map."),
            ("What does the weight tag `tv_in1k` mean?",
             "The ImageNet-1k weights originally trained by torchvision. Pinning the tag in `config.yaml` makes the run reproducible: a different tag (another training recipe) would give a different starting point."),
            ("Why batch size 64?",
             "It fits comfortably in the T4's 15 GB with mixed precision for 224×224 inputs and keeps BatchNorm statistics stable. Batch size is the only setting that differs between the six models (because of GPU memory)."),
        ],
        compare=[
            ("ResNet50 vs VGG16?",
             "Both are CNNs with 3×3 convolutions, but VGG16 has no skip connections and no BatchNorm and ≈134 M parameters (most in its fully connected layers), while ResNet50 is deeper (50 layers), uses global average pooling instead of huge FC layers and has ≈23.5 M. Which is more accurate on our data is decided by the measured results in notebook 08, not assumed."),
            ("ResNet50 vs DenseNet121?",
             "ResNet *adds* the block input to its output (y = F(x) + x); DenseNet *concatenates* all previous feature maps of a block, which reuses features and needs far fewer parameters (≈7 M vs ≈23.5 M with our heads)."),
            ("ResNet50 vs ConvNeXt-Tiny?",
             "ConvNeXt starts from a ResNet and modernises it (patchify stem, 7×7 depthwise convolutions, LayerNorm, GELU, inverted bottleneck). They have a similar size (≈27.8 M vs ≈23.5 M parameters with our heads), so the pair shows what the newer design choices are worth on our data."),
        ],
    ),
    "densenet121": dict(
        member="Nour", folder="Nour_DenseNet121", display="DenseNet121", study_note="nour_densenet121_data.md",
        other_roles="Dataset Preparation and Augmentation (notebook 01 sections 1–5, `data/README.md`, Gradio bonus)",
        timm="densenet121", tag="tv_in1k", batch=48, layer="features.norm5", layer_shape="7×7×1024",
        params="6,964,106", fe_params="10,250 (1024 × 10 weights + 10 biases)", feat_dim=1024,
        paper="Huang, Liu, van der Maaten & Weinberger (2017), *Densely Connected Convolutional Networks* (CVPR 2017)",
        head="`features.norm5` → global average pooling → `classifier` (1024 → 1000, replaced by 1024 → 10)",
        summary="a 121-layer CNN in which every layer of a dense block receives the feature maps of all previous layers",
        how="""
DenseNet121 is a CNN made of a stem (7×7 convolution + max-pooling), **four dense blocks** (6, 12, 24
and 16 layers) and **transition layers** between them, followed by a final BatchNorm (`norm5`), global
average pooling and the classifier.

**The key idea: dense connectivity.** Inside a dense block, layer ℓ receives the **concatenation** of the
outputs of *all* previous layers of that block: x_ℓ = H_ℓ([x_0, x_1, …, x_{ℓ-1}]). Each layer adds only
k = 32 new feature maps (the *growth rate*), so the "collective knowledge" grows slowly but every layer can
reuse every earlier feature directly. This gives strong gradient flow (every layer has a short path to the
loss) and very few parameters.

**Each dense layer** = BN → ReLU → 1×1 convolution (bottleneck to 4k channels) → BN → ReLU → 3×3
convolution (k new maps). **Transition layers** = BN → 1×1 convolution (halves the channels:
compression 0.5) → 2×2 average pooling (halves the spatial size), so the concatenations do not grow
without limit.""",
        components=[
            "**Dense blocks** with concatenation-based connectivity (growth rate k = 32).",
            "**Bottleneck dense layers** (1×1 then 3×3 convolution), pre-activation order BN → ReLU → conv.",
            "**Transition layers** (1×1 conv with compression + 2×2 average pooling).",
            "**Final BatchNorm `norm5`**, global average pooling, linear `classifier`.",
        ],
        advantages=[
            "Very parameter-efficient: ≈7.0 M parameters with our head for 121 layers (feature reuse).",
            "Known to work well on smaller datasets (we have ≈8.6 k training images).",
            "Short gradient paths: every layer is close to the loss, which helps training.",
        ],
        limitations=[
            "Memory-hungry during training: the concatenated feature maps must be kept, so the batch size is smaller (48).",
            "Many small layers: slower per image on a GPU than its parameter count suggests.",
            "The 1024-dimensional final feature is smaller than ResNet50's 2048.",
        ],
        relevance="""
Waste photos mix low-level cues (texture of paper or fabric, transparency of glass) with high-level
shape (bottle, shoe, battery). Dense connectivity lets the classifier use features from many depths at
once, and the model's efficiency on small datasets fits our ≈8.6 k training images. It also tests whether a
small model (≈7 M parameters) can match the larger ResNet50 and ConvNeXt-Tiny.""",
        qa=[
            ("What is the difference between DenseNet's and ResNet's connections?",
             "ResNet *adds* the input to the block output (y = F(x) + x); DenseNet *concatenates* the outputs of all previous layers in a block, so later layers see every earlier feature map unchanged."),
            ("What is the growth rate?",
             "The number of new feature maps each dense layer adds: k = 32 in DenseNet121. A small k keeps the network thin, because the concatenation already gives each layer access to everything before it."),
            ("Why are transition layers needed?",
             "Concatenation makes the channel count grow inside a block, and dense blocks need equal spatial sizes. Transition layers compress the channels (1×1 conv, factor 0.5) and halve the spatial size (2×2 average pooling) between blocks."),
            ("Why is your batch size 48 and not 64?",
             "Dense blocks keep many intermediate maps for the concatenations, so DenseNet uses more GPU memory per image than its parameter count suggests. 48 fits safely on the T4 with mixed precision."),
            ("Which layer did you replace, and how many parameters train in stage 1?",
             "`classifier`: 1024 → 1000 became 1024 → 10. Stage 1 trains 1024 × 10 + 10 = 10,250 parameters out of 6,964,106."),
            ("Why Grad-CAM on `features.norm5`?",
             "It is the final batch-normalised feature map of the last dense block (7×7×1024), the last layer that still has spatial positions before global pooling."),
            ("What does feature reuse mean in practice?",
             "An edge or texture detector computed early in a block does not have to be re-learned later: later layers read it directly from the concatenated input. That is why DenseNet needs fewer filters per layer."),
        ],
        compare=[
            ("DenseNet121 vs ResNet50?",
             "Similar depth class, but DenseNet121 has ≈7.0 M parameters vs ≈23.5 M (with our heads) because of feature reuse; it uses more memory during training. The accuracy comparison comes from notebook 08's measured results."),
            ("DenseNet121 vs MobileNetV2 / EfficientNetB0?",
             "All are small, but they save parameters differently: DenseNet through feature reuse with normal convolutions; MobileNetV2/EfficientNetB0 through depthwise-separable convolutions, which also make them much cheaper in computation."),
            ("DenseNet121 vs VGG16?",
             "VGG16 is a plain stack (no shortcuts) with ≈134 M parameters; DenseNet121 is ≈19× smaller and every layer connects to all previous ones within a block."),
        ],
    ),
    "convnext_tiny": dict(
        member="Yehia", folder="Yehia_ConvNeXt_Tiny", display="ConvNeXt-Tiny", study_note="yehia_convnext_tiny_pipeline.md",
        other_roles="Training Pipeline and Reproducibility (`src/waste_cls/train.py`, `utils.py`, resume tests, ONNX/INT8 bonus)",
        timm="convnext_tiny", tag="fb_in1k", batch=64, layer="stages.3", layer_shape="7×7×768",
        params="27,827,818", fe_params="7,690 (768 × 10 weights + 10 biases)", feat_dim=768,
        paper="Liu, Mao, Wu, Feichtenhofer, Darrell & Xie (2022), *A ConvNet for the 2020s* (CVPR 2022)",
        head="global average pooling → LayerNorm → `head.fc` (768 → 1000, replaced by 768 → 10)",
        summary="a modern pure CNN that redesigns ResNet with ideas borrowed from Vision Transformers",
        how="""
ConvNeXt-Tiny is a **pure convolutional network** whose authors started from a ResNet50 and changed it
step by step towards the design of Vision Transformers (Swin), keeping only changes that improved
ImageNet accuracy.

1. **Patchify stem:** a 4×4 convolution with stride 4 cuts the image into non-overlapping 4×4 patches
   (224 → 56), like the patch embedding of a transformer.
2. **Stage ratio 3-3-9-3** (blocks per stage) with 96, 192, 384, 768 channels; separate down-sampling
   layers (LayerNorm + 2×2 convolution, stride 2) between stages.
3. **ConvNeXt block:** 7×7 **depthwise** convolution (one large filter per channel: big receptive field,
   cheap) → LayerNorm → 1×1 convolution expanding the channels ×4 → **GELU** → 1×1 convolution back
   (an **inverted bottleneck**, like the MLP of a transformer) → *layer scale* → added to the input
   (residual connection). *Stochastic depth* randomly drops blocks during ImageNet training.
4. **Fewer, different normalisation/activation layers:** one LayerNorm and one GELU per block instead of
   BatchNorm/ReLU after every convolution.

The final 7×7×768 map is globally averaged, normalised (LayerNorm) and classified by `head.fc`.""",
        components=[
            "**Patchify stem** (4×4 conv, stride 4) and separate down-sampling layers.",
            "**7×7 depthwise convolutions** (large receptive field at low cost).",
            "**Inverted bottleneck** (1×1 expand ×4 → GELU → 1×1 project) with residual connection and layer scale.",
            "**LayerNorm** instead of BatchNorm (no running statistics), **GELU** instead of ReLU.",
            "Head: global pooling → LayerNorm → `head.fc`.",
        ],
        advantages=[
            "The most modern architecture in the instructor's pool; strong ImageNet accuracy among the six.",
            "Large 7×7 kernels capture more context per layer (useful when backgrounds are cluttered).",
            "LayerNorm does not depend on batch statistics, so behaviour does not change with batch size.",
        ],
        limitations=[
            "Largest model after VGG16 (≈27.8 M parameters with our head); slower on a CPU than the mobile models.",
            "Smallest final feature (768) of the six, so stage 1 has only 7,690 trainable parameters.",
            "Its ImageNet recipe used heavy augmentation and long training; our budget (5 + 10 epochs) is short.",
        ],
        relevance="""
Waste images often have cluttered or varied backgrounds (tables, hands, floors). ConvNeXt's large
depthwise kernels and transformer-inspired design give each layer more context, which can help separate
visually similar materials (plastic vs glass bottles, paper vs cardboard). Including it tests whether
the newer design choices actually pay off on our data compared with the classic ResNet50.""",
        qa=[
            ("What does 'patchify stem' mean?",
             "The first layer is a 4×4 convolution with stride 4: it splits the image into non-overlapping 4×4 patches and embeds each patch, exactly like a Vision Transformer's patch embedding, instead of ResNet's 7×7 stride-2 convolution plus max-pooling."),
            ("Why 7×7 depthwise convolutions?",
             "Depthwise means one filter per channel, so even a large 7×7 kernel is cheap. The large kernel gives every block a wide receptive field, similar to the local attention windows of Swin Transformers."),
            ("What is an inverted bottleneck here?",
             "After the depthwise convolution the 1×1 layer *expands* the channels ×4 and the next 1×1 layer projects them back. It is wide in the middle (the opposite of ResNet's bottleneck), like the MLP inside a transformer block."),
            ("ConvNeXt has no BatchNorm. What does freezing BatchNorm in stage 1 do for it?",
             "Nothing: it uses LayerNorm, which normalises each sample by its own statistics and has no running mean/variance. Freezing the weights is enough to make the backbone a fixed feature extractor. The shared `set_train_mode` code is still safe because it only changes BatchNorm layers."),
            ("Which layer did you replace and how many parameters train in stage 1?",
             "`head.fc`: 768 → 1000 became 768 → 10. Stage 1 trains 768 × 10 + 10 = 7,690 parameters out of 27,827,818: the fewest of the six models."),
            ("Why Grad-CAM on `stages.3`?",
             "It is the output of the last stage (7×7×768), the deepest map that still keeps spatial positions."),
            ("Is ConvNeXt a transformer?",
             "No. It contains no self-attention: it is a pure CNN that borrows transformer *design choices* (patchify stem, LayerNorm, GELU, inverted bottleneck, large kernels)."),
        ],
        compare=[
            ("ConvNeXt-Tiny vs ResNet50?",
             "ConvNeXt is a modernised ResNet of similar size (≈27.8 M vs ≈23.5 M parameters with our heads). The differences are the stem, depthwise 7×7 kernels, inverted bottlenecks, LayerNorm and GELU. Whether that helps on waste images is answered by the measured comparison in notebook 08."),
            ("ConvNeXt-Tiny vs EfficientNetB0 / MobileNetV2?",
             "All use depthwise convolutions, but the mobile models are 6–12× smaller and designed for low computation; ConvNeXt spends far more computation for (usually) higher accuracy."),
            ("ConvNeXt-Tiny vs VGG16?",
             "Both are 'plain-looking' CNNs to describe, but VGG16 (2014) has no normalisation, no shortcuts and huge fully connected layers (≈134 M parameters); ConvNeXt (2022) has residual blocks, LayerNorm and global pooling with ≈27.8 M."),
        ],
    ),
    "efficientnetb0": dict(
        member="Youssef Farag", folder="Youssef_Farag_EfficientNetB0", display="EfficientNetB0",
        study_note="youssef_farag_efficientnetb0_cnn.md",
        other_roles="Custom CNN baseline (notebook 01 §9), cross-model error analysis, real-time webcam bonus",
        timm="efficientnet_b0", tag="ra_in1k", batch=96, layer="bn2", layer_shape="7×7×1280",
        params="4,020,358", fe_params="12,810 (1280 × 10 weights + 10 biases)", feat_dim=1280,
        paper="Tan & Le (2019), *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (ICML 2019)",
        head="`conv_head` (1×1 conv to 1280) + `bn2` → global average pooling → `classifier` (1280 → 1000, replaced by 1280 → 10)",
        summary="a small CNN found by neural architecture search, built from MBConv blocks with squeeze-and-excitation",
        how="""
EfficientNet-B0 is the **base network** of the EfficientNet family. Its layout was found by **neural
architecture search** that optimised accuracy and computation together. It is a stack of **MBConv**
blocks in seven stages, followed by a 1×1 convolution to 1280 channels (`conv_head` + `bn2`), global
average pooling and the classifier.

**MBConv block** (from MobileNetV2, improved): 1×1 convolution *expands* the channels (×6) → **depthwise**
3×3 or 5×5 convolution → **squeeze-and-excitation (SE)** → 1×1 *linear* projection back to a thin
bottleneck → residual connection when the shapes match. Activation: **SiLU (swish)**, x·sigmoid(x).

**Squeeze-and-excitation** = channel attention: global average pooling "squeezes" each channel to one
number, a tiny two-layer network turns these numbers into per-channel weights between 0 and 1, and the
feature maps are multiplied by them ("excitation"), so useful channels are emphasised.

**Compound scaling** (the paper's main idea): to build B1…B7, depth, width and input resolution are scaled
*together* by fixed ratios instead of only one of them; B0 is the starting point (224×224 input).""",
        components=[
            "**MBConv blocks** (inverted residual: expand → depthwise → project) with skip connections.",
            "**Squeeze-and-excitation** channel attention in every block.",
            "**SiLU / swish** activation.",
            "**Compound scaling** (defines the family; B0 is the base).",
            "Head: `conv_head` (1×1 to 1280) + `bn2` → pooling → `classifier`.",
        ],
        advantages=[
            "Excellent accuracy per computation and per parameter (≈4.0 M parameters with our head).",
            "Fast on a CPU, so a realistic choice for the laptop apps (API, webcam).",
            "SE attention lets the network emphasise the channels relevant to each image.",
        ],
        limitations=[
            "Depthwise convolutions and SE layers are less GPU-efficient per FLOP than dense convolutions, so GPU speed is lower than the FLOP count suggests.",
            "Small capacity: may underfit harder distinctions compared with the larger models.",
            "Its ImageNet weights (`ra_in1k`) came from a long, heavily augmented training recipe that we do not reproduce.",
        ],
        relevance="""
A waste-sorting system would often run on cheap hardware (a camera next to a bin or a conveyor), so
accuracy per millisecond matters as much as accuracy. EfficientNetB0 is the model designed exactly for
that trade-off, and SE attention can focus on material cues (shine, transparency, texture) that separate
the classes.""",
        qa=[
            ("What is compound scaling?",
             "Scaling network depth, width (channels) and input resolution together with fixed ratios (found by a small grid search) instead of enlarging only one dimension. B0 is the base; B1–B7 are scaled-up versions. We use B0 at 224×224."),
            ("What is an MBConv block?",
             "MobileNetV2's inverted residual block: 1×1 expansion → depthwise convolution → 1×1 linear projection, with a skip connection, plus a squeeze-and-excitation module and the SiLU activation."),
            ("Explain squeeze-and-excitation in one sentence.",
             "Global average pooling summarises each channel, a small two-layer network turns these summaries into per-channel weights in (0,1), and the channels are re-scaled by them: a cheap form of channel attention."),
            ("Why SiLU (swish) instead of ReLU?",
             "SiLU(x) = x·sigmoid(x) is smooth and lets small negative values pass, which the architecture search found to train slightly better than ReLU."),
            ("Which layer did you replace and how many parameters train in stage 1?",
             "`classifier`: 1280 → 1000 became 1280 → 10. Stage 1 trains 1280 × 10 + 10 = 12,810 parameters out of 4,020,358."),
            ("Why is the batch size 96?",
             "The model is small, so a larger batch fits on the T4 and uses the GPU better; batch size is the only setting that differs between models, because of memory."),
            ("Why Grad-CAM on `bn2`?",
             "It is the output of the final 1×1 convolution + BatchNorm (7×7×1280), the last spatial feature map before global pooling."),
        ],
        compare=[
            ("EfficientNetB0 vs MobileNetV2?",
             "EfficientNetB0's MBConv is MobileNetV2's inverted residual plus squeeze-and-excitation and SiLU, with a searched layout. It has ≈4.0 M vs ≈2.2 M parameters (with our heads). The measured accuracy and latency difference is in notebook 08."),
            ("EfficientNetB0 vs ResNet50?",
             "≈6× fewer parameters (≈4.0 M vs ≈23.5 M with our heads) and far less computation. The question for the discussion is how much accuracy (if any) is lost for that saving, from the measured results."),
            ("EfficientNetB0 vs the custom CNN baseline?",
             "Both are small, but EfficientNetB0 starts from ImageNet weights (transfer learning) while the custom CNN learns from scratch on ≈8.6 k images; the gap shows the value of pre-training."),
        ],
    ),
    "vgg16": dict(
        member="Youssef Amr", folder="Youssef_Amr_VGG16", display="VGG16", study_note="youssef_amr_vgg16_mlp.md",
        other_roles="MLP baseline (notebook 01 §8), evaluation metrics code (`evaluate.py`), comparison notebook 08 (with Ali)",
        timm="vgg16", tag="tv_in1k", batch=32, layer="features.29", layer_shape="14×14×512",
        params="134,301,514", fe_params="40,970 (4096 × 10 weights + 10 biases)", feat_dim=4096,
        paper="Simonyan & Zisserman (2014), *Very Deep Convolutional Networks for Large-Scale Image Recognition* (ICLR 2015)",
        head="`pre_logits` (the two 4096-unit layers fc6/fc7, implemented as convolutions in timm) → `head.fc` (4096 → 1000, replaced by 4096 → 10)",
        summary="a classic plain CNN: 13 convolutional layers with 3×3 kernels and 3 fully connected layers",
        how="""
VGG16 is the classic "very deep" CNN from 2014. It has **16 weight layers**: 13 convolutional layers in
**five blocks** (2, 2, 3, 3, 3 convolutions with 64, 128, 256, 512, 512 channels), each block ending with
2×2 max-pooling, then **three fully connected layers** (4096, 4096, 1000).

**The key idea: only small 3×3 kernels.** Two stacked 3×3 convolutions see a 5×5 region and three see 7×7,
but with fewer parameters than one large kernel and with an extra ReLU between them (more non-linearity).
All convolutions use stride 1 and padding 1, so only the pooling layers shrink the image
(224 → 112 → 56 → 28 → 14 → 7).

There are **no skip connections and no BatchNorm** (the original VGG16). Most of the ≈138 M parameters
sit in the first fully connected layer: 7×7×512 inputs × 4096 outputs ≈ 103 M weights. In timm the two
4096-unit layers are called `pre_logits` (implemented as convolutions) and the classifier is `head.fc`.""",
        components=[
            "**13 convolutional layers** with 3×3 kernels, stride 1, padding 1, ReLU.",
            "**5 max-pooling layers** (2×2, stride 2).",
            "**Fully connected layers** fc6/fc7 (4096 units, dropout) = `pre_logits` in timm.",
            "**Classifier** `head.fc` (4096 → 10 for us). No BatchNorm, no skip connections.",
        ],
        advantages=[
            "Very simple, uniform architecture: easy to understand and explain.",
            "Its convolutional features are a classic, well-tested transfer-learning baseline.",
            "The largest feature vector of the six (4096) going into the new classifier.",
        ],
        limitations=[
            "By far the largest model: ≈134 M parameters with our head, a ≈0.5 GB weight file.",
            "Slowest inference and most memory (batch size 32; resume checkpoints of ≈1.6 GB during fine-tuning).",
            "No BatchNorm or skip connections: harder to optimise; fine-tuning needs a small learning rate.",
        ],
        relevance="""
VGG16 is the historic reference for transfer learning in image classification and appears in many
waste-classification papers. In our comparison it shows clearly what model **size** costs (memory,
storage, latency) and whether that cost buys any accuracy over the much smaller modern models; for a
deployed waste sorter this trade-off is the practical question.""",
        qa=[
            ("Why does VGG16 use only 3×3 kernels?",
             "Stacked 3×3 convolutions cover the same receptive field as one larger kernel (two → 5×5, three → 7×7) with fewer parameters (e.g. 2·9C² vs 25C²) and with extra non-linearities in between."),
            ("Where are most of VGG16's parameters?",
             "In the first fully connected layer: 7×7×512 = 25,088 inputs × 4096 outputs ≈ 103 M weights, out of ≈138 M in total (≈134 M with our 10-class head)."),
            ("What exactly is frozen in your stage 1?",
             "Everything except the new 4096 → 10 classifier, including the pretrained 4096-unit layers (`pre_logits`). Only 40,970 parameters train, so 'feature extraction' means the same thing for all six models: only the new classifier learns."),
            ("Why is your batch size 32?",
             "VGG16 has the largest activations and parameter count; 32 images fit safely on the T4 with mixed precision during fine-tuning of all layers."),
            ("Why Grad-CAM on `features.29`?",
             "It is the ReLU after the last 3×3 convolution (14×14×512), the last layer before the final max-pooling that still has spatial positions; its 14×14 map gives a finer heat map than the 7×7 maps of the other models."),
            ("VGG16 has no BatchNorm. Does that matter for your training?",
             "Freezing BatchNorm statistics has no effect on it, and optimisation is more sensitive to the learning rate, which is why the fine-tuning learning rate is tuned on validation from the small grid 3e-5, 1e-4, 3e-4."),
            ("Why can VGG16's checkpoints be so large?",
             "A resume checkpoint stores the weights plus AdamW's two moment estimates for every trainable parameter: ≈134 M × 3 values × 4 bytes ≈ 1.6 GB during fine-tuning. It is deleted automatically when the stage ends."),
        ],
        compare=[
            ("VGG16 vs ResNet50?",
             "ResNet50 is deeper (50 layers) but ≈6× smaller (≈23.5 M parameters) thanks to bottleneck blocks and global average pooling instead of huge FC layers, and its skip connections make training easier. Which is more accurate on our data is shown by the measured results in notebook 08."),
            ("VGG16 vs MobileNetV2?",
             "The extremes of the comparison: ≈134 M vs ≈2.2 M parameters (with our heads). The discussion question is how much accuracy, if any, the 60× larger model buys, using the measured results."),
            ("VGG16 vs your MLP baseline?",
             "Both end in large fully connected layers, but VGG16 first extracts features with 13 convolutional layers pretrained on ImageNet; the MLP sees raw 64×64 pixels without convolution. The measured gap shows the value of convolution plus pre-training."),
        ],
    ),
    "mobilenetv2": dict(
        member="Areej", folder="Areej_MobileNetV2", display="MobileNetV2", study_note="areej_mobilenetv2_gradcam_opencv.md",
        other_roles="Grad-CAM (`src/waste_cls/explain.py`) and the OpenCV technique (CLAHE, notebook 01 §6)",
        timm="mobilenetv2_100", tag="ra_in1k", batch=128, layer="bn2", layer_shape="7×7×1280",
        params="2,236,682", fe_params="12,810 (1280 × 10 weights + 10 biases)", feat_dim=1280,
        paper="Sandler, Howard, Zhu, Zhmoginov & Chen (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks* (CVPR 2018)",
        head="`conv_head` (1×1 conv to 1280) + `bn2` → global average pooling → `classifier` (1280 → 1000, replaced by 1280 → 10)",
        summary="a lightweight CNN for phones and CPUs built from inverted residual blocks with depthwise convolutions",
        how="""
MobileNetV2 is designed for **mobile and CPU devices**. After a 3×3 convolution stem it stacks
**17 inverted residual blocks**, then a 1×1 convolution to 1280 channels (`conv_head` + `bn2`), global
average pooling and the classifier (`mobilenetv2_100` = width multiplier 1.0).

**Depthwise-separable convolution** (from MobileNetV1): a normal 3×3 convolution mixes space and channels
at once. MobileNet splits it into a **depthwise** 3×3 convolution (one filter per channel: spatial only)
and a **pointwise** 1×1 convolution (channel mixing only). For a 3×3 kernel this costs roughly
1/9 + 1/C_out of the normal convolution: about 8–9× cheaper.

**Inverted residual block:** 1×1 convolution *expands* the thin input ×6 → depthwise 3×3 convolution →
1×1 **linear** projection back to a thin *bottleneck* (no ReLU at the end, because ReLU in a
low-dimensional space destroys information) → skip connection between the thin bottlenecks when the
shapes match. It is "inverted" because ResNet's bottleneck is thin in the middle, this one is wide in the
middle. Activation: **ReLU6** (ReLU capped at 6, robust for low-precision arithmetic).""",
        components=[
            "**Depthwise-separable convolutions** (depthwise 3×3 + pointwise 1×1).",
            "**Inverted residual blocks** with expansion factor 6 and skip connections between bottlenecks.",
            "**Linear bottlenecks** (no activation after the projection).",
            "**ReLU6** activation, BatchNorm after every convolution.",
            "Head: `conv_head` (1×1 to 1280) + `bn2` → pooling → `classifier`.",
        ],
        advantages=[
            "Smallest model of the six (≈2.2 M parameters with our head, ≈9 MB fp32 file).",
            "Fast on a CPU: the natural candidate for the laptop webcam and API bonuses, and for INT8 quantisation.",
            "Fast to train, which is why notebook 01 used it for the CLAHE ablation.",
        ],
        limitations=[
            "Lowest capacity: may lose accuracy on hard, visually similar classes compared with large models.",
            "Depthwise convolutions use the GPU less efficiently than dense convolutions.",
            "Older and simpler than EfficientNetB0 (no squeeze-and-excitation, ReLU6 instead of SiLU).",
        ],
        relevance="""
Waste sorting is often meant to run on cheap devices (a phone, a small computer at a bin or on a
conveyor), where size and CPU speed matter. MobileNetV2 is the model built for that setting, so it
answers the practical question of the project: how much accuracy, if any, is lost when the model is small
enough for real-time use on a laptop? It is also the model the team already used for the CLAHE ablation.""",
        qa=[
            ("What is a depthwise-separable convolution?",
             "A normal convolution split in two: a depthwise convolution (one 3×3 filter per input channel, spatial filtering only) followed by a pointwise 1×1 convolution (mixing channels). For 3×3 kernels this needs about 8–9× fewer multiplications."),
            ("Why is the residual block called *inverted*?",
             "ResNet's bottleneck is wide → thin → wide; MobileNetV2's block is thin → wide (×6 expansion) → thin, and the skip connection joins the thin bottlenecks."),
            ("Why is the last 1×1 projection *linear*?",
             "Applying ReLU in a low-dimensional space zeros out information that cannot be recovered; keeping the projection linear preserves it (the paper's 'linear bottleneck' argument)."),
            ("Which layer did you replace and how many parameters train in stage 1?",
             "`classifier`: 1280 → 1000 became 1280 → 10. Stage 1 trains 1280 × 10 + 10 = 12,810 parameters out of 2,236,682."),
            ("Why batch size 128?",
             "It is the smallest model, so 128 images fit easily on the T4 and use the GPU better. Batch size is the only setting that differs between models (GPU memory)."),
            ("Why Grad-CAM on `bn2`?",
             "It is the output of the final 1×1 convolution + BatchNorm (7×7×1280), the last spatial feature map before global pooling."),
            ("Your model was used for the CLAHE ablation. What did it show?",
             "In notebook 01 (executed on Colab, 2026-12-11) MobileNetV2 feature extraction was trained twice for 2 epochs: validation macro-F1 0.7377 without CLAHE vs 0.7019 with CLAHE, a change of −0.0358, below the +0.005 threshold, so CLAHE is off for all eight models. (Re-check these numbers in the executed notebook before the viva.)"),
        ],
        compare=[
            ("MobileNetV2 vs EfficientNetB0?",
             "EfficientNetB0's MBConv block is MobileNetV2's inverted residual plus squeeze-and-excitation and SiLU, with a layout found by architecture search; it is ≈1.8× larger (≈4.0 M vs ≈2.2 M with our heads). The measured accuracy/latency difference is in notebook 08."),
            ("MobileNetV2 vs VGG16?",
             "The two extremes: ≈2.2 M vs ≈134 M parameters (with our heads), ≈9 MB vs ≈0.5 GB weight files. The discussion question is whether VGG16's size buys any accuracy, answered from the measured results."),
            ("MobileNetV2 vs ResNet50?",
             "Both use residual connections, but MobileNetV2 uses depthwise-separable convolutions and inverted bottlenecks, making it ≈10× smaller and much faster on a CPU."),
        ],
    ),
}
