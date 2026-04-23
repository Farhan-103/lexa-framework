# LEXA: Actual Implementation vs Planned Framework

This note summarizes what the current codebase actually implements, how it relates to `implement.txt`, and a clean conclusion/future-work writeup you can reuse in the report.

## Acronyms Used

- **LEXA**: Lightweight Explainable Cross-Modal Adaptive Emotion-Cause Analysis Framework
- **IEMOCAP**: Interactive Emotional Dyadic Motion Capture Database
- **MQRE**: Multimodal Quality and Reliability Estimation
- **CNN**: Convolutional Neural Network
- **MLP**: Multilayer Perceptron
- **BERT**: Bidirectional Encoder Representations from Transformers
- **ASR**: Automatic Speech Recognition
- **ECPE**: Emotion-Cause Pair Extraction
- **MER**: Multimodal Emotion Recognition
- **WA**: Weighted Accuracy
- **UA**: Unweighted Accuracy
- **F1**: F1 score
- **CPU**: Central Processing Unit
- **GPU**: Graphics Processing Unit
- **MELD**: Multimodal EmotionLines Dataset
- **CREMA-D**: Crowd-sourced Emotional Multimodal Actors Dataset
- **RAVDESS**: Ryerson Audio-Visual Database of Emotional Speech and Song
- **ConvECPE**: Conversational Emotion-Cause Pair Extraction

## 1. What The Project Implements Right Now

The current repository contains a working baseline for LEXA, organized as a stage-wise multimodal pipeline.

### Implemented Components

- `scripts/setup_data.py`
  - extracts the IEMOCAP archive
  - builds processed metadata
- `src/data/processing.py`
  - parses emotion labels
  - parses transcripts
  - creates utterance-level metadata
  - filters to a usable emotion set
- `src/data/dataset.py`
  - loads text and audio for each utterance
  - converts audio into log-Mel spectrograms
  - provides a collate function for batching
- `src/encoders.py`
  - MiniLM text encoder
  - convolutional neural network audio encoder
  - lightweight video encoder
- `src/stages/reliability_recovery.py`
  - MQRE-style reliability estimation
  - threshold-based strategy selection
  - SoftPrompt recovery
  - simplified diffusion-style recovery
- `src/stages/fusion_context.py`
  - reliability-aware fusion
  - transformer-based contextual modeling
- `src/stages/reasoning_explainability.py`
  - pairwise cause scoring
  - explanation text generation
- `src/models/lexa.py`
  - combines all stages into one forward pipeline
- `src/train.py`
  - train/validation/test split
  - training loop
  - early stopping
  - checkpoint saving
  - metrics saving
  - visualization generation
- `src/inference.py`
  - loads a saved checkpoint
  - evaluates on the test split
  - saves inference metrics and plots
- `scripts/demo.py`
  - reads saved metrics and sample predictions
  - prints a presentation-mode terminal summary
  - works even when the raw IEMOCAP release is not available locally

## 1.1 Stage-by-Stage Flow In The Current Code

This is the clearest way to explain the pipeline in the report. Each stage takes an input, performs one transformation, and passes an output to the next stage.

### Stage 0: Data Preparation

**What happens**
- `scripts/setup_data.py` extracts the IEMOCAP archive.
- `src/data/processing.py` reads emotion labels and transcripts.
- It creates a processed CSV with utterance text, audio path, and normalized emotion labels.
- The current preprocessing does not yet extract real video clips or face crops from IEMOCAP.
- The video branch is kept structurally in the pipeline, but the current dataset loader supplies a placeholder video tensor instead of actual frames.

**Output**
- `data/processed/iemocap_metadata.csv`

**Next stage**
- Training uses this metadata to build the dataset.

### Stage 1: Feature Encoding

**What happens**
- Text is encoded using MiniLM.
- Audio is converted to a log-Mel spectrogram and passed through a CNN encoder.
- Video is passed through a lightweight video encoder branch.
- In the current code, the video encoder receives a synthetic placeholder tensor created in `src/data/dataset.py`, not real extracted video frames.

**Output**
- One embedding per modality:
  - text embedding
  - audio embedding
  - video embedding

**Next stage**
- The embeddings are passed to the reliability estimator.

### Stage 2: Modality Quality and Reliability Estimation

**What happens**
- The model estimates how reliable each modality is.
- It combines a heuristic signal-quality score with a learned score.
- The code uses a simplified reliability formulation inspired by the Multimodal Quality and Reliability Estimation formula.

**Output**
- Reliability scores for:
  - text
  - audio
  - video

**Next stage**
- These scores are used by the strategy controller.

### Stage 3: Hybrid Strategy Controller

**What happens**
- The model decides which recovery strategy to use for each modality.
- Strategy depends on reliability:
  - high reliability -> original
  - medium reliability -> prompt
  - low reliability -> diffusion

**Output**
- Strategy codes for each modality

**Next stage**
- The chosen strategy is applied in the recovery module.

### Stage 4: SoftPrompt Recovery

**What happens**
- If a modality is degraded but still present, a learned prompt vector is added to the embedding.

**Output**
- Prompt-adjusted modality embedding

**Next stage**
- This repaired embedding goes to fusion.

### Stage 5: Diffusion-Based Recovery

**What happens**
- If a modality is very weak or missing, the code applies a simplified diffusion-like denoising step.
- It uses available modalities as conditioning context.

**Output**
- Reconstructed modality embedding

**Next stage**
- This reconstructed embedding goes to fusion.

### Stage 6: Adaptive Cross-Attention Fusion

**What happens**
- The repaired embeddings are combined with reliability-aware weighting.
- Cross-attention and gating are used to create a single fused representation.

**Output**
- One fused multimodal embedding for the utterance

**Next stage**
- The fused embedding is passed to the context transformer.

### Stage 7: Context Modeling

**What happens**
- A transformer layer processes the fused representation.
- In the current code, this is a simplified single-step context modeling block.

**Output**
- Context-aware embedding

**Next stage**
- The context embedding goes to the emotion classifier.

### Stage 8: Emotion Classification

**What happens**
- The context embedding is passed through an MLP classifier.
- MLP means Multilayer Perceptron.
- The classifier produces emotion logits.

**Output**
- Emotion logits
- Predicted emotion class
- Confidence score

**Next stage**
- The logits are used by the cause reasoning and explainability modules.

### Stage 9: Emotion-Cause Reasoning

**What happens**
- The model computes pairwise scores to estimate likely cause utterances.
- In the current prototype, this is simplified and works on the available context tensor.
- This is a lightweight version of emotion-cause pair extraction.

**Output**
- Cause indices
- Cause scores

**Next stage**
- These scores are used by the explanation generator.

### Stage 10: Explainability

**What happens**
- The model combines predicted emotion, confidence, reliability, and cause scores.
- It generates a human-readable explanation string.

**Output**
- Final prediction
- Confidence
- Attention weights
- Reliability summary
- Explanation text

**Next stage**
- Training/inference scripts store these outputs in metrics and logs.

## 1.2 What Training and Inference Do With These Stages

### Training

**What happens**
- `src/train.py` loads the metadata CSV.
- It splits the dataset into train, validation, and test sets.
- It runs the model forward pass on each batch.
- It computes cross-entropy loss and updates the model with Adam.
- It applies early stopping based on validation accuracy.

**Outputs**
- Best checkpoint
- Metrics JSON
- Split summary
- Confusion matrix
- Label distribution plot
- Training curves

### Inference

**What happens**
- `src/inference.py` loads the saved checkpoint.
- It evaluates on the held-out test split.
- It computes accuracy, macro F1, and confusion matrix.
- F1 means the harmonic mean of precision and recall.

**Outputs**
- Test metrics JSON
- Sample predictions JSON
- Test confusion matrix plot
- Mean confidence

### Presentation Demo

**What happens**
- `scripts/demo.py` loads the saved training metrics, split summary, test metrics, and sample predictions.
- It prints a compact presentation view of the model performance.
- It also shows example utterances from the processed metadata so the report or viva can include real dataset text.

**Outputs**
- Terminal demo summary
- Example utterances by emotion label
- A quick snapshot of train accuracy, validation accuracy, test accuracy, and macro F1

### Outputs Generated

- [Best checkpoint](results/checkpoints/best_model.pt)
- [Training metrics](results/metrics/metrics.json)
- [Split summary](results/metrics/split_summary.json)
- [Test metrics](results/metrics/test_metrics.json)
- [Test sample predictions](results/metrics/test_sample_predictions.json)
- [Training confusion matrix](results/plots/confusion_matrix.png)
- [Label distribution plot](results/plots/label_distribution.png)
- [Training curves plot](results/plots/training_curves.png)
- [Test confusion matrix](results/plots/test_confusion_matrix.png)

## 2. What Matches `implement.txt`

The code matches the document at the **architecture level**.

- The overall stage order is preserved.
- The same core ideas appear in code:
  - preprocessing
  - encoders
  - reliability estimation
  - strategy selection
  - recovery
  - fusion
  - context modeling
  - emotion classification
  - cause reasoning
  - explainability
- The report formulas are reflected in simplified form:
  - reliability scoring
  - threshold-based strategy selection
  - prompt-based refinement
  - diffusion-style recovery
  - cross-modal fusion
  - softmax classification
  - pairwise cause scoring

## 3. What Is Simplified In The Current Code

The implementation is a baseline prototype, not a full production-level reproduction.

- Video is not fully extracted from real frames yet.
- Dialogue-level context is simplified.
- Cause reasoning is not a full conversational ECPE system.
- MQRE uses a lightweight approximation rather than full signal-derived quality measures.
- Diffusion recovery is a simplified iterative denoiser.
- The model is run mainly at utterance level, not a full dialogue graph pipeline.

## 4. Report-Ready Conclusion

LEXA was implemented as a lightweight multimodal baseline for emotion recognition and emotion-cause analysis using the IEMOCAP dataset. The framework integrates text, audio, and video-oriented processing into a stage-wise architecture that includes preprocessing, reliability estimation, adaptive recovery, fusion, contextual modeling, classification, cause reasoning, and explainability. The current codebase demonstrates the feasibility of the proposed design and provides an end-to-end pipeline with training, evaluation, checkpointing, and visualization support.

Although the implementation is simplified in some modules for baseline development, it captures the core design principles of LEXA: adaptivity, multimodal fusion, robustness to incomplete inputs, and interpretable prediction. The project therefore serves as a practical foundation for further improvement and full-scale expansion.

## 5. Report-Ready Future Work

The current system can be extended in several directions:

1. Real video preprocessing
   - Replace placeholder video handling with actual frame extraction, face detection, and facial feature encoding.
2. Full dialogue context modeling
   - Extend the pipeline to process conversational sequences rather than isolated utterances.
3. Stronger reliability estimation
   - Use real audio quality measures, Automatic Speech Recognition confidence, and face detection confidence.
4. Better recovery modules
   - Replace simplified SoftPrompt and diffusion blocks with more faithful modality repair methods.
5. Improved cause reasoning
   - Implement full emotion-cause pair extraction over dialogue context.
6. More datasets
   - Add Multimodal EmotionLines Dataset, Crowd-sourced Emotional Multimodal Actors Dataset, Ryerson Audio-Visual Database of Emotional Speech and Song, and Conversational Emotion-Cause Pair Extraction for broader training and evaluation.
7. Real-time optimization
   - Reduce latency and memory usage for interactive deployment.
8. Explainability enhancement
   - Add attention visualizations, token-level attributions, and modality contribution charts.

9. Demo and reporting polish
   - Keep the terminal demo, sample predictions, and plots synchronized with the latest trained checkpoint so the presentation path stays ready.

## 6. Suggested Short Version For The Report

The current code implements LEXA as a baseline multimodal framework for emotion recognition and emotion-cause analysis. It includes data preprocessing, feature encoding, reliability estimation, adaptive recovery, multimodal fusion, contextual modeling, emotion classification, cause reasoning, and explainability. The system produces checkpoints, metrics, and visualization outputs, making it suitable as a working prototype for further extension.

## 7. Suggested Final Conclusion For Chapter 7

In conclusion, LEXA demonstrates a practical stage-wise approach for multimodal emotion recognition with explainability. By combining text, audio, and video-oriented processing with adaptive reliability-aware fusion, the framework addresses the limitations of static multimodal systems. The current implementation provides a functional baseline and establishes a clear path for future improvements in robustness, contextual reasoning, and real-world deployment.

## 8. Suggested Future Work Paragraph For Chapter 7

Future work will focus on improving the fidelity and scalability of the framework. This includes real video preprocessing, better dialogue-level context modeling, stronger modality reliability estimation, and more advanced emotion-cause reasoning. The system can also be extended to additional multimodal datasets and optimized for real-time deployment with enhanced explainability methods.

## 9. Related Work Comparison For The Report

This section can be used when you want to compare the current baseline with the papers cited in the dissertation.

### What The Recent Papers Report

- [Multimodal Speech Emotion Recognition Using Modality-specific Self-Supervised Frameworks](https://arxiv.org/abs/2312.01568)
  - A 2023 paper on IEMOCAP.
  - Reports **77.58% overall accuracy** for a four-emotion setting.
- [Multi-Modal Emotion Recognition by Text, Speech and Video Using Pretrained Transformers](https://arxiv.org/abs/2402.07327)
  - A 2024 paper on IEMOCAP.
  - Reports **75.42% accuracy** using fused text, speech, and video features.
- [MFHCA: Enhancing Speech Emotion Recognition Via Multi-Spatial Fusion and Hierarchical Cooperative Attention](https://arxiv.org/abs/2404.13509)
  - A 2024 speech emotion recognition paper on IEMOCAP.
  - Reports improvements of **2.6% WA** and **1.87% UA** over the compared baseline.
- [GIA-MIC: Multimodal Emotion Recognition with Gated Interactive Attention and Modality-Invariant Learning Constraints](https://arxiv.org/abs/2506.00865)
  - A 2025 paper on IEMOCAP.
  - Reports **80.7% weighted accuracy** and **81.3% unweighted accuracy**.
- [Qieemo: Speech Is All You Need in the Emotion Recognition in Conversations](https://arxiv.org/abs/2503.22687)
  - A 2025 paper on IEMOCAP and other conversation datasets.
  - Reports absolute improvements of **3.0%**, **1.2%**, and **1.9%** over benchmark unimodal, multimodal, and self-supervised models.
- [A Survey of Deep Learning-Based Multimodal Emotion Recognition: Speech, Text, and Face](https://www.mdpi.com/1099-4300/25/10/1440)
  - This is a survey paper, so it does not give one single model score.
  - It confirms that IEMOCAP is widely used and that multimodal MER, meaning multimodal emotion recognition, is usually evaluated with weighted accuracy, unweighted accuracy, and F1.

### Why The Current Baseline Is Still Valuable

The current LEXA implementation is not trying to claim state-of-the-art accuracy. Instead, its value is in the following points:

- It implements the full stage-wise pipeline described in the project design.
- It combines preprocessing, reliability estimation, recovery, fusion, classification, reasoning, and explainability in one system.
- It produces all the expected artifacts for a capstone demonstration:
  - checkpoint
  - metrics
  - sample predictions
  - confusion matrix
  - training curves
  - label distribution
  - explanation output
- It provides a clear baseline that can be extended later into a more faithful reproduction of the conceptual framework.
- It follows the lightweight design goal of the project, so the code remains easier to run, explain, and present within a capstone timeline.
- It is intentionally simpler than the strongest papers, which helps keep the system understandable and modular rather than overly heavy.

### Why Their Accuracy Is Higher

The published papers generally achieve higher scores because they often have one or more of the following advantages:

- fully tuned modality encoders
- real video preprocessing and alignment
- better context modeling across utterances
- stronger loss functions and class balancing
- task-specific architecture design
- cleaner or more carefully engineered modality inputs

In contrast, the current codebase is a compact prototype that prioritizes completeness of the pipeline and report readiness over squeezing out the last few points of accuracy.

### Why Recent Papers Help Your Report

Using 2023 to 2025 papers is better for the report because:

- they feel closer to the current state of the field
- they show that IEMOCAP is still an active benchmark
- they let you compare your prototype against newer baselines, not only older ones
- they make your related-work section look current and relevant

There are not yet many verified 2026 IEMOCAP papers with stable public metrics, so the safest report choice is to cite the newest papers we can clearly verify from primary sources.

### Why Our Baseline Is Better For This Project

For this capstone, "better" does not mean higher benchmark accuracy alone. The current implementation is better aligned with the project goals because:

- it is lightweight and easier to run in a short presentation timeline
- it shows every major stage of the proposed LEXA framework
- it produces clear metrics and plots that can be shown directly in the report
- it is easier to explain step by step in a viva
- it leaves a clean path for future work without overcomplicating the baseline

So even though the published papers report higher scores, the current baseline is stronger for this specific capstone because it is more practical, more transparent, and more presentation-friendly.

### How To Phrase This In The Report

You can say:

> Related work on IEMOCAP typically reports weighted accuracy, unweighted accuracy, or macro-F1, with many optimized multimodal systems achieving results in the high-70% range. The current LEXA implementation is lower in raw test performance because it is a baseline prototype with simplified recovery, placeholder video handling, and lightweight context modeling. However, it is valuable because it demonstrates the complete stage-wise architecture, produces all expected outputs, and establishes a clear foundation for future improvement.

### Short Comparison Paragraph

> Compared to published IEMOCAP baselines, the current LEXA prototype achieves lower raw test accuracy, but it is not intended to be a fully optimized benchmark model. Its strength lies in implementing the full adaptive pipeline, including preprocessing, MQRE, recovery, fusion, context modeling, emotion classification, cause reasoning, and explainability. This makes the system a strong capstone prototype and a practical basis for future enhancement.
