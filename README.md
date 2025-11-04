# 🎬 PG-GRPO: A Physics-Informed Evolutionary Algorithm for Balancing Exploration and Consistency in Video Reasoning

<p align="center">
         📑 <a href="https://arxiv.org/abs/2505.24718">Paper</a> &nbsp&nbsp 
</p>


<div align="center">
**🚀 The official repository of our paper "PG-GRPO: A Physics-Informed Evolutionary Algorithm for Balancing Exploration and Consistency in Video Reasoning" 🚀**

</div>

<img src="assets/figs/fig1.png alt="Paper PDF" width="800" height="400">

**PG-GRPO** introduces an advanced optimization framework for multimodal video reasoning by leveraging **physics-informed fitness balancing**. This approach addresses the exploration-exploitation dilemma through a dynamic, multi-objective reward strategy. By integrating **PINNs-based adaptive fitness balancing** and **evolutionary reinforcement learning**, PG-GRPO enhances solution diversity while maintaining logical consistency across reasoning paths. It utilizes **curriculum learning** to adaptively weight objectives, emphasizing initial accuracy and progressively focusing on reasoning quality. 

## 🔥 Innovation

✨**💫 Physics-Informed Evolutionary Video Reasoning**
 We are the **first to integrate Physics-Informed Neural Networks (PINNs)** into the evolutionary reinforcement learning framework for **multimodal video reasoning**, addressing the delicate balance between **exploration and exploitation**. By **dynamically shaping fitness functions through wave-equation constraints**, our method ensures **logical consistency** while promoting **solution diversity** across reasoning paths. This novel **adaptive multi-objective weight scheduling** approach progressively shifts focus from correctness to reasoning quality, offering a more **stable, robust, and interpretable optimization process**. Our framework sets a new standard for **efficient and coherent video reasoning** in large multimodal models.

## ✨ Highlights

🌟 **🔬 Physics-Informed Fitness Balancing**
 We introduce a **PINNs-based module** that enforces physical constraints, ensuring **solution diversity** and **logical consistency** throughout the optimization process, stabilizing training for complex multimodal video reasoning.

🌟 **🎯 Dynamic Multi-Objective Weighting**
 A **curriculum learning-inspired weight adaptation** strategy dynamically shifts focus from **task correctness** to **reasoning quality**, enhancing stability and efficiency in multi-objective optimization tasks.

🌟 **⚡ Adaptive Exploration-Exploitation**
 By balancing **exploration and consistency**, PG-GRPO leverages **physics-informed constraints** to prevent **premature convergence**, improving both the **quality** and **diversity** of reasoning paths in evolutionary reinforcement learning.

## 🛠️ Set up

> [!NOTE]
> 💻 The training commands below are configured for a node of 2 x H800 (80GB). Training for 500 steps takes approximately 4 hours.

To successfully implement TW-GRPO training, you need to complete the following three essential steps: **dependency installation**, **model backbone download**, and **training dataset download**.

### 🛠️ Step 1: Environment Setup and Dependency Installation
```bash
wget https://github.com/lxh2005/PG-GRPO
cd TW-GRPO
conda create -n r1 python=3.10
conda activate r1
pip3 install -e ".[dev]"
pip3 install flash_attn --no-build-isolation
git clone https://github.com/huggingface/transformers/archive/refs/tags/v4.50.0.zip
cd transformers
pip install .
cd qwen-vl-utils
pip install -e .
pip install decord
cd ..
```

### 📥 Step 2: Download Model Backbone

To download the Qwen2.5-VL-7B-Instruct model, we use the `huggingface_hub` package for quick single-line downloads:

```bash
pip install -U huggingface_hub
huggingface-cli download --resume-download Qwen/Qwen2.5-VL-7B-Instruct --local-dir Qwen/Qwen2.5-VL-7B-Instruct
```

### 🎥 Step 3: Download Training Dataset

#### 🧩 CLEVRER
We use the counterfactual tasks from the CLEVRER dataset as our training data. The JSON files are already saved in [`data/CLEVRER`](data/CLEVRER), but we still need to download the corresponding video data from CLEVRER's official website. You can use the following script for quick setup:

```bash
# Create directories
mkdir -p data/CLEVRER/{train_video,validation_video}

# Download training videos
wget -P data/CLEVRER/train_video http://data.csail.mit.edu/clevrer/videos/train/video_train.zip
unzip data/CLEVRER/train_video/video_train.zip -d data/CLEVRER/train_video
rm data/CLEVRER/train_video/video_train.zip

# Download validation videos
wget -P data/CLEVRER/validation_video http://data.csail.mit.edu/clevrer/videos/validation/video_validation.zip
unzip data/CLEVRER/validation_video/video_validation.zip -d data/CLEVRER/validation_video
rm data/CLEVRER/validation_video/video_validation.zip
```

#### 🌐 General Video Datasets

The test datasets are provided with download links below. Please organize the test data according to the following guidelines. **If you only want to reproduce results on the CLEVRER dataset, you can skip this step.**

| 📊 Dataset | 💾 Size | 🔗 Link |
|---------|------|------|
| [NExT-QA](https://huggingface.co/datasets/lmms-lab/NExTQA) | 11GB | [📥 Download](https://huggingface.co/datasets/lmms-lab/NExTQA) |
| [MMVU](https://huggingface.co/datasets/yale-nlp/MMVU) | 0.9GB | [📥 Download](https://huggingface.co/datasets/yale-nlp/MMVU) |
| [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) | 16GB | [📥 Download](https://huggingface.co/datasets/OpenGVLab/MVBench) |
| [TempCompass](https://huggingface.co/datasets/lmms-lab/TempCompass) | 0.4GB | [📥 Download](https://huggingface.co/datasets/lmms-lab/TempCompass) |
| [Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME) | 94GB | [📥 Download](https://huggingface.co/datasets/lmms-lab/Video-MME) |
| [STAR](https://modelscope.cn/datasets/Video-R1/Video-R1-data/files) | 7GB | [📥 Download](https://modelscope.cn/datasets/Video-R1/Video-R1-data/files) |

> 📝 **Important Notes:**
> - NExT-QA and NExT-GQA share the same video content  
> - MVBench dataset may contain missing videos (refer to [issue #24](https://github.com/tulerfeng/Video-R1/issues/24) for solutions)  
> - JSON files are saved in the [`data/evaluation/`](data/evaluation/) and [`data/CLEVRER/`](data/CLEVRER/):  
>   - nextgqa files are from [VideoChat-R1](https://github.com/OpenGVLab/VideoChat-R1)  
>   - mmvu/mvbench/tempcompass/videomme test files are from [Video-R1](https://github.com/tulerfeng/Video-R1)  
>   - Other JSON files are sourced from their respective dataset websites
> 
> 📁 Please organize the video data in the following directory structure:
> ```
> MMVU/
> ├── videos/
> ├──├──Art/
> ├──├──├──0.mp4...
>
> MVBench/
> ├── clevrer/
> ├──├──video_validation/
> ├──├──├──video.mp4...
>
> NExTQA/
> ├── videos/
> ├──├──video.mp4...
>
> STAR/
> ├── video1.mp4
> ├── ...
>
> TempCompass/
> ├── video1.mp4
> ├── ...
>
> videoMME/
> ├── data/
> ├──├──video1.mp4
> ├──├──...
> ```

### 🏃‍♂️ Training

Once you have prepared the environment, base model, and datasets, you can directly run the following script to train your own PG-GRPO model:

```bash
bash scripts/pg-grpo.sh
```

### 📊 Training Curves Analysis

The training curves demonstrate PG-GRPO's advantages over classical GRPO:

<img src="assets/figs/fig4.png" alt="Training Metrics">

### 1. ⚡ **Enhanced Optimization Stability**

- **📉 Reduced Gradient Variance**: PG-GRPO demonstrates smoother gradient norms, ensuring:
  - More stable convergence during training
  - Better balance between exploration and exploitation
  - Prevention of unstable updates in early stages
- **📈 Consistent Output Quality**: Despite more complex reasoning tasks, PG-GRPO maintains high accuracy and logical consistency across optimization steps.

### 2. 🎯 **Improved Multi-Objective Optimization**

- **💡 Effective Reward Balancing**: PG-GRPO's dynamic weight adaptation allows:
  - Gradual shift from accuracy to reasoning quality, promoting:
    - Enhanced diversity and consistency throughout optimization
    - More robust generalization to complex video reasoning tasks
  - Consistently superior performance in tasks requiring multi-modal inference.

## 📊 Evaluation
<img src="assets/figs/main_results.png" alt="Paper PDF">

> [!NOTE]
> 📝 **Evaluation Information:**
>
> 1. **📁 Evaluation logs** are available in the [`logs/`](logs/) directory.
> 2. **🔗 External results**: Baseline/Video-R1/Qwen2.5-VL-7B(SFT/CoT) performance on MMVU/MVBench/TempCompass/VideoMME are from [Video-R1](https://github.com/tulerfeng/Video-R1).

After downloading the datasets and completing training, or downloading our model parameters (available at [here](https://huggingface.co/Falconss1/TW-GRPO)), you can evaluate TW-GRPO using the following script:

```bash
bash scripts/evaluate.sh
```
To evaluate baselines, you need to download the model first:
```bash
# For Video-R1 model
huggingface-cli download --resume-download Video-R1/Video-R1-7B --local-dir Video-R1/Video-R1-7B

# For Qwen2.5-VL-7B-COT-SFT model
huggingface-cli download --resume-download Video-R1/Qwen2.5-VL-7B-COT-SFT --local-dir Video-R1/Qwen2.5-VL-7B-COT-SFT

# For VideoChat-R1 model
huggingface-cli download --resume-download OpenGVLab/VideoChat-R1_7B --local-dir OpenGVLab/VideoChat-R1_7B
```

After downloading the datasets, you can evaluate different models using the following scripts:

```bash
# 🎬 Evaluate Video-R1
bash scripts/evaluate_videor1.sh

# 🤖 Evaluate Qwen2.5-VL-7B-COT-SFT
bash scripts/evaluate_qwen2_5vl_sft.sh

# 💬 Evaluate VideoChat-R1
bash scripts/evaluate_videochat_r1.sh

# 🔍 Evaluate Qwen2.5-VL (zero-shot)
bash scripts/evaluate_qwen2_5vl.sh
```

To evaluate other baseline models, you only need to modify the `MODEL_NAME` in the evaluation script.

## 🙏 References & Acknowledgements
We sincerely thank the contributions from the open source community, including the awesome works of [Open-R1-Video](https://github.com/Wang-Xiaodong1899/Open-R1-Video), [Video-R1](https://github.com/tulerfeng/Video-R1) and [VideoChat-R1](https://github.com/OpenGVLab/VideoChat-R1) etc.

If you find this project useful in your research, please consider cite:
```BibTeX
@article{dang2025reinforcing,
  title={Reinforcing Video Reasoning with Focused Thinking},
  author={Dang, Jisheng and Wu, Jingze and Wang, Teng and Lin, Xuanhui and Zhu, Nannan and Chen, Hongbo and Zheng, Wei-Shi and Wang, Meng and Chua, Tat-Seng},
  journal={arXiv preprint arXiv:2505.24718},
  year={2025}
}
```

---

<div align="center">
