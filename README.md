# [ECCV2026] SA-V2V: Training-Free Subject-Aware Vido-to-Video Personalization
Official implementation of "SA-V2V: Training-Free Subject-Aware Video-to-Video Personalization"

## Setup

```bash
conda create -n sav2v python=3.11 -y
conda activate sav2v
pip install -r requirements.txt
```

The [CogVideoX-5B](https://huggingface.co/zai-org/CogVideoX-5b) weights are downloaded automatically on the first run. Inference with the default settings uses about 20 GB of GPU memory.

## Usage

```bash
CUDA_VISIBLE_DEVICES=0 python run_sav2v.py \
    --reference_video examples/videos/wolf_standing2orange_tiger.mp4 \
    --reference_mask examples/videos/wolf_standing2orange_tiger_mask.mp4 \
    --subject_image examples/images/wolf_standing2orange_tiger.png \
    --subject_mask examples/images/wolf_standing2orange_tiger_mask.png \
    --prompt "orange tiger with slightly covered snow, standing and looking around, green plants background, frontview" \
    --output_folder results
```

The generated video is saved to `results/wolf_standing2orange_tiger_result.mp4`.

To use your own inputs, provide a mask for both the reference video and the subject image, with the subject in white and the background in black.

## Citation

```bibtex

```
