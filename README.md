# Visual Meal Assessment for Type 2 Diabetes

CS230 (Stanford) project: estimating the total carbohydrate content of a meal from a
single overhead photo, using ImageNet-pretrained CNNs fine-tuned on Nutrition5k.

## Files
- `train_carb.py`: training and evaluation of one experiment (backbone, pretraining,
  freezing, head size and validation split are set by command-line flags)
- `carb_common.py`: label loading, plate-level validation split, evaluation metrics
- `summarize_results.py`: collects all runs into tables and figures
- `llm_baseline.py`: zero-shot multimodal LLM baseline (Amazon Bedrock)
- `run_experiments.ipynb`: Colab notebook that runs every experiment
- `results/`: metrics, predictions and training curves for every run; `results/summary/`
  contains the tables and figures used in the report

## Data
Nutrition5k (Thames et al., CVPR 2021), released by Google Research under CC BY 4.0:
https://github.com/google-research-datasets/Nutrition5k. The data are not included here.
