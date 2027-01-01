# Muscles in Action (ICCV 2023)

Code and pre-trained models for the Muscles in Action ICCV 2023 paper. 

## Setup
Environment: 

1. Install a new conda environment:
```commandline
$ conda create --name musclesinaction --file requirements.txt
```
2. Activate environment:
```commandline
$ conda activate musclesinaction
```

Dataset: 

The dataset can be found at this link: https://musclesinaction.cs.columbia.edu/MIADataset.tar. Download it, and place the folder in the same directory as the top-level musclesinaction folder.



## Training 

To train your own model, run the following command below. By default, it pulls from the musclesinaction/configs/train.yaml file. 

```commandline
$ python musclesinaction/train.py
```

The default is to train a pose-to-emg model, defined with 'predemg=True'. To train an emg-to-pose model, simply set it to False. 

The config file also specifies the information for what data the model is being trained on, as well as where checkpoints are saved, etc. Update it for your goals. 


## Inference

The 'musclesinaction/inference_commands' folder has many different scripts to evaluate our model and baselines, per exercise and per person, for both in-distribution and out-of-distribution experiments. 

For instance, to evaluate the emg-to-pose model per exercise, in-distribution, with our model, you would run the following command: 

```commandline
$ python musclesinaction/inference_commands/emgtopose/command_id_cond_exercises_transf_emgtopose.py
```

This will open a tmux session per exercise, and prints the error on the test set for that exercise. 

### Predict EMG from one 3D pose clip

The bundled pose-to-EMG checkpoint takes joint coordinates and a subject code. Starting from video requires a separate pose estimator. Match the MIA joint order, coordinate frame, scale and frame spacing before inference. The example does not extract joints or convert coordinate systems.

This standalone example requires CUDA for the transformer and a recent PyTorch build (2.6+ recommended) for restricted checkpoint loading. The PyTorch 1.4 pin in `requirements.txt` lacks `torch.serialization.safe_globals`. Use a separate environment with NumPy and a CUDA-enabled PyTorch build.

From the repository root, run this example on a clip from Subject5. It uses the bundled weights and needs no reference EMG, camera files or split list.

```sh
python -m musclesinaction.inference_scripts.predict_emg path/to/joints3d.npy predicted.npy --subject 5
```

- Supply a NumPy array of shape `(30, J, 3)` with at least 25 joints. As in [the training loader](musclesinaction/dataloader/data.py), the first 25 joints are kept. The [training pipeline](musclesinaction/pipeline.py) flattens them into `(batch, 30, 75)` without rescaling 3D coordinates. A 2D pose needs a separately trained 2D model.
- Use the MIA subject number (0–9). The corresponding codes range from 1.0 for Subject0 to 0.1 for Subject9, in steps of 0.1. The checkpoint does not define a new code for an unseen person.
- The model returns `(batch, 8, 30)`. The example writes a new `(30, 8)` array in the same channel order as `emgvalues.npy`. Predictions are in the training target scale. The example provides no calibration to physical units.
