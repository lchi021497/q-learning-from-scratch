Usage:
    python3 cartpole.py [-h] [--cached_path CACHED_PATH] [--train_model] [--verbose] trainer_type

    --cached_path: previous trained model to load from
    --train_model: whether to train model or just perform inference
        e.g. perform inference on trained model: python3 cartpole.py --cached_path weights.pth
    --verbose: whether to print debug message

Was able to get good convergence with these parameters:
`python cartpole.py --train_model --freeze_weights --verbose qlearn`