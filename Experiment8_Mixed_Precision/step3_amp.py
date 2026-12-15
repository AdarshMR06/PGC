# Experiment 8: Automatic Mixed Precision Training

from lab_common import run_experiment, save_result

if __name__ == "__main__":

    print("\n================================")
    print("       AMP TRAINING EXPERIMENT")
    print("================================")

    result = run_experiment(
        use_amp=True,
        batch_size=128,
        epochs=5
    )

    save_result(result)

    print("\nAMP EXPERIMENT FINISHED!")