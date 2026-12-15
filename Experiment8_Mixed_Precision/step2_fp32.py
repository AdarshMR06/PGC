# Experiment 8: FP32 Model Training

from lab_common import run_experiment, save_result

if __name__ == "__main__":

    print("\n================================")
    print("     FP32 TRAINING EXPERIMENT")
    print("================================")

    result = run_experiment(
        use_amp=False,
        batch_size=128,
        epochs=5
    )

    save_result(result)

    print("\nFP32 EXPERIMENT FINISHED!")