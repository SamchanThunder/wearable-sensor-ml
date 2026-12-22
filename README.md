# How much wearable data is enough?

Dataset: [Wearable Sensor Data For Mental Health Prediction](https://www.kaggle.com/datasets/commcollabs/wearable-sensor-data-for-mental-health-prediction) (CC0)
- 300 students x 50 readings each, 12 sensor features
- 4 labels (Healthy, Stress, Anxiety, Depression); 75 students each
- One label per student

Models: Logistic Regression, Random forest, a simple Neural Network, 1D CNN

## Files
- `src/baseline.py`: Summary statistics over all 50 readings
- `src/acc_vs_timesteps.py`: Experiment 1: summary of the first N readings
- `src/acc_vs_votes.py`: Experiment 2: train on 1 reading per student and
  average predictions over N readings
- `src/shuffle.py`: Experiment 3: order-based features; original vs shuffled order
- `src/cnn.py`: 1D CNN w/ sliding windows
- `results/figures/`: Graphs from experiments