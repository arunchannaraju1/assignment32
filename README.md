# Federated Learning for Energy Infrastructure Threat Detection

**ISP Security Class - Assignment Part 2**  
**Group 4**: Sarah Aljonubi, Nitin Mohan, Arun Channaraju, Srishti Arora

## Overview

This project demonstrates the **Federated Learning** solution proposed in our paper's "Further Exploration" section for detecting cyber threats in energy infrastructure.

### What This Demonstrates

✅ **Federated Learning** with 3 simulated smart meter nodes  
✅ **Privacy-preserving** AI training (no raw data transmitted)  
✅ **Attack detection** of false data injection  
✅ **Comparison** with traditional centralized learning  

## Problem Context

Modern energy grids face cybersecurity threats:
- False data injection attacks
- Stealth anomalies
- Data poisoning

Our solution uses **Federated Learning** to train threat detection models locally on each device, sharing only model weights (not raw sensor data) with a central server.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- TensorFlow 2.13.0
- NumPy 1.24.3
- Matplotlib 3.7.1
- Jupyter 1.0.0

### 2. Run the Demonstration

**Option A: Interactive Notebook (Recommended)**
```bash
jupyter notebook demo.ipynb
```

Then run all cells to see:
- Energy grid data simulation
- Federated vs centralized learning
- Attack detection results
- Privacy comparison

**Option B: Python Script**
```bash
python federated_demo.py
```

This runs the complete demonstration and displays visualizations.

## What You'll See

### 1. Voltage Readings Visualization
- 3 smart meter nodes generating voltage readings
- Node 1 shows a false data injection attack (voltage spike)
- Nodes 0 and 2 operate normally

### 2. Federated Learning Process
- 10 rounds of federated training
- Each node trains locally, shares only weights
- Server aggregates using Federated Averaging

### 3. Attack Detection Results
- Autoencoder-based anomaly detection
- Reconstruction error plots showing attack detection
- Accuracy: ~85-90% for both approaches

### 4. Privacy Comparison
- **Federated**: 0% raw data transmitted ✅
- **Centralized**: 100% raw data transmitted ⚠️

## Project Structure

```
ISP_A3_P2/
├── federated_demo.py      # Core implementation (~250 lines)
│   ├── Data generation
│   ├── Autoencoder model
│   ├── Federated learning framework
│   ├── Centralized baseline
│   └── Visualization functions
├── demo.ipynb             # Interactive demonstration
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Key Components

### Data Generation
- Simulates voltage readings from smart meters
- Realistic daily variation patterns (sinusoidal + noise)
- False data injection attack on one node

### Autoencoder Model
- Small neural network: input → 8 → 4 → 8 → output
- Learns normal voltage patterns
- High reconstruction error indicates anomalies

### Federated Learning
- **Local training**: Each node trains on its own data
- **Federated aggregation**: Server averages weights
- **Privacy preserved**: Raw data never transmitted

### Centralized Learning (Baseline)
- Traditional approach for comparison
- All raw data collected centrally
- Privacy risk: sensitive grid data exposed

## Results

| Metric | Federated Learning | Centralized Learning |
|--------|-------------------|---------------------|
| Detection Accuracy | ~85-90% | ~85-90% |
| Raw Data Transmitted | **0%** ✅ | **100%** ⚠️ |
| Privacy Level | High 🔒 | Low ⚠️ |
| Single Point of Failure | No ✅ | Yes ⚠️ |

### Key Takeaway
Federated Learning achieves **comparable accuracy** while **preserving privacy** of sensitive operational data.

## Connection to Paper

This implementation validates our proposal:

> *"Using Federated Learning to improve the security and reliability of AI-based threat detection in energy infrastructure... allowing sensors, smart meters, and control devices to train AI models locally without sending raw operational data to a central server."*

### Benefits Demonstrated

✅ **Privacy**: Sensitive grid data stays on local devices  
✅ **Security**: No centralized data repository to attack  
✅ **Resilience**: Decentralized architecture  
✅ **Compliance**: Meets data protection regulations  
✅ **Efficiency**: Reduced network bandwidth  

## Future Enhancements

This simple demonstration could be extended with:

- Differential privacy for additional protection
- Secure aggregation protocols
- Multiple attack types (stealth, poisoning)
- Real smart meter datasets
- Edge device deployment

## Technical Details

### Attack Scenario
- **Type**: False data injection
- **Target**: Node 1 (middle node)
- **Timing**: Midpoint of time series
- **Duration**: 10% of total samples
- **Magnitude**: +15V spike

### Model Architecture
- **Input**: 1 feature (voltage reading)
- **Encoder**: Dense(8) → Dense(4)
- **Decoder**: Dense(8) → Dense(1)
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: Adam

### Training Configuration
- **Federated**: 10 rounds × 5 local epochs = 50 total epochs
- **Centralized**: 50 epochs
- **Batch size**: 32
- **Learning rate**: Default Adam (0.001)

## Troubleshooting

**Issue**: TensorFlow installation fails  
**Solution**: Try `pip install tensorflow-cpu==2.13.0` for CPU-only version

**Issue**: Plots not showing in Jupyter  
**Solution**: Add `%matplotlib inline` to first cell

**Issue**: Import errors  
**Solution**: Ensure all files are in same directory

## Running Time

- Data generation: < 1 second
- Federated learning: ~30-60 seconds
- Centralized learning: ~20-40 seconds
- **Total runtime**: < 5 minutes

## System Requirements

- Python 3.8 or higher
- 2GB RAM minimum
- No GPU required (CPU sufficient)
- Any OS (Windows, macOS, Linux)

## Questions?

This project demonstrates a simplified version of federated learning for educational purposes. For questions about the implementation or the original paper, contact any Group 4 member.

---

**Group 4 Members:**
- Sarah Aljonubi (ska7048@nyu.edu)
- Nitin Mohan (nm5029@nyu.edu)
- Arun Channaraju (ac11937@nyu.edu)
- Srishti Arora (sa9051@nyu.edu)
