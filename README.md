**Traffic Light Optimization using Evolution Strategy (ES)**

## Project Overview

This project implements a dataset-driven traffic light optimization system using the **(1+1)-Evolution Strategy (ES)** algorithm.

The application analyzes traffic dataset characteristics and searches for an optimized traffic signal green-light duration to minimize a weighted fitness function based on average waiting time, vehicle count, and lane occupancy.

An interactive dashboard is developed using Streamlit to display traffic data, optimization results, performance comparisons, and convergence analysis.

## Objectives

- Analyze traffic characteristics using a CSV dataset.
- Apply Evolution Strategy to optimize traffic signal green time.
- Minimize a weighted fitness function involving traffic congestion indicators.
- Visualize optimization performance through an interactive dashboard.

## Technologies Used

- Python
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Evolution Strategy (ES)

## Optimization Algorithm

This project uses the (1+1)-Evolution Strategy, which consists of:

1. Initialize a random green-light duration.
2. Generate a new candidate solution through mutation.
3. Evaluate the candidate using a weighted fitness function.
4. Compare the parent and offspring fitness values.
5. Accept the better candidate solution.
6. Repeat until the maximum number of generations is reached.

### Fitness Function

Fitness = (0.60 × Waiting Time) + (0.25 × Vehicle Count) + (0.15 × Lane Occupancy)

The objective is to minimize the fitness value.

## Dataset Features

The traffic dataset contains the following attributes:

- Waiting Time
- Vehicle Count
- Lane Occupancy
- Flow Rate

## Dashboard Features

- Traffic dataset preview
- Configurable ES parameters
- Green-light duration optimization
- Traffic performance metrics
- Fitness convergence graph
- Green-time evolution graph
- Before-and-after performance comparison

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd traffic-light-optimization-es
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## Future Improvements

- Implement more realistic traffic flow modelling.
- Incorporate vehicle arrival rates and queue lengths.
- Introduce adaptive mutation step-size control.
- Extend optimization to multiple traffic intersections.
- Explore real-time traffic data integration.

## Project Type

Python | Data Analytics | Optimization Algorithm | Interactive Dashboard
