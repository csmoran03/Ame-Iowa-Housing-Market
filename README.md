# Predicting the Price of Ames, Iowa

The goal of this project was to predict housing prices by comparing Ridge Regression and Gradient Boosting Regressor models using a small housing market dataset sourced from Kaggle.

## Overview

Using the Ames, Iowa Housing Dataset, I had the opportunity to clean and analyze a dataset, and then with a target variable of housing prices in mind, train a model to predict what housing prices would be based a number of features. The entire process felt very straight forward aside from some decision making regarding what to do with missing values, what type of model to use and what model would give the most accurate training and test results. Ridge Regression and Gradient Boosting Regressor were the final models decided to be used and were the results of each compared against each other. Results found that Ridge Regression slightly over-performed the GBR model, although both held close to the prediction line used. Training time difference was massive, with Ridge training 7 seconds faster. The Gradient Boosting model likely struggled compared to the other model due to the large amount of hot one encoding (79 to over 270 features).

## Summary of Workdone


### Data

The Data used was housing dataset. Available for use was a test and training sets, with a split of 75% for training and 25% for testing. The dataset included features that had affects on price levels such as Year Built, Brick Faced Exterior, Abnormal Sales. The size of the total dataset is 2930 observations and 82 Features.

#### Preprocessing / Clean up

* Missing data was mostly related to features that a particular house did not have, such as a basement or pool
* Theses values were replaced with "None", since the absence of the feature would be a penalty on price
* Some features such as `neighborhood` were hot one encoded, replacing string with binary for the model usuability


#### Data Visualization

<img width="626" height="485" alt="image" src="https://github.com/user-attachments/assets/0ddf8f5c-3320-4435-be36-83113aa34116" />

<img width="508" height="456" alt="image" src="https://github.com/user-attachments/assets/98c9c946-a071-4607-807b-0be1d10a1441" />



As detailed in the visualization provided, there is a clear right side skew to the data. Outliers shown on the box and whisker plot were kept to allow the model to account for real world possibilities. Standardization was used to move the right skew to a more normal bell curve. The first was logarithmic standardization (np.log1p) and then hot-one encoding was used to turn some of the categorical text variables into binary numbers.

### Problem Formulation

The inputs for this would be the features related to home values. Key features such as Year Built, Overall Quality, Specific Neighborhood and Grade of Living Area drove value up, while other features such as houses built in Agricultural zones, houses in the Meadow Village neighborhood and abnormal sales would bring the price down. The output was the predicted sales prices. Two models chosen, Ridge Regression and Gradient Boost Regressor are the chosen models for a few reasons. Given the amount of noise caused by the hot-one encoding used, linear regression would not handle this well and lots of overfitting would happen. Ridge was chosen since an L2 penalty is applied shrinking the less important features. GBR was used as the more advanced alternative to ridge regression that can use non-linear patterns more effectively. By using both of these models, you get a bigger picture from both the complexity of the GBR and the simplicity of the more linear ridge model. 

### Training

Training duration was different between the two models used. 0.03 seconds vs 7.31 seconds (Ridge vs GBR). Loss was different for each model as well. GBR was found to have a pretty aggressive drop in loss as the first 50 or so trees are made, but this plateaus as the model learns. Ridge does not use epochs. An unforeseen difficulty came from the Hot-One encoding used earlier, as this blew up the number of features from about 79 to over 270. This is why Ridge Regression was used. It's primary purpose was to act as a baseline compared to the more complex GBR.

### Performance Comparison




## Model Performance Comparison

| Model | Configuration | RMSE (Log Scale / RMSLE) | R² (Explained Variance) | Training Time | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Ridge Regression (Baseline)** | `alpha=10.0` (L2 Regularization) | **0.0951** *(~9.5% avg. error)* | **0.9496** *(94.96%)* | **0.13 s** | **Winner:** Lowest error, handles 273 sparse features cleanly, and trains ~41x faster |
| **Gradient Boosting Regressor (Advanced)** | `n_estimators=200`, `learning_rate=0.05`, `max_depth=4` | 0.1038 *(~10.4% avg. error)* | 0.9401 *(94.01%)* | 5.33 s | Strong accuracy, but slightly overfits sparse one-hot categories and costs more compute |

### Key Findings
* **Accuracy:** Evaluated on an 80/20 split across 273 engineered features, **Ridge Regression** achieved an **8.4% lower error rate** and explained nearly **1% more price variance** than Gradient Boosting.
* **Sparsity & Generalization:** Ridge's L2 regularization penalizes noisy weights across the sparse one-hot encoded matrix, preventing the overfitting seen in tree-based splits.
* **Efficiency:** Ridge trained over **41x faster** than Gradient Boosting (`0.13s` vs. `5.33s`), making it the strongest choice for deployment.

### Visualizations
![Residual Plots](outputs/residuals_plot.png)
![Gradient Boosting Training Curve](outputs/training_curve.png)

Two metrics are used as performance metrics: RMSE (log scaled) and R-squared. For the RMSE, the lower the number the better. The closer to 1, the better for R-squared and closer to 0 means the model was not useful in predicting the price. 

<img width="1390" height="590" alt="image" src="https://github.com/user-attachments/assets/e1ebadca-d6ae-47a8-a317-1ef5117ea7a8" />


### Conclusions

For the prediction that was attempted, Ridge Regression is better than GBR. Gradient Boosting was slower to train, and had slightly worse results than Ridge. A key takeaway is that while Ridge is more optimal, this does not mean that Gradient Boosting is entirely unusable for this use case, and may even be good for comparison.

### Future Work

The dataset used was a rather small sample. Ames, Iowa is not a large city when you consider metrics like population or even total mileage size. Moving forward, using a dataset from a larger city from a different state to further test the model, could provide a different spread of real estate pricing. Not only this, but certain cities/states would have more different common features than Ames. A city/state with a warmer year round climate might be more likely to have houses with pools, which directly affects real estate price values and subsequently the model itself. 

## How to reproduce results

No specialized hardware is required to reproduce the results of this project. A simple python environment such as Google Colab is enough to get the results. A few different libraries are required such as `numpy`, `pandas`, and `scikit-learn` are required for various functions used in the model.

**To run the model:**
* Step One: Open a Google Colab or Jupyter Notebook Environment and load in the appropriate datasets. In this case `AmesHousing.csv`.
* Step Two: Execute the pipeline. In the `pipeline.ipynb` file, the total steps to building the model with notes is available to use with the dataset provided.
* Step Three: The run order will clean the data, as well as split the data into a split for training and testing, with final outputs being the RMSE and R-squared metrics as well as some visual representations of what is available.

**To apply the model to a different dataset:**
* Format the dataset to have the same headers as the original.
* Strict Preprocessing is necessary to the model working as prescribed. This keeps the outliers from being dropped, or observations with missing values from being dropped. You **must** apply the same function used in the original data.
* Matrix alignment is the last necessary step. A different dataset might have a different amount of features after hot-one encoding, and the new dataset must match the structure of the original training dataset structure.

### Overview of files in repository

**Files used:**
* AmesHousing.csv    This this the original dataset
* train.csv          Training split of 75%
* test.csv           Testing split of 25%
* pipeline.iypnb     The full workflow of building and running the model


### Software Setup

**Required Packages**

* Python (3.8 or higher) - Core language.
* pandas (1.2+) - For data manipulation, imputation, and DataFrame structures.
* numpy (1.19+) - For matrix algebra, array operations, and mathematical transformations.
* scikit-learn (0.24+) - For the machine learning models (Ridge, GradientBoostingRegressor), scaling (RobustScaler), and metric calculations.
* matplotlib (3.3+) - For static plotting and generating the loss curves.
* seaborn (0.11+) - For advanced statistical visualizations like the residual plots.
* jupyter - For executing the .ipynb notebook environment.

Google Colab is the recommended environment to be used for this project, as everything is pre-configured. This as well as ease of access and storage of the files.
### Data

The data used for this was found on Kaggle:
https://www.kaggle.com/datasets/marcopale/housing 

When visiting the link provided, there is a download button on the page that provides the option to download the dataset as a zip file. After extracting the zip file to a chosen path on their machine, one will have access to the total dataset as well as training/test/target files.

There is a variety of other download options available if extracting a zip file is not the preferred option.

### Training

1. Data Placement - With the environment setup ensure the files `test.csv` and `training.csv` are loaded in correctly.
2. Preprocessing and Feature engineering - Run the notebook from top to bottom while checking for potential errors. There should not be any, but if running a different dataset they might be encountered.
3. Training the baseline - Run the models. Once these are ran, comparisons can begin with visualizations.

#### Citations


**Dataset**
* https://www.kaggle.com/datasets/marcopale/housing









