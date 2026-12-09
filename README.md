![](UTA-DataScience-Logo.png)

# Predicting the Price of Ames, Iowa

The goal of this project was to predict housing prices by comparing Ridge Regression and Gradient Boosting Regressor models using a small housing market dataset sourced from Kaggle.

## Overview

Using the Ames, Iowa Housing Dataset, I had the opportunity to clean and analyze a dataset, and then with a target variable of housing prices in mind, train a model to predict what housing prices would be based a number of features. The entire process felt very straight forward aside from some decision making regarding what to do with missing values, what type of model to use and what model would give the most accurate training and test results. Ridge Regression and Gradient Boosting Regressor were the final models decided to be used and were the results of each compared against each other. Results found that Ridge Regression slightly over-performed the GBR model, although both held close to the prediction line used. Training time difference was massive, with Ridge training 7 seconds faster. The Gradient Boosting model likely struggled due to the large amount of hot one encoding (79 to over 270 features).

## Summary of Workdone

Include only the sections that are relevant an appropriate.

### Data

The Data used was housing dataset. Available for use was a test and training sets, with a split of 75% for training and 25% for testing. The dataset included features that had affects on price levels such as Year Built, Brick Faced Exterior, Abnormal Sales. The size of the total dataset is 2930 observations and 82 Features.

#### Preprocessing / Clean up

Two features, Pool Quality and Basement Quality have a large number of missing values. To deal with this, using feature engineering "None" is put in place. This is because "NaN" for pool or basements would likely mean no pool or basement and would act as a penalty on the price. For any features that had missing mathematical data but the data has to exist, such a Lot Frontage, median values were substituted for "NaN" value. Some of the features had numerical features tied to the absence of that feature, and 0 was used to fill this in.

#### Data Visualization

<img width="626" height="485" alt="image" src="https://github.com/user-attachments/assets/0ddf8f5c-3320-4435-be36-83113aa34116" />


### Problem Formulation

* Define:
  * Input / Output
  * Models
    * Describe the different models you tried and why.
  * Loss, Optimizer, other Hyperparameters.

### Training

* Describe the training:
  * How you trained: software and hardware.
  * How did training take.
  * Training curves (loss vs epoch for test/train).
  * How did you decide to stop training.
  * Any difficulties? How did you resolve them?

### Performance Comparison

* Clearly define the key performance metric(s).
* Show/compare results in one table.
* Show one (or few) visualization(s) of results, for example ROC curves.

### Conclusions

* State any conclusions you can infer from your work. Example: LSTM work better than GRU.

### Future Work

* What would be the next thing that you would try.
* What are some other studies that can be done starting from here.

## How to reproduce results

* In this section, provide instructions at least one of the following:
   * Reproduce your results fully, including training.
   * Apply this package to other data. For example, how to use the model you trained.
   * Use this package to perform their own study.
* Also describe what resources to use for this package, if appropirate. For example, point them to Collab and TPUs.

### Overview of files in repository

* Describe the directory structure, if any.
* List all relavent files and describe their role in the package.
* An example:
  * utils.py: various functions that are used in cleaning and visualizing data.
  * preprocess.ipynb: Takes input data in CSV and writes out data frame after cleanup.
  * visualization.ipynb: Creates various visualizations of the data.
  * models.py: Contains functions that build the various models.
  * training-model-1.ipynb: Trains the first model and saves model during training.
  * training-model-2.ipynb: Trains the second model and saves model during training.
  * training-model-3.ipynb: Trains the third model and saves model during training.
  * performance.ipynb: loads multiple trained models and compares results.
  * inference.ipynb: loads a trained model and applies it to test data to create kaggle submission.

* Note that all of these notebooks should contain enough text for someone to understand what is happening.

### Software Setup
* List all of the required packages.
* If not standard, provide or point to instruction for installing the packages.
* Describe how to install your package.

### Data

* Point to where they can download the data.
* Lead them through preprocessing steps, if necessary.

### Training

* Describe how to train the model

#### Performance Evaluation

* Describe how to run the performance evaluation.


## Citations

* Provide any references.







