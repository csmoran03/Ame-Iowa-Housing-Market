![](UTA-DataScience-Logo.png)

# Predicting the Price of Ames, Iowa

The goal of this project was to predict housing prices by comparing Ridge Regression and Gradient Boosting Regressor models using a small housing market dataset sourced from Kaggle.

## Overview

Using the Ames, Iowa Housing Dataset, I had the opportunity to clean and analyze a dataset, and then with a target variable of housing prices in mind, train a model to predict what housing prices would be based a number of features. The entire process felt very straight forward aside from some decision making regarding what to do with missing values, what type of model to use and what model would give the most accurate training and test results. Ridge Regression and Gradient Boosting Regressor were the final models decided to be used and were the results of each compared against each other. Results found that Ridge Regression slightly over-performed the GBR model, although both held close to the prediction line used. Training time difference was massive, with Ridge training 7 seconds faster. The Gradient Boosting model likely struggled compared to the other model due to the large amount of hot one encoding (79 to over 270 features).

## Summary of Workdone


### Data

The Data used was housing dataset. Available for use was a test and training sets, with a split of 75% for training and 25% for testing. The dataset included features that had affects on price levels such as Year Built, Brick Faced Exterior, Abnormal Sales. The size of the total dataset is 2930 observations and 82 Features.

#### Preprocessing / Clean up

Two features, Pool Quality and Basement Quality have a large number of missing values. To deal with this, using feature engineering "None" is put in place. This is because "NaN" for pool or basements would likely mean no pool or basement and would act as a penalty on the price. For any features that had missing mathematical data but the data has to exist, such a Lot Frontage, median values were substituted for "NaN" value. Some of the features had numerical features tied to the absence of that feature, and 0 was used to fill this in.

#### Data Visualization

<img width="626" height="485" alt="image" src="https://github.com/user-attachments/assets/0ddf8f5c-3320-4435-be36-83113aa34116" />

<img width="508" height="456" alt="image" src="https://github.com/user-attachments/assets/98c9c946-a071-4607-807b-0be1d10a1441" />



As detailed in the visualization provided, there is a clear right side skew to the data. Outliers shown on the box and whisker plot were kept to allow the model to account for real world possibilities. Standardization was used to move the right skew to a more normal bell curve. The first was logarithmic standardization (np.log1p) and then hot-one encoding was used to turn some of the categorical text variables into binary numbers.

### Problem Formulation

The inputs for this would be the features related to home values. Key features such as Year Built, Overall Quality, Specific Neighborhood and Grade of Living Area drove value up, while other features such as houses built in Agricultural zones, houses in the Meadow Village neighborhood and abnormal sales would bring the price down. The output was the predicted sales prices. Two models chosen, Ridge Regression and Gradient Boost Regressor are the chosen models for a few reasons. Given the amount of noise caused by the hot-one encoding used, linear regression would not handle this well and lots of overfitting would happen. Ridge was chosen since an L2 penalty is applied shrinking the less important features. GBR was used as the more advanced alternative to ridge regression that can use non-linear patterns more effectively. By using both of these models, you get a bigger picture from both the complexity of the GBR and the simplicity of the more linear ridge model. 

### Training

Training duration was different between the two models used. 0.03 seconds vs 7.31 seconds (Ridge vs GBR). Loss was different for each model as well. GBR was found to have a pretty aggressive drop in loss as the first 50 or so trees are made, but this plateaus as the model learns. Ridge does not use epochs. An unforeseen difficulty came from the Hot-One encoding used earlier, as this blew up the number of features from about 79 to over 270. This is why Ridge Regression was used. It's primary purpose was to act as a baseline compared to the more complex GBR.

### Performance Comparison

Two metrics are used as performance metrics: RMSE (log scaled) and R-squared. For the RMSE, the lower the number the better. The closer to 1, the better for R-squared and closer to 0 means the model was not useful in predicting the price. 

<img width="1390" height="590" alt="image" src="https://github.com/user-attachments/assets/e1ebadca-d6ae-47a8-a317-1ef5117ea7a8" />


### Conclusions

For the prediction that was attempted, Ridge Regression is better than GBR. Gradient Boosting was slower to train, and had slightly worse results than Ridge. A key takeaway is that while Ridge is more optimal, this does not mean that Gradient Boosting is entirely unusable for this use case, and may even be good for comparison.

### Future Work

The dataset used was a rather small sample. Ames, Iowa is not a large city when you consider metrics like population or even total mileage size. Moving forward, using a dataset from a larger city from a different state to further test the model, could provide a different spread of real estate pricing. Not only this, but certain cities/states would have more different common features than Ames. A city/state with a warmer year round climate might be more likely to have houses with pools, which directly affects real estate price values and subsequently the model itself. 

## How to reproduce results

No specialized hardware is required to reproduce the results of this project. A simple python environment such as Google Colab is enough to get the results. A few different libraries are required such as `numpy`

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

The data used for this was found on Kaggle:
https://www.kaggle.com/datasets/marcopale/housing 

When visiting the link provided, there is a download button on the page that provides the option to download the dataset as a zip file. After extracting the zip file to a chosen path on their machine, one will have access to the total dataset as well as training/test/target files.

There is a variety of other download options available if extracting a zip file is not the preferred option.

### Training

* Describe how to train the model

#### Performance Evaluation

* Describe how to run the performance evaluation.


## Citations

* Provide any references.







