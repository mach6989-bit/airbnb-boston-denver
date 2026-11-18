# Airbnb Price Analysis – Boston and Denver

## Abstract

This project analyzes and predicts Airbnb prices using statistics and machine learning, building on previous work by [David Mulas Zelenskaya](https://github.com/davidmulss/Individual_project) focusing on Boston. I analyzed Boston Airbnb data with Denver, Colorado, through September 2026 Inside Airbnb data. This property-related and machine learning analysis can be used to compare both cities. The analysis highlights that Boston has a greater median price ($252.00) than Denver ($160.81). Multiple Linear Regression produced a lower RMSE than Random Forest for both cities.

---

## Visualizations and Analysis

### Graph 1 – Airbnb prices

Here we can compare the general price distributions for Airbnb properties in Boston and Denver.

![Graph 1](figures/graph1.png)

As shown, Boston has a greater median price ($252.00) than Denver ($160.81), there’s also a greater interquartile range in Boston so there is more variability in the price of properties. Overall, it’s generally easier for travelers to find more affordable housing in Denver compared to in Boston. Examining the distribution gives a more informative overview of price points than simply looking at the mean.

### Graph 2 – Price by Property Type

Below is a comparison of median prices for property types in Boston and Denver.

![Graph 2](figures/graph2.png)

Hotel rooms have the highest median price in both cities. Private rooms are considerably more affordable. Boston properties have a median price of $296.30 for full homes, compared to a Denver median price of $171.84, that’s a $124.46 difference. Therefore, median prices vary depending on property type in both cities. Travelers can get a lot of cost savings by opting for private rooms rather than full home properties in either city.

### Graph 3 – Feature Importance

This visualization provides an indication of the relative importance of different features for the Random Forest models constructed for Boston and Denver.

![Graph 3](figures/graph3.png)

Across both cities, ‘accommodates’ and ‘number of reviews’ were identified as the most important property attributes, with Boston and Denver values of 0.397 and 0.349, and 0.346 and 0.339. These two attributes combined were responsible for nearly 74.6% and 68.5% of total feature importance for Boston and Denver, respectively. Unlike Boston (0.084), Denver places more emphasis on bedroom numbers (0.200). This shows what aspects of property data were mainly used to generate predictions. However, feature importance shows which features are important to the model, but it doesn't determine cost itself.

### Graph 4 – Machine Learning Models

The graph below shows the test data Root Mean Squared Error (RMSE) for Linear Regression and Random Forest models for Boston and Denver.

![Graph 4](figures/graph4.png)

RMSE measures prediction error while giving more weight to larger errors. Lower values indicate increased prediction accuracy in terms of RMSE. Linear Regression performed slightly better on the test data in terms of RMSE than Random Forest in both cities, with Boston achieving $177.32 compared to $184.82 and Denver attaining $136.96 compared to $141.12. This is of interest as in the initial Boston project, it was found that Random Forest outperformed Linear Regression. Given that our data cut was from a different point in time, and fewer fundamental property features were analyzed, this indicates that more sophisticated machine learning models are not guaranteed to surpass linear models, depending on data and feature selection.

---

## Methodology and Math

Python was used along with Pandas, Matplotlib, Seaborn and Scikit-learn to analyze the data:

1. **Data Extraction and Preparation** – Boston and Denver Airbnb property data was extracted for September 19 and 25, 2026, respectively, from Inside Airbnb. Text-format price data was converted to numerical float form. Records with blank or non-positive prices were deleted. To avoid extreme outlier impacts, properties with prices exceeding $1,500 were also omitted.

2. **Feature Identification** – I analyzed 5 easily interpretable property features available in both cities: number of guests (`accommodates`), bedrooms, beds, number of reviews (`number_of_reviews`) and property type (`room_type`). During data preparation, missing bedroom and bed values were replaced with medians derived from the training data. Additionally, room type underwent one-hot encoding.

3. **Model Building and Assessment** – Boston and Denver data was divided into training (80%) and test (20%) sets (`random_state=42`). Multiple Linear Regression and Random Forest Regression (`n_estimators=100`, `random_state=42`) were developed for each city. Model out-of-sample prediction performance was assessed using Mean Absolute Error (MAE), RMSE and R².

### Mathematical Equations

**Multiple Linear Regression:**

$$
\hat{y} = \beta_0 + \beta_1 x_1 + \cdots + \beta_p x_p
$$

This equation determines an estimated property price ($\hat{y}$) based on a weighted sum of property features ($x_1, \ldots, x_p$) and an intercept ($\beta_0$).

**Mean Absolute Error (MAE):**

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

This provides the mean of the absolute value of the difference between true and predicted property prices ($y_i$ and $\hat{y}_i$, respectively).

**Root Mean Squared Error (RMSE):**

$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

This tracks a model's prediction errors as MAE does, but big misses count much more.

---

## How to Execute

Below are the steps to execute this analysis on your computer:

1. Clone or download this repository:

```bash
git clone https://github.com/mach6989-bit/airbnb-boston-denver.git
cd airbnb-boston-denver
```

2. Install relevant libraries:

```bash
pip install -r requirements.txt
```

3. Execute the core analysis file:

```bash
python analysis.py
```

4. Examine the revised figures in the `figures/` sub-folder and also embedded within this README.

---

## Analysis Summary and Conclusions

- **Median property price:** Boston = $252.00; Denver = $160.81
- **Price Difference:** Boston was $91.19 (56.7% in relation to Denver) more expensive
- **Median Full Home Price:** Boston = $296.30; Denver = $171.84 ($124.46 difference)
- **Top Predictors:** ‘Accommodates’ and ‘number of reviews’ together accounted for 74.6% of total feature importance in Boston and 68.5% in Denver
- **Boston Model Performance:** Linear Regression (RMSE = $177.32, R² = 0.346) versus Random Forest (RMSE = $184.82, R² = 0.290)
- **Denver Model Performance:** Linear Regression (RMSE = $136.96, R² = 0.357) versus Random Forest (RMSE = $141.12, R² = 0.318)

### Conclusion

I independently used identical machine learning analysis methods on Boston and Denver Airbnb data for September 2026. Even though Boston generally has more expensive properties, both cities showed similar property price trends for several room types. On top of this, there were similarities in the most significant property predictors. The test data analysis did show that Linear Regression provided a lower RMSE than Random Forest for both cities. Compared to the initial Boston project, the conclusions about machine learning model performance can vary depending on data and feature selection. It shows that more advanced machine learning techniques aren’t always superior to basic, more fundamental linear models. Although this analysis focused on a limited range of basic property features, other factors like neighborhoods and property amenities can influence property prices, but these were not analyzed.

---

## References

- **Original Boston Project:** [David Mulas Zelenskaya’s Boston Airbnb Repository](https://github.com/davidmulss/Individual_project)
- **Inside Airbnb Data:** [Inside Airbnb: Get the Data](https://insideairbnb.com/get-the-data/)
- Boston Data: September 19, 2026 cut - `listings.csv.gz`
- Denver Data: September 25, 2026 cut - `listings.csv.gz`
