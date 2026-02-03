#!/usr/bin/env python
# coding: utf-8

# # Solar Power Generation – Exploratory Data Analysis (EDA)
# ## Project: Solar Energy Production Analysis
# 
# ## Dataset Size: 2,920 Records
# **Number of Columns: 10**
# - This is a detailed Exploratory Data Analysis (EDA) to understand how environmental factors influence solar power generation. The insights from this analysis will help in building accurate regression models.
# 
# **Type of Problem**
# - Regression Problem (Target variable is continuous)
# 
# **Target Variable**
# - power-generated (Energy produced in Joules for each 3-hour interval)
# 
# 

# ## Import Libraries

# In[1]:


# Basic libraries
import pandas as pd
import numpy as np


# In[2]:


# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns


# **Explanation :**
# 
# - pandas and numpy are used for data handling
# - matplotlib and seaborn are used for visualization

# ## Load Dataset

# In[3]:


df = pd.read_csv('solarpowergeneration.csv')
df.head()


# **Explanation :**
# - This step loads the dataset into a pandas DataFrame so that we can perform analysis and preprocessing.

# ## Basic Understanding of the Dataset
# 
# We begin by understanding the structure of the dataset:
# 
# - First few rows
# - Shape of the dataset
# - Column names

# In[4]:


print("First 5 Rows:")
display(df.head())


# In[5]:


print("\nDataset Shape:", df.shape)


# **Explanation :**
# 
# - shape shows number of rows and columns.
# - Columns.tolist() shows columns names at this dataset.

# ## Dataset Information & Statistical Summary

# In[6]:


print("Dataset Info:\n")
df.info()


# In[7]:


print("\nStatistical Summary:\n")
df.describe()


# **Explanation :**
# 
# 
# - info() gives data types and null values
# - describe() provides statistical summary of numerical features

# ## TARGET VARIABLE IDENTIFICATION

# In[8]:


# Target column description
df['power-generated'].describe()


# **Explanation :**
#  - statistical summary of Target variable 

# ## MISSING VALUE ANALYSIS

# In[9]:


df.isnull().sum()


# **Explanation :** 
# - This step identifies missing values in each column.
# - So, the average-wind-speed column have one missing value.

# ## Missing Value Treatment (Numerical Column)

# In[10]:


# Replace missing value using median
df['average-wind-speed-(period)'] = df['average-wind-speed-(period)'].fillna(df['average-wind-speed-(period)'].median())
df.isnull().sum()


# **Explanation:**
# 
# - The column contains numerical values
# - Median is used to avoid the effect of outliers
# - The missing value is replaced safely

# ## Duplicate Records Check

# In[11]:


df.duplicated().sum()


# In[12]:


df.drop_duplicates(inplace=True)
df.drop_duplicates()


# **Explanation :** 
# - Duplicate rows can bias the analysis. Hence, they are removed if found.

# ## Univariate Analysis
# **Histogram + KDE Plot (Numerical Features)**

# In[13]:


# Select only numerical columns
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in df.columns:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.show()


# **Explanation :** 
# - Histogram with KDE shows data distribution, skewness, and spread of each feature.

# ## Box Plot (Numerical Features)

# In[14]:


for col in df.columns:
    plt.figure()
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()


# **Explanation:**
# - Box plots highlight median, quartiles, and presence of outliers.

# ## Count Plot (Sky Cover)

# In[15]:


# Mapping for sky_cover categories
sky_labels = {
    0: 'Clear',
    1: 'Mostly Clear',
    2: 'Partly Cloudy',
    3: 'Mostly Cloudy',
    4: 'Overcast'
}

plt.figure(figsize=(7,5))
ax = sns.countplot(x='sky-cover', data=df)

plt.title('Sky Cover Distribution')
plt.xlabel('Sky Cover')
plt.ylabel('Count')

# Add category name + count on each bar
for p in ax.patches:
    category = int(p.get_x() + p.get_width() / 2)
    count = int(p.get_height())
    label = sky_labels.get(category, '')
    
    ax.annotate(
        f'{label}\n({count})',
        (p.get_x() + p.get_width() / 2., p.get_height()),
        ha='center',
        va='bottom',
        fontsize=10
    )

plt.show()


# **Explanation:** 
# - Count plots show the frequency of observations in each category.

# ## Numerical Feature Distribution

# In[16]:


df.hist(figsize=(12,10))
plt.show()


# **Explanation:**
# - Histograms show how numerical features are distributed and help detect skewness or anomalies.

# ## Bivariate Analysis

# **Numerical Feature vs Target (Scatter Plots)**

# In[17]:


num_features = df.drop('power-generated', axis=1).columns


for col in num_features:
 plt.figure()
 sns.scatterplot(x=df[col], y=df['power-generated'])
 plt.title(f'{col} vs Power Generated')
 plt.xlabel(col)
 plt.ylabel('Power Generated')
 plt.show()


# **Explanation:**
# - Scatter plots show how each numerical feature individually affects the target variable and help identify linear or non-linear relationships.

# ## Categorical-like Feature vs Target (Box Plots)

# In[18]:


sns.boxplot(x='sky-cover', y='power-generated', data=df)
plt.title('Sky Cover vs Power Generated')
plt.show()


# **Explanation:**
# - Box plots help compare how power generation varies across different sky cover levels.

# ## Multivariate Analysis

# **Correlation Heatmap**

# In[19]:


plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()


# **Explanation:** 
# - This heatmap shows the strength and direction of relationships among features.

# ## Skewness Analysis of Numerical Features

# **Calculate Skewness for All Features**

# In[20]:


df.skew()


# **Explanation:**
# 
# - Skewness measures the asymmetry of a data distribution
# - A value close to 0 indicates a symmetric distribution
# - Positive skew → long right tail
# - Negative skew → long left tail

# ## Identify Highly Skewed Features

# In[21]:


df.skew()[ (df.skew() > 0.5) | (df.skew() < -0.5) ]


# **Explanation:**
# 
# - Features with skewness greater than +0.5 or less than −0.5 are considered highly skewed
# - These features may negatively affect regression models
# - Such features often require transformation (log, square root, etc.)

# ## Extract Names of Skewed Columns

# In[22]:


skewed_col=df.skew()[ (df.skew() > 0.5) | (df.skew() < -0.5) ].index.tolist()
skewed_col


# **Explanation:**
# 
# - This step stores the names of skewed columns in a list
# - Makes it easier to apply transformations programmatically

# ## Value Distribution of Skewed Features

# In[23]:


for  k in skewed_col:
    print(df[k].value_counts())


# **Explanation:**
# 
# - Displays the frequency of values for each skewed feature
# - Helps understand data imbalance and distribution patterns
# - Useful for deciding the right transformation technique

# ## Outlier Detection

# **Boxplots for All Numerical Features**

# In[24]:


plt.figure(figsize=(15,6))
df.boxplot(rot=90)
plt.title('Boxplot for Outlier Detection')
plt.show()


# **Explanation:** 
# - This visualization helps detect extreme values (outliers) across all numerical features.

# ## IQR Method (Numerical Detection)

# In[25]:


Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1


outliers = ((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR)))
outliers.sum()


# **Explanation:** 
# - The IQR method numerically identifies how many outliers exist in each feature.

# ### Feature Selection

# ##### correlation-based selection

# In[26]:


corr=df.corr()
target_corr=corr['power-generated'].sort_values(ascending=True)
print(target_corr)


# #### Positive correlation--- as feature increases,power-generated increases
# #### negative correlation--- as feature increases,power-generated decreases
# #### Higher absolute value--- stronger relationship

# In[27]:


selected_features=target_corr[abs(target_corr)>0.1].index.tolist()
selected_features.remove('power-generated')


# ## Key Insights

# - Environmental factors influence solar power generation
# - Some variables show strong correlation with target
# - Dataset is clean and suitable for regression modeling

# ## Conclusion

# - EDA helped us understand data quality, distributions, and relationships. The dataset is now ready for model building and evaluation.

# # Solar Power Generation---Model Buliding

# #### Define Features(x) and target (y)

# In[28]:


x=df[selected_features]
y=df['power-generated']


# ###### x---all columns except power-generated
# ###### y---only power generated

# In[29]:


#### importing the requieded labraries
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# #### Required libraries are imported to provide tools for buliding machine learning models efficiently

# ### Train-Test Split

# In[30]:


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


# ##### Train-test split divides the dataset into training and testing subsets to evaluate a model performance on unseen data.

# ### StandardScaler

# In[31]:


scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)


# ### LinearRegression

# In[32]:


lr=LinearRegression()
lr.fit(x_train_scaled,y_train)


# ### prediction

# In[33]:


y_pred=lr.predict(x_test_scaled)


# ### Model Evaluation

# In[34]:


lr_r2=r2_score(y_test,y_pred)
lr_rmse=np.sqrt(mean_squared_error(y_test,y_pred))


# In[35]:


print('R2 score : ',lr_r2)
print('MAE  : ',mean_absolute_error(y_test,y_pred))
print('RMSE :',lr_rmse)


# ### Coefficient Interpretation

# In[36]:


coef_df=pd.DataFrame({
    'Feature': x.columns,
    'Coefficient': lr.coef_
})
coef_df


# ##### Each coefficient shows the change in solar power generation for a 1-unit increase in that features,keeping all other features constant

# ##### coef_ effect of feature on target

# ##### distance-to-solar-noon → −6686.40,  Largest magnitude → most influential feature as times moves away from solar noon power drops sharply
# ##### Higher humidity → lower solar irradiance
# ##### More cloud cover → less sunlight reaches panels
# ##### Higher temperature → panel efficiency decreases
# 
# 

# ## Lasso Model

# ### Train  Lasso model

# In[37]:


lasso=Lasso(alpha=0.01)
lasso.fit(x_train_scaled,y_train)


# #### Coefficients and feature Selection

# In[38]:


lasso_coef=pd.DataFrame({
    'Feature':x.columns,
    'Coefficient':lasso.coef_
})


# In[39]:


selected_features = lasso_coef[lasso_coef['Coefficient'] != 0]
selected_features


# ##### Zero coefficients → dropped features
# ##### Non-zero → important features

# ### Model Evaluation

# In[40]:


y_pred=lasso.predict(x_test_scaled)


# In[41]:


print('R2:',r2_score(y_test,y_pred))
print('RMSE:',np.sqrt(mean_squared_error(y_test,y_pred)))


# ##### Choosing Alpha
# ##### Low alpha-- behaves like Linear Regression
# ##### High alpha-- more coefficient=0

# ### GridSearch

# In[42]:


from sklearn.model_selection import GridSearchCV


# In[43]:


params={'alpha':[0.001,0.01,0.1,1]}
lasso_cv=GridSearchCV(
    Lasso(),params,cv=5,scoring='r2'
)
lasso_cv.fit(x_train_scaled,y_train)
lasso_cv.best_params_


# In[44]:


best_alpha=lasso_cv.best_params_['alpha']
lasso_final=Lasso(alpha=1)
lasso_final.fit(x_train_scaled,y_train)


# In[45]:


y_pred_final=lasso_final.predict(x_test_scaled)


# In[46]:


lasso_r2=r2_score(y_test,y_pred_final)
lasso_rmse=np.sqrt(mean_squared_error(y_test,y_pred_final))


# In[47]:


print(' Final R2:',lasso_r2)
print(' FinalRMSE:',lasso_rmse)


# In[48]:


final_lasso_coef=pd.DataFrame({
    'Feature':x.columns,
    'Coefficient':lasso_final.coef_
})


# In[49]:


final_selected_features = final_lasso_coef[final_lasso_coef['Coefficient'] != 0]
final_selected_features


# ###### After tuning the hyperparameter using Gridsearchcv,the optimal alpha value was found to be 1.
# The final Lasso model was retrained using this alpha,evaluated on test data,and important features were selected based on non-zero coefficient.

# ## Ridge Model

# #### train Ridge model

# In[50]:


ridge=Ridge(alpha=0.01)
ridge.fit(x_train_scaled,y_train)


# #### Predict and Evaluate

# In[51]:


y_pred=ridge.predict(x_test_scaled)


# In[52]:


print('R2:',r2_score(y_test,y_pred))
print('RMSE:',np.sqrt(mean_squared_error(y_test,y_pred)))


# ### Hyperparameter tuning using GridsearchCV

# In[53]:


params={'alpha':[0.01,0.1,1,10,100]}
ridge_cv=GridSearchCV(
    Ridge(),
    params,cv=5,
    scoring='r2'
)


# ##### Explanation
# Tries different alpha values
# 
# Uses 5-fold cross-validation
# 
# Selects best based on R²

# In[54]:


ridge_cv.fit(x_train_scaled,y_train)


# In[55]:


best_alpha=ridge_cv.best_params_['alpha']


# In[56]:


print('Best alpha:',best_alpha)


# ### Train Final Ridge model

# In[57]:


ridge_final=Ridge(alpha=best_alpha)
ridge_final.fit(x_train_scaled,y_train)


# ### Final evaluation

# In[58]:


y_pred_final=ridge_final.predict(x_test_scaled)


# In[59]:


ridge_r2=r2_score(y_test,y_pred_final)
ridge_rmse=np.sqrt(mean_squared_error(y_test,y_pred_final))


# In[60]:


print(' Final R2:',ridge_r2)
print('Final RMSE:',ridge_rmse)


# ### Interprest Ridge Coefficients

# In[61]:


ridge_coef = pd.DataFrame({
    'Feature': x_train.columns,
    'Coefficient':ridge_final.coef_
})

ridge_coef


# #### Ridge regression was used to handle multicollinearity by shrinking coefficients
# #### using L2 regularization while retaining all features,resulting in a stable and relible
# ####  predictive model.'
# 

# ## Decision Tree

# #### Train model

# In[62]:


dt=DecisionTreeRegressor(random_state=40)
dt.fit(x_train,y_train)


# #### Predict

# In[63]:


y_pred=dt.predict(x_test)


# #### Evaluate model

# In[64]:


print('R2:',r2_score(y_test,y_pred))
print('RMSE:',np.sqrt(mean_squared_error(y_test,y_pred)))


# ### Hyperparameter tuning 

# In[65]:


params={
    'max_depth':[3,5,10,20,None],
    'min_samples_split':[2,5,10],
    'min_samples_leaf':[1,2,4]
}
dt_cv=GridSearchCV (
    DecisionTreeRegressor(random_state=40),
    params,
    cv=5,
    scoring='r2'
)


# In[66]:


dt_cv.fit(x_train,y_train)


# In[67]:


best_dt=dt_cv.best_estimator_


# ### Final Decision Tree evaluation

# In[68]:


y_pred_final=best_dt.predict(x_test)


# In[69]:


dt_r2=r2_score(y_test,y_pred_final)
dt_rmse=np.sqrt(mean_squared_error(y_test,y_pred_final))


# In[70]:


print(' Final R2:',dt_r2)
print('Final RMSE:',dt_rmse)


# In[71]:


dt_importance=pd.DataFrame({
    'Feature':x_train.columns,
    'importance':best_dt.feature_importances_}).sort_values(by='importance',ascending=False)
dt_importance


# ##### Decision Tree regression was implemented to capture non_linear relationships in the data.After hyperparameter tuning,the model improved predictive performance and identified the most influential features using feature importance scores'.

# ## Random Forest

# In[72]:


rf=RandomForestRegressor(n_estimators=200,random_state=40)
rf.fit(x_train,y_train)


# #### Explanation
# ###### n_estimators: number of trees
# ###### No scaling
# ###### Each tree learns different patterns

# ## Evaluate Random Forest

# In[73]:


y_pred=rf.predict(x_test)


# In[74]:


rf_r2=r2_score(y_test,y_pred)
rf_rmse=np.sqrt(mean_squared_error(y_test,y_pred))


# In[75]:


print("Random Forest R²:", rf_r2)
print("Random Forest RMSE:", rf_rmse)


# ### Hyperparameter Tuning

# In[76]:


param_grid={
    'n_estimators':[100,200],
    'max_depth':[None,5,10],
    'min_samples_split':[2,5],
    'min_samples_leaf':[1,2]
}


# In[77]:


rf_gs=GridSearchCV(
    RandomForestRegressor(random_state=40),
    param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)
rf_gs.fit(x_train,y_train)


# In[78]:


best_rf=rf_gs.best_estimator_
print('Best RF parameters:',rf_gs.best_params_)


# #### Hyperparameter tuning slightly improved the random forest model and helped reduce overfittig,resulting in stable and reliable perfomance.

# ### Evaluate Tuned 

# In[79]:


y_pred=best_rf.predict(x_test)


# In[80]:


rf_r2=r2_score(y_test,y_pred)
rf_rmse=np.sqrt(mean_squared_error(y_test,y_pred))


# In[81]:


print("Random Forest R²:", rf_r2)
print("Random Forest RMSE:", rf_rmse)


# ### Feature importance

# In[82]:


feature_importance = pd.DataFrame({
    'Feature': x_train.columns,
    'Importance': best_rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

feature_importance


# ###### Higher value → more influence on prediction
# ###### Different from coefficients

# #### Random Forest performed best by handling non_linear patterns and reducing overfitting,resulting in higher R2 and lower error compared to other model

# ### Model comparison Table

# In[83]:


comparison = pd.DataFrame({
    'Model': [
        'Linear Regression',
        'Lasso Regression',
        'Ridge Regression',
        'Decision Tree',
        'Random Forest'
    ],
    'R2 Score': [
        lr_r2,
        lasso_r2,
        ridge_r2,
        dt_r2,
        rf_r2
    ],
    'RMSE': [
        lr_rmse,
        lasso_rmse,
        ridge_rmse,
        dt_rmse,
        rf_rmse
    ]
})

comparison


# ### Model comparison plot(R2 Score)

# In[84]:


plt.figure()
plt.bar(comparison['Model'], comparison['R2 Score'])
plt.xlabel('Models')
plt.ylabel('R² Score')
plt.title('Comparison of Regression Models')
plt.xticks(rotation=30)
plt.show()


# ### model selection criteria

# Highest R² score
# 
# Lowest RMSE
# 
# Generalization ability
# 
# Model robustness

# ### Final Model Selection

# Random Forest Regression was selected as the best model because it achieved the highest R² score and lowest RMSE compared to all other models. It effectively captured non-linear relationships and handled multicollinearity without requiring feature scaling.

# After evaluating five regression models using R² and RMSE on the test dataset, Random Forest Regression demonstrated superior performance due to its ability to capture complex patterns and reduce overfitting through ensemble learning.”

# “Among the five regression models evaluated, Random Forest Regression was chosen as the best-performing model as it provided the highest predictive accuracy and the lowest prediction error.”

# ### Model Deployment

# In[87]:


import pickle


# In[88]:


file='Power.pkl'


# In[90]:


pickle.dump(rf,open(file,'wb'))


# In[ ]:




