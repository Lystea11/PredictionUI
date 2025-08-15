import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

from google.colab import drive
drive.mount('/content/drive')

input_file = "/content/drive/MyDrive/Datasets/cleaned_real_estate_data.csv"
zip_file = "/content/drive/MyDrive/Datasets/uszips.csv"
city_file = "/content/drive/MyDrive/Datasets/uscities.csv"
cities_file = "/content/drive/MyDrive/Datasets/city_list.txt"
df = pd.read_csv(input_file)
zip_to_coordinate = pd.read_csv(zip_file)
city_center = pd.read_csv(city_file)
scale = 10**6

df_cities = pd.read_csv(cities_file, header=None, names=['city'])
city_center = df_cities.merge(city_center[['city', 'lat', 'lng']], left_on=['city'], right_on=['city'], how='left')
city_center = city_center.rename(columns={'lat':'center_lat', 'lng':'center_lng'})

zip_to_coordinate['zip_code'] = zip_to_coordinate['zip']
df['zip_code'] = df['zip_code'].astype(str).str.zfill(5)
zip_to_coordinate['zip_code'] = zip_to_coordinate['zip_code'].astype(str).str.zfill(5)

df = df.merge(zip_to_coordinate[['zip_code', 'lat', 'lng']], on='zip_code', how='left')

df = df.merge(city_center[['city', 'center_lat', 'center_lng']], on='city', how='left')

df.head(5)

df['prev_sold_date'] = pd.to_datetime(df['prev_sold_date'], errors='coerce')
df['days_from_sold'] = (pd.Timestamp.today() - df['prev_sold_date']).dt.days
df['log_price'] = np.log1p(df['price'])
zip_num_dict = df['zip_code'].value_counts().to_dict()
df['zip_freq'] = df['zip_code'].map(zip_num_dict)
city_num_dict = df['city'].value_counts().to_dict()
df['city_freq'] = df['city'].map(city_num_dict)
state_num_dict = df['city'].value_counts().to_dict()
df['city_freq'] = df['city'].map(city_num_dict)
city_median_price = df.groupby('city')['price'].median().reset_index()
city_median_price.columns = ['city', 'city_median_price']
df = df.merge(city_median_price, on='city', how='left')
city_median_sqft = df.groupby('city')['house_size'].median().reset_index()
city_median_sqft.columns = ['city', 'city_median_sqft']
df = df.merge(city_median_sqft, on='city', how='left')
state_median_price = df.groupby('state')['price'].median().reset_index()
state_median_price.columns = ['state', 'state_median_price']
df = df.merge(state_median_price, on='state', how='left')

df['total_rooms'] = df['bed'] + df['bath']
df['bed_to_bath_ratio'] = df['bed'] / df['bath']
df['house_to_lot_ratio'] = df['house_size'] / (df['acre_lot'] + 10)
df['city_price_per_sqft'] = df['city_median_price'] / df['city_median_sqft']
df['size_efficiency'] = df['house_size'] / (df['bed'] + df['bath'])

def haversine(row):
    if pd.isna(row['center_lat']) or pd.isna(row['center_lng']):
        return 0

    lat1, lng1 = np.radians(row['center_lat']), np.radians(row['center_lng'])
    lat2, lng2 = np.radians(row['lat']), np.radians(row['lng'])

    dlat = lat2 - lat1
    dlng = lng2 - lng1

    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    return 6371 * c

df['distance_to_center'] = df.apply(haversine, axis=1)

knn = KNeighborsRegressor(n_neighbors=3, weights='distance')
lin_reg_model = LinearRegression()
rfr = RandomForestRegressor(n_estimators=200, max_depth=25, max_features='sqrt', min_samples_split=5, min_samples_leaf=2
                            , n_jobs=-1, random_state=42, verbose=1)

check_cols = ['bed','bath','acre_lot','total_rooms', 'bed_to_bath_ratio', 'house_size', 'size_efficiency','house_to_lot_ratio', 'city_median_price', 'city_price_per_sqft', 'days_from_sold', 'zip_freq']
df = df.dropna(subset=check_cols)

X_all = df[['bed','bath','acre_lot','total_rooms', 'bed_to_bath_ratio', 'house_size', 'size_efficiency','house_to_lot_ratio', 'state_median_price','city_median_price', 'city_price_per_sqft', 'days_from_sold', 'zip_freq', 'city_freq', 'distance_to_center', 'lat', 'lng']]
y_all = df['log_price']
X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2)
y_pred = 0

def ConnectedModel():
    global y_pred
    X_geo_train = X_train[['lat', 'lng']]
    X_lin_train = X_train[['bed', 'bath', 'house_size', 'acre_lot', 'days_from_sold', 'zip_freq']]
    X_geo_test = X_test[['lat', 'lng']]
    X_lin_test = X_test[['bed', 'bath', 'house_size', 'acre_lot', 'days_from_sold', 'zip_freq']]

    knn.fit(X_geo_train, y_train)
    y_geo_train = knn.predict(X_geo_train)

    lin_reg_model.fit(X_lin_train, y_train)
    y_lin_train = lin_reg_model.predict(X_lin_train)

    y_geo_series = pd.Series(y_geo_train.ravel(), name='price_geo')
    y_lin_series = pd.Series(y_lin_train.ravel(), name='price_lin')
    Y_both = pd.concat([y_geo_series, y_lin_series], axis=1)

    combined_lin_model = LinearRegression()
    combined_lin_model.fit(Y_both, y_train)

    y_geo_pred = knn.predict(X_geo_test)
    y_lin_pred = lin_reg_model.predict(X_lin_test)
    y_geo_pred_series = pd.Series(y_geo_pred.ravel(), name='price_geo')
    y_lin_pred_series = pd.Series(y_lin_pred.ravel(), name='price_lin')
    Y_both_pred = pd.concat([y_geo_pred_series, y_lin_pred_series], axis=1)

    y_pred = combined_lin_model.predict(Y_both_pred)

def SingleForestRegressor():
    global y_pred
    rfr.fit(X_train, y_train)
    y_pred = rfr.predict(X_test)

rfr.fit(X_all, y_all)

def ReturnAllToNorm():
  global y_pred, y_train, y_test
  y_pred = np.expm1(y_pred)
  y_test = np.expm1(y_test)
  y_train = np.expm1(y_train)

#y_all_pred = lightgbm_model.predict(X_all)
#y_all_pred = np.expm1(y_all_pred)
#df['diff'] =( y_all_pred - df['price']) / df['price']
#sorted_all_difference = df.sort_values(by='diff', ascending=False)
#reverse_all_difference = df.sort_values(by='diff', ascending=True)
#best_deals = sorted_all_difference.iloc[:5]
#worst_deals = reverse_all_difference.iloc[:5]
#best_indices = best_deals.index
#best_real = df.loc[best_indices, 'price']
#worst_indices = worst_deals.index
#best_pred = y_all_pred[best_indices]
#worst_real = df.loc[worst_indices, 'price']
#worst_pred = y_all_pred[worst_indices]

#normalized_mae_test = mean_absolute_error(y_test, y_pred) / y_test.mean()
#accuracy_test = 100 - normalized_mae_test * 100

#plt.title('Predicted Price vs. Real Price (USD)')
#plt.xlabel("Real price (USD)")
#plt.ylabel("Predicted price (USD)")
#plt.scatter(y_test, y_pred, s=4, c='blue')
#plt.scatter(best_real, best_pred, s=6, c='green')
#plt.scatter(worst_real, worst_pred, s=6, c='red')
#plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
#plt.text(5*scale, 9.5*scale, f'Accuracy Test:{round(accuracy_test, 2)}', fontsize=12, color='red', ha='center', va='bottom')
#plt.show()

import joblib
from google.colab import files

joblib.dump(rfr, "rfr_model.pkl")

from sklearn.utils.validation import check_is_fitted

try:
    check_is_fitted(rfr)
    print("Model is fitted")
except:
    print("Model is NOT fitted")

files.download("rfr_model.pkl")