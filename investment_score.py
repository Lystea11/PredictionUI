import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
from datetime import datetime
import warnings; warnings.filterwarnings('ignore')
 
class RealEstateInvestmentScorer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_importance = None
 
    def load_and_preprocess_data(self, sample_size=50000):
        df = pd.read_csv(self.data_path)
        df = df.dropna(subset=['price', 'bed', 'bath', 'house_size'])
        df['acre_lot'] = df['acre_lot'].fillna(df['acre_lot'].median())
        df = df[(df['price'] > 0) & (df['house_size'] > 0) & (df['bed'] > 0) & (df['bath'] > 0)]
        df['price_per_sqft'] = df['price'] / df['house_size']
        df['house_to_lot_ratio'] = df['house_size'] / (df['acre_lot'] * 43560)
        df['lot_size_category'] = pd.cut(df['acre_lot'], [0, 0.25, 0.5, 1, 5, float('inf')], labels=['Small', 'Medium', 'Large', 'XLarge', 'Estate'])
        df['total_rooms'] = df['bed'] + df['bath']
        df['bed_to_bath_ratio'] = df['bed'] / (df['bath'] + 0.1)
        df['prev_sold_date'] = pd.to_datetime(df['prev_sold_date'], errors='coerce')
        current_date = datetime.now()
        df['years_since_sale'] = (current_date - df['prev_sold_date']).dt.days / 365.25
        df['has_previous_sale'] = df['prev_sold_date'].notna().astype(int)
        df['price_tier'] = pd.qcut(df['price'], 5, labels=['Budget', 'Economy', 'Mid', 'Premium', 'Luxury'])
        city_stats = df.groupby('city').agg({'price': ['mean', 'median', 'std'], 'price_per_sqft': ['mean', 'median'], 'house_size': 'mean'}).round(2)
        city_stats.columns = ['_'.join(col).strip() for col in city_stats.columns]
        df = df.merge(city_stats.reset_index(), on='city', how='left')
        df['price_vs_city_median'] = df['price'] / df['price_median']
        df['sqft_premium'] = df['price_per_sqft'] / df['price_per_sqft_median']
        self.df = df
        return df
 
    def create_investment_target(self):
        df = self.df
        df['value_score'] = 1 / df['sqft_premium']
        df['size_efficiency'] = df['house_size'] / (df['bed'] + df['bath'])
        price_percentile = df['price'].rank(pct=True)
        df['market_position_score'] = 1 - abs(price_percentile - 0.6)
        df['lot_value_score'] = np.log1p(df['acre_lot']) * df['house_to_lot_ratio']
        df['market_stability'] = 1 / (1 + df['price_std'] / df['price_mean'])
        components = ['value_score', 'size_efficiency', 'market_position_score', 'lot_value_score', 'market_stability']
        for comp in components:
            df[comp] = df[comp].replace([np.inf, -np.inf], np.nan).fillna(df[comp].median())
        for comp in components:
            col_min, col_max = df[comp].min(), df[comp].max()
            df[comp] = (df[comp] - col_min) / (col_max - col_min) if col_max != col_min else 0.5
        weights = [0.3, 0.2, 0.2, 0.15, 0.15]
        df['investment_score'] = sum(w * df[comp] for w, comp in zip(weights, components))
        df['investment_score'] = df['investment_score'].fillna(df['investment_score'].median())
        return df
 
    def prepare_features(self):
        df = self.df
        numerical_features = ['bed', 'bath', 'acre_lot', 'house_size', 'price_per_sqft', 'house_to_lot_ratio', 'total_rooms', 'bed_to_bath_ratio', 'years_since_sale', 'has_previous_sale', 'price_vs_city_median', 'sqft_premium', 'price_mean', 'price_median', 'house_size_mean']
        for col in numerical_features:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(df[col].median())
        categorical_features = ['state', 'lot_size_category', 'price_tier']
        X_num = df[numerical_features].fillna(0)
        X_cat = pd.DataFrame()
        for cat_feature in categorical_features:
            if cat_feature not in self.label_encoders:
                self.label_encoders[cat_feature] = LabelEncoder()
            X_cat[cat_feature] = self.label_encoders[cat_feature].fit_transform(df[cat_feature].astype(str))
        X = pd.concat([X_num, X_cat], axis=1)
        y = df['investment_score']
        self.feature_names = X.columns.tolist()
        return X, y
 
    def train_model(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        self.model = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_split=20, min_samples_leaf=10, random_state=42, n_jobs=-1)
        self.model.fit(X_train_scaled, y_train)
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        self.feature_importance = pd.DataFrame({'feature': self.feature_names, 'importance': self.model.feature_importances_}).sort_values('importance', ascending=False)
        self.metrics = {
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test)
        }
        return X_test, y_test, y_pred_test
 
    def predict_investment_score(self, property_data):
        if self.model is None: raise ValueError("Model not trained yet")
        return self.model.predict(self.scaler.transform([property_data]))[0]
 
    def get_top_opportunities(self, top_n=100):
        df = self.df.copy()
        X, _ = self.prepare_features()
        df['predicted_score'] = self.model.predict(self.scaler.transform(X))
        return df.nlargest(top_n, 'predicted_score')[['city', 'state', 'price', 'bed', 'bath', 'house_size', 'acre_lot', 'price_per_sqft', 'predicted_score']].round(4)
 
    def run_analysis(self):
        self.load_and_preprocess_data()
        self.create_investment_target()
        X, y = self.prepare_features()
        self.train_model(X, y)
        return self.get_top_opportunities()
 
if __name__ == "__main__":
    scorer = RealEstateInvestmentScorer("/Users/lysandrestone-bourgeois/Documents/HUVTSP/cleaned_real_estate_data.csv")
    top_opportunities = scorer.run_analysis()
    print(top_opportunities.head(20).to_string(index=False))
    top_opportunities.to_csv("/Users/lysandrestone-bourgeois/Documents/HUVTSP/top_investment_opportunities.csv", index=False)