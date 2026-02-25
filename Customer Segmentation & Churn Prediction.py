# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv(r"C:\Users\shubh\Desktop\Arena projects file document\10th week project\customer_churn.csv")


print("Dataset Shape:", df.shape)
print(df.head())

# =============================
# 3. DATA PREPROCESSING
# =============================

# Convert categorical variables to numeric
df['Contract'] = df['Contract'].map({
    'Month-to-month':0,
    'One year':1,
    'Two year':2
})

df['PaymentMethod'] = df['PaymentMethod'].astype('category').cat.codes
df['PaperlessBilling'] = df['PaperlessBilling'].map({'No':0,'Yes':1})

# Convert TotalCharges to numeric (if string)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing values
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# =============================
# 4. CLUSTERING FEATURES
# =============================
cluster_features = df[['Tenure','MonthlyCharges','TotalCharges','Contract']]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_features)

# =============================
# 5. KMEANS CLUSTERING
# =============================
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# =============================
# 6. SEGMENT PROFILING
# =============================
segment_profile = df.groupby('Cluster')[['Tenure','MonthlyCharges','TotalCharges']].mean()
print("\nSegment Profiles:\n", segment_profile)

# Assign segment names based on behavior
segment_names = {
    0:"New Customers",
    1:"Loyal Premium",
    2:"Price Sensitive"
}

df['Segment'] = df['Cluster'].map(segment_names)

print("\nSegment Distribution:\n", df['Segment'].value_counts())

# =============================
# 7. CHURN MODEL PER SEGMENT
# =============================
results = {}
best_models = {}

param_grid = {
    'n_estimators':[100,200],
    'max_depth':[3,5,10],
    'min_samples_split':[2,5]
}

for seg in df['Segment'].unique():
    
    seg_data = df[df['Segment']==seg]
    
    X = seg_data[['Tenure','MonthlyCharges','TotalCharges','Contract']]
    y = seg_data['Churn']
    
    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.3,random_state=42,stratify=y
    )
    
    # Hyperparameter tuning
    grid = GridSearchCV(RandomForestClassifier(random_state=42),
                        param_grid,cv=3,n_jobs=-1)
    
    grid.fit(X_train,y_train)
    best_model = grid.best_estimator_
    
    y_pred = best_model.predict(X_test)
    
    acc = accuracy_score(y_test,y_pred)
    prec = precision_score(y_test,y_pred)
    rec = recall_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)
    
    results[seg] = (acc,prec,rec,f1)
    best_models[seg] = best_model

# =============================
# 8. MODEL PERFORMANCE
# =============================
print("\n===== MODEL PERFORMANCE PER SEGMENT =====")

for seg,metrics in results.items():
    print(f"\nSegment: {seg}")
    print(f"Accuracy : {metrics[0]:.3f}")
    print(f"Precision: {metrics[1]:.3f}")
    print(f"Recall   : {metrics[2]:.3f}")
    print(f"F1 Score : {metrics[3]:.3f}")

# =============================
# 9. FEATURE IMPORTANCE
# =============================
print("\n===== FEATURE IMPORTANCE =====")

features = ['Tenure','MonthlyCharges','TotalCharges','Contract']

for seg,model in best_models.items():
    print(f"\nSegment: {seg}")
    importances = model.feature_importances_
    
    for f,i in zip(features,importances):
        print(f"{f}: {i:.3f}")

# =============================
# 10. SAVE SEGMENTED DATA
# =============================
df.to_csv("segmented_churn_customers.csv", index=False)

print("\nSegmented dataset saved: segmented_churn_customers.csv")

# =============================
# END OF PROJECT
# =============================