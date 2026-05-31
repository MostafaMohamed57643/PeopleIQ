import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# بيانات وهمية للموظفين
np.random.seed(42)
n = 200

data = pd.DataFrame({
    'Salary': np.random.randint(3000, 20000, n),
    'Hours_Worked': np.random.randint(6, 14, n),
    'Years_Experience': np.random.randint(1, 20, n),
    'Performance_Rating': np.random.randint(1, 10, n),
    'Absences': np.random.randint(0, 10, n),
    'Resigned': np.random.randint(0, 2, n)
})

# تقسيم البيانات
X = data.drop('Resigned', axis=1)
y = data['Resigned']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# تدريب الموديل
model = RandomForestClassifier()
model.fit(X_train, y_train)

# دقة الموديل
predictions = model.predict(X_test)
print(f"دقة الموديل: {accuracy_score(y_test, predictions) * 100:.1f}%")


# أهمية كل عامل في قرار الاستقالة
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nأكتر الأسباب اللي بتأثر على الاستقالة:")
print(importance)