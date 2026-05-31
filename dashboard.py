import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

matplotlib.rcParams['font.family'] = 'Arial'

# نفس البيانات
np.random.seed(42)
n = 200

data = pd.DataFrame({
    'Salary': np.random.randint(3000, 20000, n),
    'Work_Hours': np.random.randint(6, 14, n),
    'Experience': np.random.randint(1, 20, n),
    'Performance': np.random.randint(1, 10, n),
    'Absences': np.random.randint(0, 10, n),
    'Resigned': np.random.randint(0, 2, n)
})

X = data.drop('Resigned', axis=1)
y = data['Resigned']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions) * 100

importance = pd.DataFrame({
    'Factor': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

# Dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('PeopleIQ - Employee Analytics Dashboard', 
             fontsize=20, fontweight='bold', color='#2C3E50')

# 1. أهمية العوامل
colors = ['#E74C3C', '#E67E22', '#F1C40F', '#2ECC71', '#3498DB']
axes[0, 0].barh(importance['Factor'], importance['Importance'], color=colors)
axes[0, 0].set_title('Resignation Factors', fontweight='bold')
axes[0, 0].set_xlabel('Importance')

# 2. دقة الموديل
categories = ['Accurate', 'Inaccurate']
values = [accuracy, 100 - accuracy]
axes[0, 1].pie(values, labels=categories, colors=['#2ECC71', '#E74C3C'],
               autopct='%1.1f%%', startangle=90)
axes[0, 1].set_title(f'Model Accuracy: {accuracy:.1f}%', fontweight='bold')

# 3. توزيع الرواتب
axes[1, 0].hist(data['Salary'], bins=20, color='#3498DB', edgecolor='white')
axes[1, 0].set_title('Salary Distribution', fontweight='bold')
axes[1, 0].set_xlabel('Salary')
axes[1, 0].set_ylabel('Employees')

# 4. الأداء vs الاستقالة
resigned = data[data['Resigned'] == 1]['Performance']
stayed = data[data['Resigned'] == 0]['Performance']
axes[1, 1].hist([stayed, resigned], bins=10, 
                label=['Stayed', 'Resigned'],
                color=['#2ECC71', '#E74C3C'], edgecolor='white')
axes[1, 1].set_title('Performance vs Resignation', fontweight='bold')
axes[1, 1].set_xlabel('Performance Score')
axes[1, 1].set_ylabel('Employees')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Dashboard saved as dashboard.png")