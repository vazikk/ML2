# ML2
В начале установил fest и создал дирректорию для всех файлов <br>

Далее написал файл feature_store.yaml <br>
```
project: loan_feature_store
registry: data/registry.db
provider: local
online_store:
    type: sqlite
    path: data/online_store.db
offline_store:
    type: file
```
<br>

Далее создал файл генерации файлов: <br>
```
import pandas as pd
from datetime import datetime, timedelta
import random

def generate_loan_data():
    print("Генерация данных...")
    
    clients = []
    for i in range(200): 
        client_id = 1000 + i
        
        age = random.randint(20, 65)
        employment_years = random.randint(0, age-20)
        missed_payments_30d = random.randint(0, 8)
        total_debt = random.randint(0, 150000)
        credit_score = random.randint(300, 850)
        
        default = 1 if (missed_payments_30d >= 3 or total_debt > 100000 or credit_score < 500) else 0
        
        days_ago = random.randint(1, 180)
        event_time = datetime.now() - timedelta(days=days_ago)
        
        clients.append({
            'client': client_id, 
            'age': age,
            'employment_years': employment_years,
            'missed_payments_30d': missed_payments_30d,
            'total_debt': total_debt,
            'credit_score': credit_score,
            'default': default,
            'event_timestamp': event_time  
        })
    
    df = pd.DataFrame(clients)
    df.to_parquet('loan_data.parquet', index=False)
    
    print(f"Сгенерировано {len(clients)} клиентов")
    print(f"Статистика дефолтов: {df['default'].value_counts().to_dict()}")
    
    return df

if __name__ == "__main__":
    generate_loan_data()
```
<br>

Далее создал файд definitions: <br>
```
from datetime import timedelta
from feast import Entity, FeatureView, FileSource, ValueType

client = Entity(
    name="client",
    value_type=ValueType.INT64,
    description="Уникальный идентификатор клиента",
)


loan_source = FileSource(
    path="../loan_data.parquet",
    event_timestamp_column="event_timestamp", 
)

client_features = FeatureView(
    name="client_features",
    entities=[client],
    ttl=timedelta(days=90),  
    source=loan_source,
    online=True  
)

```


Применил <br>
`feast apply`
<br>

Создались файлы со всеми данными <br>
<img width="213" height="81" alt="image" src="https://github.com/user-attachments/assets/512d11b0-8406-4b0f-ac04-06c43775841d" /> <br>

Далее запустил материализацию данных в online store: <br>
`feast materialize-incremental $(date -u +"%Y-%m-%dT%H:%M:%S")`
<br>


Потом создал файл point-in-time для предотвращения data leakage: <br>
```
from feast import FeatureStore
import pandas as pd
from datetime import datetime, timedelta

def demonstrate_point_in_time_joins():
    
    print("Тестируем Point-in-Time Correct Joins...")
    
    store = FeatureStore("./feature_repo")
    
    training_events = pd.DataFrame({
        'client': [1001, 1002, 1003, 1004, 1005],
        'event_timestamp': [
            datetime.now() - timedelta(days=150),  
            datetime.now() - timedelta(days=120),   
            datetime.now() - timedelta(days=90),  
            datetime.now() - timedelta(days=60),   
            datetime.now() - timedelta(days=30),   
        ]
    })
    
    print("Training Events:")
    for _, event in training_events.iterrows():
        print(f"  Клиент {event['client']}: {event['event_timestamp'].strftime('%Y-%m-%d')}")
    
    training_data = store.get_historical_features(
        entity_df=training_events,
        features=[
            "client_features:age",
            "client_features:employment_years",
            "client_features:missed_payments_30d", 
            "client_features:total_debt",
            "client_features:credit_score",
            "client_features:default"
        ]
    ).to_df()
    
    print("\n Training Data с Point-in-Time Joins:")
    print("Клиент | Дата события | Пропуски платежей | Дефолт")
    for _, row in training_data.iterrows():
        print(f"  {row['client']} | {row['event_timestamp'].strftime('%Y-%m-%d')} | {row['missed_payments_30d']} | {row['default']}")
    
    return training_data

if __name__ == "__main__":
    demonstrate_point_in_time_joins()
```
<br>

Проверка:<br>
<img width="476" height="234" alt="image" src="https://github.com/user-attachments/assets/119f1579-dd14-49f7-982c-a0bf36a94e60" /> <br>

Далее сделал тренировку модели: <br>
```
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import pickle
from feast import FeatureStore
from datetime import datetime, timedelta

def train_loan_default_model():
    print(" Обучение ML модели...")
    
    store = FeatureStore("./feature_repo")
    
    training_events = pd.DataFrame({
        'client': list(range(1000, 1200)),  # 200 клиентов
        'event_timestamp': [datetime.now() - timedelta(days=30)] * 200
    })
    
    training_df = store.get_historical_features(
        entity_df=training_events,
        features=[
            "client_features:age",
            "client_features:employment_years",
            "client_features:missed_payments_30d",
            "client_features:total_debt",
            "client_features:credit_score", 
            "client_features:default"
        ]
    ).to_df()
    
    print(f" Размер тренировочных данных: {training_df.shape}")
    
    feature_columns = ['age', 'employment_years', 'missed_payments_30d', 'total_debt', 'credit_score']
    X = training_df[feature_columns]
    y = training_df['default']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(
        n_estimators=50,  
        max_depth=8,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n РЕЗУЛЬТАТЫ ОБУЧЕНИЯ:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.3f}")
    
    with open('loan_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    print(" Модель сохранена как 'loan_model.pkl'")
    return model

if __name__ == "__main__":
    train_loan_default_model()
```
<br>

Ну и собственно feature serving: <br>
```
from flask import Flask, request, jsonify
from feast import FeatureStore
import pickle
from datetime import datetime

app = Flask(__name__)

store = FeatureStore("./feature_repo")

try:
    with open('loan_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print(" ML модель загружена")
except Exception as e:
    print(f" Модель не загружена: {e}")
    model = None

@app.route('/predict/loan_default', methods=['POST'])
def predict_loan_default():
    try:
        data = request.json
        client_id = data.get('client_id')
        
        if not client_id:
            return jsonify({'error': 'Требуется client_id'}), 400
        
        features = store.get_online_features(
            features=[
                "client_features:age",
                "client_features:employment_years",
                "client_features:missed_payments_30d",
                "client_features:total_debt",
                "client_features:credit_score"
            ],
            entity_rows=[{"client": client_id}]  
        ).to_dict()
        
        feature_values = [
            features['age'][0],
            features['employment_years'][0],
            features['missed_payments_30d'][0],
            features['total_debt'][0],
            features['credit_score'][0]
        ]
        
        if model:
            probability = model.predict_proba([feature_values])[0][1]
        else:
            probability = 0.3
        
        if probability > 0.7:
            risk_level = "HIGH"
            recommendation = "NO"
        elif probability > 0.4:
            risk_level = "MEDIUM"
            recommendation = "MAYBE"
        else:
            risk_level = "LOW" 
            recommendation = "YES"
        
        result = {
            'client_id': client_id,
            'default_probability': round(probability, 4),
            'risk_level': risk_level,
            'recommendation': recommendation,
            'timestamp': datetime.now().isoformat(),
            'features_used': {
                'age': features['age'][0],
                'employment_years': features['employment_years'][0],
                'missed_payments_30d': features['missed_payments_30d'][0],
                'total_debt': features['total_debt'][0],
                'credit_score': features['credit_score'][0]
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'service': 'Loan Default Prediction API',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/')
def home():
    return """
    <h1>Feature Store API</h1>
    <p>Используйте: <code>POST /predict/loan_default</code></p>
    <p>Пример: <code>{"client_id": 1001}</code></p>
    """

if __name__ == '__main__':
    print("Feature Serving API запущен: http://localhost:5000")
    print("Пример запроса:")
    print('curl -X POST http://localhost:5000/predict/loan_default \\')
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"client_id": 1001}\'')
    app.run(host='0.0.0.0', port=5000, debug=True)
```

Ну и итог получается: <br>
<img width="827" height="642" alt="image" src="https://github.com/user-attachments/assets/8c23b702-5ab2-4fbb-aef9-86e528bdf309" /> <br>






