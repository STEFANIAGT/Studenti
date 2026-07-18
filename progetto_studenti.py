import warnings
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

warnings.filterwarnings("ignore")


# EDA ##

df = pd.read_csv('DATA (1).csv')

print('Ci sono valori nulli?')
print(df.isnull().any())
# Nessun valore nullo rilevato → non e' necessaria alcuna imputation.

# Distribuzione delle classi della variabile target
print('\nDistribuzione delle classi (GRADE):')
print(df['GRADE'].value_counts().sort_index())
# Le classi sono sbilanciate: la classe 1 ha 35 campioni, la classe 0 solo 8.
# Questo motiva la suddivisione stratificata e l'uso della balanced_accuracy.

# Visualizzazione della distribuzione delle classi
class_counts = df['GRADE'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(class_counts.index, class_counts.values, color='steelblue',
              edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, class_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
            str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xlabel('GRADE', fontsize=12)
ax.set_ylabel('Numero di campioni', fontsize=12)
ax.set_title('Distribuzione delle classi della variabile target (GRADE)',
             fontsize=13, fontweight='bold')
ax.set_xticks(class_counts.index)
ax.set_ylim(0, max(class_counts.values) + 6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('distribuzione_classi.png', dpi=180, bbox_inches='tight')
plt.show()

# button = input('Premi un tasto per proseguire')

# La colonna STUDENT ID e' un identificatore non predittivo: la elimino.
df = df.drop(['STUDENT ID'], axis=1)

# 'GRADE' e' la variabile target: rappresenta il voto finale dello studente
# su una scala da 0 a 7 (8 classi). Il task e' una classificazione multi-classe.
y = df['GRADE'].values

# Features: tutte le colonne tranne GRADE
X = df.drop(['GRADE'], axis=1).values

# Il dataset non e' suddiviso in training e testing:
# eseguiamo una suddivisione stratificata 80/20.
# La stratificazione garantisce che le proporzioni tra le classi siano
# mantenute in entrambi i set (le classi sono sbilanciate).
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)

print('\n Numero di training sample =', X_train_raw.shape[0])
print('\n Numero di feature =', X_train_raw.shape[1])
print('\n Numero di classi =', len(np.unique(y_train)))


# Scalamento dei dati ##

# Scalo i dati perche' la maggior parte dei metodi scelti necessitano lo scalamento.
# I parametri di scalamento (media e deviazione standard) sono calcolati
# SOLO sul training set e poi applicati anche al testing set.
# Usare le statistiche del test set per scalare equivarrebbe ad usare informazione
# che in produzione non sarebbe disponibile, portando a una stima di performance
# sul test set artificialmente ottimistica.
scaler = StandardScaler().fit(X_train_raw)
X_train = scaler.transform(X_train_raw)
n_features = X_train.shape[1]


# Definizione dei modelli ##

# Nota: LogisticRegression con solver='lbfgs' gestisce nativamente la classificazione
# multi-classe (equivalente a multi_class='multinomial' nelle versioni precedenti
# di scikit-learn). Il parametro multi_class e' stato rimosso dalla versione 1.6+.

models = [
    LogisticRegression(random_state=0, solver='lbfgs', max_iter=1000),
    SVC(decision_function_shape='ovr', random_state=0),
    DecisionTreeClassifier(random_state=0),
    MLPClassifier(random_state=0, max_iter=500)
]

models_names = ['Softmax Reg.', 'SVM', 'DT', 'MLP']

models_hparameters = [
    # Softmax Regression: regolarizzazione L2, peso C (inverso di lambda).
    # lbfgs supporta solo L2, quindi non includiamo L1.
    {'penalty': ['l2'], 'C': [1e-5, 5e-5, 1e-4, 5e-4, 1]},
    # SVM: kernel lineare e RBF, iperparametri C e gamma.
    {'C': [1e-4, 1e-2, 1, 1e1, 1e2], 'gamma': [0.001, 0.0001], 'kernel': ['linear', 'rbf']},
    # Decision Tree: numero minimo di campioni per lo split.
    {'min_samples_split': [2, 3, 4, 5]},
    # MLP: dimensione hidden layer, weight decay (alpha), learning rate iniziale.
    {'hidden_layer_sizes': [n_features, math.floor(n_features / 2), n_features * 2],
     'alpha': [0.0001, 0.001, 0.01],
     'learning_rate_init': [0.0001, 0.001, 0.01, 0.1]}
]

# Uso balanced_accuracy come metrica di cross-validation perche' le classi
# sono sbilanciate: la balanced_accuracy calcola la media delle recall per classe,
# dando lo stesso peso a ogni classe indipendentemente dalla sua frequenza.
trained_models = []
validation_performance = []

for model, model_name, hparameters in zip(models, models_names, models_hparameters):
    print('\n ', model_name)
    clf = GridSearchCV(estimator=model,
                       param_grid=hparameters,
                       scoring='balanced_accuracy',
                       cv=5)
    clf.fit(X_train, y_train)
    trained_models.append((model_name, clf.best_estimator_))
    print('I valori migliori degli iper-parametri sono: ', clf.best_params_)
    print('Balanced Accuracy (validation): ', clf.best_score_)
    validation_performance.append(clf.best_score_)


# Stacking ##

print('\n  Stacking')
clf_stack = StackingClassifier(
    estimators=trained_models,
    final_estimator=LogisticRegression(random_state=0, solver='lbfgs', max_iter=1000)
)
# Uso la stessa metrica (balanced_accuracy) per confrontare lo Stacking
# con i modelli singoli in modo coerente.
scores = cross_validate(clf_stack, X_train, y_train, cv=5, scoring='balanced_accuracy')
mean_acc = np.mean(scores['test_score'])
print('Balanced Accuracy (validation): ', mean_acc)
validation_performance.append(mean_acc)
trained_models.append(('Stacking', clf_stack))


# Scelta finale del modello ##

print('\n..................................................................................')
best_model_index = np.argmax(validation_performance)
final_model = trained_models[best_model_index][1]
print('Ho scelto come miglior modello: ', trained_models[best_model_index][0])
print('\n I cui iper-parametri sono: ', final_model.get_params())
print('..................................................................................')


# Training finale ##

# Prima del testing, riaddestro il modello vincitore sull'intero training set.
final_model.fit(X_train, y_train)


# Testing ##

# Applico lo stesso scalamento del training (parametri calcolati sul training set).
X_test = scaler.transform(X_test_raw)
y_pred = final_model.predict(X_test)

print('\n/------------------------------------------------------------------------------/')
print('RISULTATI Finali del Testing')
print('/------------------------------------------------------------------------------/')

print('\nNumero di testing samples =', X_test.shape[0])
print('Accuracy:          ', accuracy_score(y_test, y_pred))
print('Balanced Accuracy: ', balanced_accuracy_score(y_test, y_pred))