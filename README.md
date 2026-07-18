# Progetto di Machine Learning – Valutazione delle Prestazioni degli Studenti Universitari

**Dataset:** [Higher Education Students Performance Evaluation](https://archive.ics.uci.edu/) – UCI ML Repository

## Descrizione del task

Il progetto si propone di predire il voto finale (**GRADE**) degli studenti universitari a partire da variabili comportamentali e accademiche.

- **145 osservazioni**, **31 feature** numeriche (30 variabili ordinali + `COURSE ID`)
- Variabile target `GRADE`: valori interi da 0 a 7 → **classificazione multi-classe a 8 classi**
- La colonna `STUDENT ID` è stata rimossa (priva di potere predittivo)
- Nessun valore mancante nel dataset (verificato con `df.isnull().any()`)

##  Analisi esplorativa e pre-processing

- Le classi risultano **sbilanciate**: la classe 1 è la più frequente (35 campioni), la classe 0 la meno frequente (8 campioni su 145)
- **Suddivisione stratificata 80/20** (`train_test_split` con `stratify=y`): 116 campioni di training, 29 di test
- La `GridSearchCV` utilizza internamente una `StratifiedKFold` a 5-fold
- **StandardScaler** applicato ai modelli sensibili alla scala (Softmax Regression, SVM, MLP), calcolato esclusivamente sul training set per evitare data leakage

## Modelli e ricerca degli iperparametri

Sono stati confrontati quattro modelli di natura diversa tramite `GridSearchCV` a 5-fold, con metrica **balanced_accuracy** (scelta per gestire lo sbilanciamento delle classi):

| Modello | Balanced Acc. – Validation | Iperparametri ottimali |
|---|---|---|
| Softmax Regression | 0.2054 | C=1, penalty=l2 |
| SVM | 0.1971 | C=100, kernel=rbf, gamma=0.001 |
| **Decision Tree** | **0.2867** | min_samples_split=4 |
| MLP | 0.2796 | alpha=0.01, hidden=62, lr=0.01 |
| Stacking (ensemble) | 0.2279 | — |

##  Modello finale

Il **Decision Tree** (`min_samples_split=4`) è stato selezionato come modello finale, avendo ottenuto la migliore balanced_accuracy in validation. Lo Stacking eterogeneo non ha superato il Decision Tree singolo, probabilmente a causa della scarsa diversità tra i weak learner su un dataset così piccolo.

Il modello è stato riaddestrato sull'intero training set prima della valutazione finale.

##  Risultati sul test set

| Metrica | Valore |
|---|---|
| Accuracy | 0.2759 |
| Balanced Accuracy | 0.2699 |

La performance assoluta è contenuta, coerentemente con le difficoltà intrinseche del task: dataset molto piccolo (145 osservazioni), classi sbilanciate, feature ordinali soggettive con elevata variabilità individuale.

##  Struttura del repository

```
├── progetto_studenti.py       # Codice sorgente del progetto
├── DATA (1).csv                # Dataset (UCI ML Repository)
├── distribuzione_classi.png    # Grafico distribuzione della variabile target
├── Figure_1.png                 # Grafico aggiuntivo
├── relazione_progetto.pdf      # Relazione completa del progetto
└── README.md
```

##  Requisiti

- Python 3.x
- scikit-learn (versione 1.9)
- pandas, numpy, matplotlib

##  Relazione completa

Per i dettagli metodologici completi, consultare [`relazione_progetto.pdf`](./relazione_progetto.pdf).
