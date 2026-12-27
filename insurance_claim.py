
# Commented out IPython magic to ensure Python compatibility.
from importlib import import_module

try:
	pd = import_module("pandas")
except ModuleNotFoundError as exc:
	if exc.name != "pandas":
		raise
	raise RuntimeError(
		"pandas is not installed in this Python environment. "
		"Install it with: python -m pip install pandas"
	) from exc
try:
	plt = import_module("matplotlib.pyplot")
except ModuleNotFoundError as exc:
	if exc.name != "matplotlib":
		raise
	raise RuntimeError(
		"matplotlib is not installed in this Python environment. "
		"Install it with: python -m pip install matplotlib"
	) from exc
try:
	sns = import_module("seaborn")
except ModuleNotFoundError as exc:
	if exc.name != "seaborn":
		raise
	raise RuntimeError(
		"seaborn is not installed in this Python environment. "
		"Install it with: python -m pip install seaborn"
	) from exc
# %matplotlib inline
import matplotlib
matplotlib.use("Agg")

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "insurance3r2.csv"
if not DATA_PATH.is_file():
	raise FileNotFoundError(
		f"Training dataset not found: {DATA_PATH}"
	)

data=pd.read_csv(DATA_PATH)

data.head()

data.info()

data.describe()

data=data.dropna()

for column in ("sex", "smoker"):
	if column in data.columns and data[column].dtype == "object":
		data[column] = data[column].astype(str).str.strip().str.lower().map(
			{"male": 1, "female": 0, "yes": 1, "no": 0}
		)
	if column in data.columns and data[column].isna().any():
		raise ValueError(f"Unsupported value found in '{column}'")

plt.title('Class Distributions \n (0: No Claim || 1: Claim)', fontsize=14)
sns.set(style="darkgrid")
sns.countplot(data['insuranceclaim'])
plt.grid()
plt.show()

corr=data.corr()

plt.figure(figsize=(12,10))
sns.heatmap(corr,annot=True)
plt.show()

if "region" in data.columns:
	data=data.drop('region',axis=1)

data.head()

plt.figure(figsize = (16, 8))
sns.barplot(x = 'age', y = 'charges', data = data)

plt.title("Age vs Charges")

plt.figure(figsize = (6, 6))
sns.barplot(x = 'sex', y = 'charges', data = data)

plt.title('sex vs charges')

plt.figure(figsize = (12, 8))
sns.barplot(x = 'children', y = 'charges', data = data)

plt.title('children vs charges')

plt.figure(figsize = (6, 6))
sns.barplot(x = 'smoker', y = 'charges', data = data)
plt.title('smoker vs charges')

X=data.iloc[:,:-1]
X.head()

X.shape

Y=data.iloc[:,-1]
Y.head()

Y.shape

try:
	train_test_split = import_module("sklearn.model_selection").train_test_split
except ModuleNotFoundError as exc:
	if exc.name != "sklearn":
		raise
	raise RuntimeError(
		"scikit-learn is not installed in this Python environment. "
		"Install it with: python -m pip install scikit-learn"
	) from exc

X_train,X_test,y_train,y_test=train_test_split(X,Y,test_size=0.3,random_state=42)
data.to_csv(BASE_DIR / 'finaldata.csv', index=False)
X_test.to_csv(BASE_DIR / 'testing.csv')

try:
	StandardScaler = import_module("sklearn.preprocessing").StandardScaler
except ModuleNotFoundError as exc:
	if exc.name != "sklearn":
		raise
	raise RuntimeError(
		"scikit-learn is not installed in this Python environment. "
		"Install it with: python -m pip install scikit-learn"
	) from exc

#ss=StandardScaler()

#X_train=ss.fit_transform(X_train)

#X_train

#X_train=pd.DataFrame(X_train,columns=X_test.columns)

#X_train

#X_test=ss.fit_transform(X_test)

#X_test=pd.DataFrame(X_test,columns=X_train.columns)

#X_test

#y_train


try:
	metrics = import_module("sklearn.metrics")
except ModuleNotFoundError as exc:
	if exc.name != "sklearn":
		raise
	raise RuntimeError(
		"scikit-learn is not installed in this Python environment. "
		"Install it with: python -m pip install scikit-learn"
	) from exc
accuracy_score = metrics.accuracy_score
classification_report = metrics.classification_report
confusion_matrix = metrics.confusion_matrix

try:
	RandomForestClassifier = import_module("sklearn.ensemble").RandomForestClassifier
except ModuleNotFoundError as exc:
	if exc.name != "sklearn":
		raise
	raise RuntimeError(
		"scikit-learn is not installed in this Python environment. "
		"Install it with: python -m pip install scikit-learn"
	) from exc
rf= RandomForestClassifier()
rf.fit(X_train, y_train)
ypred=rf.predict(X_test)
print(confusion_matrix(y_test,ypred))


try:
	cross_val_score = import_module("sklearn.model_selection").cross_val_score
except ModuleNotFoundError as exc:
	if exc.name != "sklearn":
		raise
	raise RuntimeError(
		"scikit-learn is not installed in this Python environment. "
		"Install it with: python -m pip install scikit-learn"
	) from exc
acc=cross_val_score(estimator=rf,X=X_train,y=y_train,cv=10)
acc.mean()
acc.std()

import pickle
# Saving model to disk
MODEL_PATH = BASE_DIR / "model.pkl"
with MODEL_PATH.open("wb") as model_file:
	pickle.dump(rf, model_file)
with MODEL_PATH.open("rb") as model_file:
	model=pickle.load(model_file)