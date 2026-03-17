import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from rich.console import Console
from rich.table import Table

df = pd.read_csv("data/data_sev.csv")
df.columns = df.columns.str.strip().str.replace('"', '').str.replace("'", "")

features = ['Age_Cond_Classe', 'Bonus_Malus', 'Zone', 'Age_Veh', 'Puissance_Veh', 'Carburant', 'Densité_Pop']
X = df[features].copy()
y = df['Montant_Sinistre']

cat_cols = ['Age_Cond_Classe', 'Zone', 'Puissance_Veh', 'Carburant']
for col in cat_cols:
    if col in X.columns:
        X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

def gini(y_true, y_pred):
    df_gini = pd.DataFrame({'true': y_true, 'pred': y_pred}).sort_values('pred', ascending=False)
    n = len(y_true)
    cum_true = df_gini['true'].cumsum() / df_gini['true'].sum()
    return round((np.sum(cum_true) / n - 0.5) / 0.5, 6)

def objective(trial):
    param = {
        'objective': 'reg:tweedie',
        'tree_method': 'hist',
        'device': 'cpu',
        'enable_categorical': True,
        'n_estimators': 800,
        'early_stopping_rounds': 50,
        'tweedie_variance_power': trial.suggest_float('tweedie_variance_power', 1.4, 1.7),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.04),
        'max_depth': trial.suggest_int('max_depth', 3, 5),
        'subsample': trial.suggest_float('subsample', 0.7, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.7, 0.9),
        'lambda': trial.suggest_float('lambda', 1.0, 10.0, log=True),
        'alpha': trial.suggest_float('alpha', 0.1, 5.0, log=True),
    }
    
    X_t, X_v, y_t, y_v = train_test_split(X_train, y_train, test_size=0.15, random_state=123)
    model = xgb.XGBRegressor(**param)
    model.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
    
    preds = model.predict(X_v)
    return np.sqrt(mean_squared_error(y_v, preds))

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100, show_progress_bar=True)

best_model = xgb.XGBRegressor(
    objective='reg:tweedie',
    tree_method='hist',
    enable_categorical=True,
    n_estimators=1000,
    **study.best_params
)
best_model.fit(X_train, y_train)

final_preds = best_model.predict(X_test)

test_results = pd.DataFrame({
    'IDpol': df.loc[X_test.index, 'IDpol'],
    'Montant_Sinistre_Reel': y_test,
    'pred_xgboost': final_preds
})
test_results.to_csv("data/res_test_sev_xgb.csv", index=False)

console = Console()
table = Table(title="[bold green]PERFORMANCE XGBOOST SÉVÉRITÉ[/bold green]")
table.add_column("Métrique", style="cyan")
table.add_column("Valeur", justify="right")

table.add_row("RMSE", f"{np.sqrt(mean_squared_error(y_test, final_preds)):.2f}")
table.add_row("R2 Score", f"{r2_score(y_test, final_preds):.6f}")
table.add_row("Coefficient GINI", f"{gini(y_test, final_preds):.6f}")

console.print("\n", table)

importance_scores = best_model.get_booster().get_score(importance_type='gain')
importance_df = pd.DataFrame({
    'Feature': list(importance_scores.keys()),
    'Importance': list(importance_scores.values())
}).sort_values(by='Importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'], color='teal')
plt.savefig("importance_sev_finale.png")