import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

df = pd.read_csv("data/data_freq.csv")
features = ['Puissance_Veh', 'Age_Cond_Cat', 'Age_Veh_Cat', 'Bonus_Malus', 'Carburant', 'Zone', 'Densite_Log', 'Durée_Couverture']
X = df[features].copy()
y = df['Nb_Sinistres']

X['Durée_Couverture'] = np.log1p(X['Durée_Couverture'])
cat_cols = ['Puissance_Veh', 'Age_Cond_Cat', 'Age_Veh_Cat', 'Carburant', 'Zone']
for col in cat_cols:
    X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=123, 
    stratify=y
)

def gini(y_true, y_pred):
    df_gini = pd.DataFrame({'true': y_true, 'pred': y_pred}).sort_values('pred', ascending=False)
    n = len(y_true)
    cum_true = df_gini['true'].cumsum() / df_gini['true'].sum()
    return round((np.sum(cum_true) / n - 0.5) / 0.5, 6)

def objective(trial):
    param = {
        'tree_method': 'hist',
        'device': 'cuda',
        'enable_categorical': True,
        'n_estimators': 2000,
        'early_stopping_rounds': 50,
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, step=0.01),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'lambda': trial.suggest_float('lambda', 1e-3, 10.0, log=True),
        'alpha': trial.suggest_float('alpha', 1e-3, 10.0, log=True)
    }
    
    X_t, X_v, y_t, y_v = train_test_split(
        X_train, y_train, 
        test_size=0.15, 
        stratify=y_train
    )
    
    model = xgb.XGBRegressor(**param)
    model.fit(X_t, y_t, eval_set=[(X_v, y_v)], verbose=False)
    return np.sqrt(mean_squared_error(y_v, model.predict(X_v)))

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100, show_progress_bar=True)

best_model = xgb.XGBRegressor(
    tree_method='hist', 
    device='cuda', 
    enable_categorical=True, 
    **study.best_params
)
best_model.fit(X_train, y_train)

final_preds = best_model.predict(X_test)

test_results = pd.DataFrame({
    'IDpol': df.loc[X_test.index, 'IDpol'],
    'Nb_Sinistres_Reel': y_test,
    'pred_xgboost': final_preds
})
test_results.to_csv("data/test_results_xgb.csv", index=False)

console = Console()
table = Table(title="[bold cyan]RÉSULTATS FINAUX[/bold cyan]", border_style="magenta", header_style="bold magenta")
table.add_column("Métrique", style="dim")
table.add_column("Valeur", justify="right", style="bold green")

mse = mean_squared_error(y_test, final_preds)
table.add_row("MSE", f"{mse:.6f}")
table.add_row("RMSE", f"{np.sqrt(mse):.6f}")
table.add_row("R2", f"{round(r2_score(y_test, final_preds), 6):.6f}")
table.add_row("GINI", f"{gini(y_test, final_preds):.6f}")

console.print("\n", table)

params_formatted = "\n".join([f"[yellow]{k:18}[/yellow]: [white]{round(v, 5) if isinstance(v, float) else v}[/white]" 
                             for k, v in study.best_params.items()])
console.print(Panel(params_formatted, title="[bold cyan]MEILLEURS PARAMÈTRES[/bold cyan]", expand=False, border_style="cyan"), "\n")

importance_scores = best_model.get_booster().get_score(importance_type='gain')
importance_df = pd.DataFrame({
    'Feature': list(importance_scores.keys()),
    'Importance': list(importance_scores.values())
}).sort_values(by='Importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
plt.xlabel('Gain (Réduction de la variance)')
plt.title('Importance des Variables - XGBoost')
plt.grid(axis='x', linestyle='--', alpha=0.7)
for i, v in enumerate(importance_df['Importance']):
    plt.text(v, i, f' {round(v, 2):.2f}', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig("img_diapo/nb_sinistre/importance_variables.png", dpi=300)
plt.show()