import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize

def add_model_terms(df: pd.DataFrame, only_additional: bool = False) -> pd.DataFrame:
    """Adds quadratic and two-factor interaction terms to a DataFrame."""
    original_cols = df.columns.tolist()
    df_new = df.copy()

    for i in range(len(original_cols)):
        for j in range(i + 1, len(original_cols)):
            col1, col2 = original_cols[i], original_cols[j]
            new_col_name = f"{col1}.{col2}"
            df_new[new_col_name] = df_new[col1] * df_new[col2]

    for col in original_cols:
        new_col_name = f"{col}.{col}"
        df_new[new_col_name] = df_new[col] * df_new[col]

    if only_additional:
        return df_new.drop(columns=original_cols)
    return df_new

def _calculate_aicc(n: int, aic: float, k: int) -> float:
    """Calculates the Akaike Information Criterion corrected for small sample sizes."""
    if (n - k - 1) <= 0:
        return np.inf
    return aic + (2 * k * (k + 1)) / (n - k - 1)

def select_x2(x_main: pd.DataFrame, x_reservoir: pd.DataFrame, y: pd.Series, enter_p_value: float = 0.20) -> list:
    """Performs forward stepwise selection to find the best second-order terms."""
    history = []
    x_model_cols = x_main.columns.tolist()
    x_reservoir_cols = x_reservoir.columns.tolist()
    n_obs = len(y)
    x_full = pd.concat([x_main, x_reservoir], axis=1)

    while True:
        x_base_df = x_full[x_model_cols]
        x_base_with_const = sm.add_constant(x_base_df, has_constant='add')
        base_model = sm.OLS(y, x_base_with_const).fit()

        k = len(base_model.params)
        history.append({
            'params': x_model_cols.copy(),
            'aicc': _calculate_aicc(n_obs, base_model.aic, k),
        })

        if not x_reservoir_cols:
            break

        p_values, candidate_terms = [], []
        for term in x_reservoir_cols:
            candidate_cols = x_model_cols + [term]
            x_candidate_df = x_full[candidate_cols]
            x_candidate_with_const = sm.add_constant(x_candidate_df, has_constant='add')
            candidate_model = sm.OLS(y, x_candidate_with_const).fit()

            anova_results = sm.stats.anova_lm(base_model, candidate_model)
            p_value = anova_results.loc[1, 'Pr(>F)'] if not anova_results.empty else 1.0
            p_values.append(p_value)
            candidate_terms.append(term)

        min_p_value = min(p_values) if p_values else 1.0

        if min_p_value < enter_p_value:
            best_term = candidate_terms[p_values.index(min_p_value)]
            x_model_cols.append(best_term)
            x_reservoir_cols.remove(best_term)
        else:
            break

    return history

def calculate_desirability(y, purpose, lower=None, target=None, upper=None):
    """Calculates the desirability of a response `y`."""
    if purpose == "minimize":
        x0 = y - (upper + target) / 2
        a = np.log(99) / (upper - (upper + target) / 2)
        return 1 / (1 + np.exp(x0 * a))
    elif purpose == "maximize":
        x0 = y - (lower + target) / 2
        a = -np.log(99) / (lower - (lower + target) / 2)
        return 1 / (1 + np.exp(-x0 * a))
    elif purpose == "target":
        if y <= target:
            w = (target - lower) / 3
        else:
            w = (upper - target) / 3
        return np.exp(-(y - target)**2 / (2 * w**2)) if w > 0 else 0.0
    return 0.0

def run_analysis(filepath: str, y_col: str, x_cols: list, fake_cols: list, optimization_config: dict):
    """
    Runs the full DSD analysis: model building and optimization.
    """
    # 1. Load Data
    df = pd.read_csv(filepath)
    y = df[y_col]
    x_main = df[x_cols]

    print("--- Step 1: Model Selection ---")

    # 2. Stepwise selection to find best model
    main_model = sm.OLS(y, sm.add_constant(x_main)).fit()
    y_residuals = main_model.resid
    x_reservoir = add_model_terms(x_main, only_additional=True)

    selection_history = select_x2(x_main, x_reservoir, y_residuals)

    best_step = min(selection_history, key=lambda x: x['aicc'])
    best_params = best_step['params']

    print(f"\nBest model parameters found (min AICc): {best_params}")

    # 3. Build final model
    x_final = add_model_terms(x_main)[best_params]
    final_model = sm.OLS(y, sm.add_constant(x_final)).fit()
    print("\nFinal Model Summary:")
    print(final_model.summary())

    # 4. Optimization
    print("\n--- Step 2: Optimization ---")

    def objective_function(x_values):
        # Create a single-row DataFrame for prediction
        x_df = pd.DataFrame([x_values], columns=x_cols)
        x_df_full = add_model_terms(x_df)[best_params]

        # Predict the response
        prediction = final_model.predict(sm.add_constant(x_df_full, has_constant='add'))[0]

        # Calculate desirability
        desirability = calculate_desirability(
            prediction,
            purpose=optimization_config['purpose'],
            lower=optimization_config.get('lower'),
            target=optimization_config.get('target'),
            upper=optimization_config.get('upper')
        )
        # We minimize the negative desirability to maximize desirability
        return -desirability

    bounds = [(-1, 1) for _ in x_cols]
    best_result = None

    # Run optimization 10 times with random starts
    for i in range(10):
        initial_guess = np.random.uniform(-1, 1, size=len(x_cols))
        result = minimize(objective_function, initial_guess, method='L-BFGS-B', bounds=bounds)
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    print("\nOptimization Complete.")
    best_desirability = -best_result.fun
    best_factors = pd.Series(best_result.x, index=x_cols)

    # Calculate predicted Y for the best factors
    x_df_best = pd.DataFrame([best_factors], columns=x_cols)
    x_df_full_best = add_model_terms(x_df_best)[best_params]
    predicted_y = final_model.predict(sm.add_constant(x_df_full_best, has_constant='add'))[0]

    print(f"Max Desirability: {best_desirability:.4f}")
    print(f"Predicted Y at optimum: {predicted_y:.4f}")
    print("Optimal Factor Settings:")
    print(best_factors.round(4))


if __name__ == "__main__":
    # Configure and run the analysis using DSD.csv
    # This mimics the example from the README
    run_analysis(
        filepath="DSD.csv",
        y_col="Y",
        x_cols=['A', 'B', 'C', 'D'],
        fake_cols=['E', 'F'],
        optimization_config={
            'purpose': 'maximize',
            'lower': 3,
            'target': 8
        }
    )
