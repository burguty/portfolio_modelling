import numpy as np
import pandas as pd

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    assert y_true.shape == y_pred.shape
    assert y_true.ndim == 2
    assert np.isfinite(y_true).all()
    assert np.isfinite(y_pred).all()

    errors = y_true - y_pred

    mse = np.mean(np.power(errors, 2))
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(errors))
    directional_accuracy = np.mean(np.sign(y_true) == np.sign(y_pred))

    true_df = pd.DataFrame(y_true)
    pred_df = pd.DataFrame(y_pred)

    ic = pred_df.corrwith(true_df, axis=1, method="pearson")
    rank_ic = pred_df.corrwith(true_df, axis=1, method="spearman")

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Directional Accuracy": directional_accuracy,
        "IC": ic.mean(),
        "Rank IC": rank_ic.mean(),
        "ICIR": ic.mean() / ic.std(),
        "Rank ICIR": rank_ic.mean() / rank_ic.std(),
    }
