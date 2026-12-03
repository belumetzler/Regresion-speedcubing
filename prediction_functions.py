import pandas as pd
import math
from sklearn.metrics import root_mean_squared_error
from collections import namedtuple

def predecir_baseline(dataset, tipo):
    """
    Para un conjunto de datos con columnas "diff","average" y "person_id", se quiere predecir el resultado del "average" para el último torneo de cada competidor utilizando estrategias ingenuas.
    Args:
        dataset (DataFrame): Contiene la historia de a05 para todos los competidores.
        tipo (string): si es "promedio" calcula el promedio de los últimos 5 ao5. Si es "ultimo", predice mediante el anteúltimo ao5. 
    Returns:
        namedtuple(reales_dif,reales_escala_original,predichos_diferencia,predichos_escala_original,rmse_escala_original,rmse_diferencia): Además de los predichos, calcula el root square mean error.
    """
    
    
    assert tipo in ("promedio","ultimo"), f"tipo debe ser 'promedio' o 'ultimo', recibido: {tipo}"
    
    # corremos las diferencias para que luego calcular la media de 5 no se realice con el ultimo dato, el target
    dataset["corrido_en_1"]=dataset.groupby("person_id")["diff"].shift(1)
    # calculo el promedio de los ultimos 5 para TODOS los datos, no solo el ultimo
    if(tipo=="promedio"):dataset["promedio_movil_5"]=dataset.groupby("person_id")["corrido_en_1"].rolling(5).mean().droplevel(0)
    #me quedo sólo con el ultimo: el target
    ultimaFilaxPersona=dataset.groupby("person_id").tail(1).set_index("person_id")
    
    reales_dif=ultimaFilaxPersona["diff"]
    reales_escala_original=ultimaFilaxPersona["average"]
    if (tipo=="promedio"):
        
        predichos_diferencia=ultimaFilaxPersona["promedio_movil_5"]
    else:
        predichos_diferencia=ultimaFilaxPersona["corrido_en_1"]

    predichos_escala_original=dataset.groupby("person_id").tail(2).groupby("person_id").head(1).set_index("person_id")["average"] + predichos_diferencia
    
    rmse_escala_original=root_mean_squared_error(reales_escala_original,predichos_escala_original)
    
    rmse_diferencia=root_mean_squared_error(reales_dif,predichos_diferencia)
    Resultado= namedtuple("Resultado",["reales_diferencia","reales_escala_original","predichos_diferencia","predichos_escala_original","rmse_escala_original","rmse_diferencia"])
    
    return Resultado(reales_dif,reales_escala_original,predichos_diferencia,predichos_escala_original,rmse_escala_original,rmse_diferencia)


def _arma_predict_series(values, phi, theta, intercept=0.0):
    import numpy as np

    values = np.asarray(values, dtype=float)
    p = len(phi)
    q = len(theta)
    errors = np.zeros(len(values), dtype=float)
    predictions = np.zeros(len(values), dtype=float)
    for index in range(len(values)):
        ar_part = sum(phi[lag - 1] * values[index - lag] for lag in range(1, min(p, index) + 1))
        ma_part = sum(theta[lag - 1] * errors[index - lag] for lag in range(1, min(q, index) + 1))
        predictions[index] = intercept + ar_part + ma_part
        errors[index] = values[index] - predictions[index]
    return predictions, errors


def _arma_loss(values, parameters, p, q):
    import numpy as np

    intercept = parameters[0]
    phi = parameters[1:1 + p]
    theta = parameters[1 + p:1 + p + q]
    predictions, _ = _arma_predict_series(values, phi, theta, intercept)
    return float(np.mean((np.asarray(values, dtype=float) - predictions) ** 2))


def fit_arma_series(values, p=1, q=1, max_iter=100, tolerance=1e-7, learning_rate=0.01, delta=1e-5):
    import numpy as np

    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError('La serie no puede estar vacia')
    parameters = np.zeros(1 + p + q, dtype=float)
    previous_loss = np.inf
    for _ in range(max_iter):
        loss = _arma_loss(values, parameters, p, q)
        if abs(previous_loss - loss) < tolerance:
            break
        gradient = np.zeros_like(parameters)
        for index in range(len(parameters)):
            plus = parameters.copy()
            minus = parameters.copy()
            plus[index] += delta
            minus[index] -= delta
            gradient[index] = (_arma_loss(values, plus, p, q) - _arma_loss(values, minus, p, q)) / (2 * delta)
        candidate = parameters - learning_rate * gradient
        candidate_loss = _arma_loss(values, candidate, p, q)
        if candidate_loss > loss:
            learning_rate *= 0.5
        else:
            parameters = candidate
            previous_loss = loss
    return {
        'intercept': float(parameters[0]),
        'phi': parameters[1:1 + p].copy(),
        'theta': parameters[1 + p:1 + p + q].copy(),
        'loss': _arma_loss(values, parameters, p, q),
        'p': p,
        'q': q,
    }


def predict_arma_next(history, model):
    import numpy as np

    history = np.asarray(history, dtype=float)
    if len(history) == 0:
        return float(model['intercept'])
    predictions, _ = _arma_predict_series(history, model['phi'], model['theta'], model['intercept'])
    p = model['p']
    q = model['q']
    ar_part = sum(model['phi'][lag - 1] * history[-lag] for lag in range(1, min(p, len(history)) + 1))
    errors = history - predictions
    ma_part = sum(model['theta'][lag - 1] * errors[-lag] for lag in range(1, min(q, len(history)) + 1))
    return float(model['intercept'] + ar_part + ma_part)


def fit_arma_pooled(dataframe, p=1, q=1, **fit_options):
    import numpy as np

    models = {}
    for level, group in dataframe.groupby('nivel'):
        series_models = []
        for _, person_group in group.groupby('person_id'):
            values = person_group.sort_values('t')['diff_transformado'].to_numpy()
            if len(values) > 0:
                series_models.append(values)
        if not series_models:
            continue
        parameters = np.zeros(1 + p + q, dtype=float)
        previous_loss = np.inf

        def pooled_loss(candidate):
            return float(np.mean([_arma_loss(values, candidate, p, q) for values in series_models]))

        for _ in range(fit_options.get('max_iter', 100)):
            loss = pooled_loss(parameters)
            if abs(previous_loss - loss) < fit_options.get('tolerance', 1e-7):
                break
            gradient = np.zeros_like(parameters)
            delta = fit_options.get('delta', 1e-5)
            for index in range(len(parameters)):
                plus = parameters.copy()
                minus = parameters.copy()
                plus[index] += delta
                minus[index] -= delta
                gradient[index] = (pooled_loss(plus) - pooled_loss(minus)) / (2 * delta)
            learning_rate = fit_options.get('learning_rate', 0.01)
            candidate = parameters - learning_rate * gradient
            if pooled_loss(candidate) <= loss:
                parameters = candidate
                previous_loss = loss
            else:
                fit_options['learning_rate'] = learning_rate * 0.5

        models[level] = {
            'intercept': float(parameters[0]),
            'phi': parameters[1:1 + p].copy(),
            'theta': parameters[1 + p:1 + p + q].copy(),
            'loss': pooled_loss(parameters),
            'p': p,
            'q': q,
        }
    return models


def fit_arma_individual(dataframe, p=1, q=1, **fit_options):
    models = {}
    for person_id, group in dataframe.groupby('person_id'):
        values = group.sort_values('t')['diff_transformado'].to_numpy()
        if len(values) > 0:
            models[person_id] = fit_arma_series(values, p, q, **fit_options)
    return models


def fit_arma_grid_torch(
    dataframe,
    orders,
    individual=False,
    max_iter=50,
    learning_rate=0.01,
    patience=8,
    chunk_size=4,
    device=None,
    verbose=True,
):
    import numpy as np
    import torch

    orders = [(int(p), int(q)) for p, q in orders]
    if not orders:
        return {}
    if any(p < 1 or q < 0 for p, q in orders):
        raise ValueError('Cada orden ARMA debe tener p >= 1 y q >= 0')
    if max_iter < 1 or patience < 1 or chunk_size < 1:
        raise ValueError('max_iter, patience y chunk_size deben ser positivos')

    device = torch.device(device) if device is not None else torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    max_p = max(p for p, _ in orders)
    max_q = max(q for _, q in orders)
    parameter_count = 1 + max_p + max_q
    models_by_order = {order: {} for order in orders}

    if individual:
        data_groups = [(None, dataframe)]
    else:
        data_groups = dataframe.groupby('nivel', sort=False, observed=True)

    for level, group in data_groups:
        person_ids = []
        series = []
        for person_id, person_group in group.groupby('person_id', sort=False):
            values = person_group.sort_values('t')['diff_transformado'].to_numpy(dtype=np.float32)
            if len(values) == 0:
                continue
            if not np.isfinite(values).all():
                raise ValueError(f'La serie de {person_id} contiene valores no finitos')
            person_ids.append(person_id)
            series.append(values)
        if not series:
            continue

        lengths = torch.tensor([len(values) for values in series], device=device)
        max_length = int(lengths.max().item())
        values = torch.zeros((len(series), max_length), dtype=torch.float32, device=device)
        for index, person_values in enumerate(series):
            values[index, :len(person_values)] = torch.as_tensor(person_values, device=device)
        ar_lags_by_time = []
        zero_values = torch.zeros(len(series), dtype=torch.float32, device=device)
        for time_index in range(max_length):
            ar_lags_by_time.append(torch.stack([
                values[:, time_index - lag] if time_index >= lag else zero_values
                for lag in range(1, max_p + 1)
            ], dim=1) if max_p else None)

        for start in range(0, len(orders), chunk_size):
            order_chunk = orders[start:start + chunk_size]
            if verbose:
                print(
                    f'ARMA: candidatos {start + 1}-{start + len(order_chunk)} '
                    f'de {len(orders)} para {level if level is not None else "todas las personas"}'
                )
            p_orders = torch.tensor([p for p, _ in order_chunk], dtype=torch.long, device=device)
            q_orders = torch.tensor([q for _, q in order_chunk], dtype=torch.long, device=device)
            ar_mask = (
                p_orders[:, None, None]
                >= torch.arange(1, max_p + 1, device=device)[None, None, :]
            ) if max_p else None
            q_mask = (
                q_orders[:, None, None]
                >= torch.arange(1, max_q + 1, device=device)[None, None, :]
            ) if max_q else None
            candidate_count = len(order_chunk)
            parameter_rows = 1 if not individual else len(series)
            parameters = torch.nn.Parameter(torch.zeros(
                (candidate_count, parameter_rows, parameter_count),
                dtype=torch.float32,
                device=device,
            ))
            optimizer = torch.optim.Adam([parameters], lr=learning_rate)
            best_losses = torch.full(
                (candidate_count, len(series)), float('inf'), device=device
            )
            best_candidate_losses = torch.full(
                (candidate_count,), float('inf'), device=device
            )
            best_parameters = parameters.detach().clone()
            stale_steps = torch.zeros(candidate_count, dtype=torch.long, device=device)

            def candidate_losses():
                residuals = []
                zero_residuals = torch.zeros(
                    (candidate_count, len(series)), dtype=torch.float32, device=device
                )
                squared_errors = torch.zeros(
                    (candidate_count, len(series)), dtype=torch.float32, device=device
                )
                for time_index in range(max_length):
                    prediction = parameters[:, :, 0] + values[:, time_index].unsqueeze(0) * 0
                    if max_p:
                        ar_coefficients = parameters[:, :, 1:1 + max_p] * ar_mask
                        prediction = prediction + (
                            ar_coefficients * ar_lags_by_time[time_index].unsqueeze(0)
                        ).sum(dim=2)
                    if max_q:
                        ma_lags = torch.stack([
                            residuals[time_index - lag]
                            if time_index >= lag else zero_residuals
                            for lag in range(1, max_q + 1)
                        ], dim=2)
                        ma_coefficients = parameters[:, :, 1 + max_p:] * q_mask
                        prediction = prediction + (ma_coefficients * ma_lags).sum(dim=2)
                    active_series = (lengths > time_index).unsqueeze(0)
                    residual = torch.where(
                        active_series,
                        values[:, time_index].unsqueeze(0) - prediction,
                        torch.zeros_like(prediction),
                    )
                    residuals.append(residual)
                    squared_errors = squared_errors + residual.square()
                return squared_errors / lengths.unsqueeze(0)

            for _ in range(max_iter):
                optimizer.zero_grad(set_to_none=True)
                series_losses = candidate_losses()
                if not torch.isfinite(series_losses).all():
                    raise FloatingPointError('La optimizacion ARMA produjo una perdida no finita')
                candidate_losses_mean = series_losses.detach().mean(dim=1)
                improved = candidate_losses_mean < best_candidate_losses - 1e-7
                previous_parameters = parameters.detach().clone()
                if individual:
                    improved_series = series_losses.detach() < best_losses - 1e-7
                    best_losses = torch.where(improved_series, series_losses.detach(), best_losses)
                    best_parameters = torch.where(
                        improved_series[:, :, None], previous_parameters, best_parameters
                    )
                else:
                    best_losses = torch.where(
                        improved[:, None], series_losses.detach(), best_losses
                    )
                    best_parameters = torch.where(
                        improved[:, None, None], previous_parameters, best_parameters
                    )
                best_candidate_losses = torch.where(
                    improved, candidate_losses_mean, best_candidate_losses
                )
                stale_steps = torch.where(improved, 0, stale_steps + 1)
                if torch.all(stale_steps >= patience):
                    break
                objective = series_losses.sum() if individual else series_losses.mean()
                objective.backward()
                optimizer.step()

            fitted = best_parameters.cpu().numpy()
            fitted_losses = best_losses.cpu().numpy()
            for candidate_index, (p, q) in enumerate(order_chunk):
                if individual:
                    for person_index, person_id in enumerate(person_ids):
                        coefficients = fitted[candidate_index, person_index]
                        models_by_order[(p, q)][person_id] = {
                            'intercept': float(coefficients[0]),
                            'phi': coefficients[1:1 + p].copy(),
                            'theta': coefficients[1 + max_p:1 + max_p + q].copy(),
                            'loss': float(fitted_losses[candidate_index, person_index]),
                            'p': p,
                            'q': q,
                        }
                else:
                    coefficients = fitted[candidate_index, 0]
                    models_by_order[(p, q)][level] = {
                        'intercept': float(coefficients[0]),
                        'phi': coefficients[1:1 + p].copy(),
                        'theta': coefficients[1 + max_p:1 + max_p + q].copy(),
                        'loss': float(fitted_losses[candidate_index].mean()),
                        'p': p,
                        'q': q,
                    }

    return models_by_order


def predict_arma_dataframe(dataframe, models, individual=False):
    import numpy as np
    import pandas as pd

    predictions = {}
    for person_id, group in dataframe.groupby('person_id'):
        ordered = group.sort_values('t')
        history = ordered['diff_transformado'].iloc[:-1].to_numpy()
        key = person_id if individual else ordered['nivel'].iloc[0]
        predictions[person_id] = np.nan if key not in models else predict_arma_next(history, models[key])
    return pd.Series(predictions, name='prediccion_arma')


def bootstrap_rmse_by_person(actual, predictions, n_bootstrap=2000, random_state=42):
    import numpy as np
    import pandas as pd

    errors = pd.concat([actual.rename('actual'), predictions.rename('pred')], axis=1).dropna()
    squared_errors = (errors['actual'] - errors['pred']) ** 2
    rng = np.random.default_rng(random_state)
    values = squared_errors.to_numpy()
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True)
    bootstrap_rmse = np.sqrt(samples.mean(axis=1))
    return {
        'rmse': float(np.sqrt(values.mean())),
        'ci_lower': float(np.quantile(bootstrap_rmse, 0.025)),
        'ci_upper': float(np.quantile(bootstrap_rmse, 0.975)),
        'n_persons': int(len(values)),
    }
    
