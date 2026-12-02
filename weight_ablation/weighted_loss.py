"""Sample weighting for Aurora's existing reconstruction + forecast MSE."""
import torch


def sample_weighted_point_loss(reconstruction, forecast, weights, threshold=1e6):
    """Compute mean_n(weight_n * (reconstruction_MSE_n + forecast_MSE_n)).

    Do not normalize by sum(weights): this is the manuscript's 1/N convention.
    Retain the existing outlier threshold independently within each sample.
    """
    def per_sample(x):
        x = torch.nan_to_num(x.float(), nan=0., posinf=threshold, neginf=threshold)
        x = x.flatten(1)
        mask = x < threshold
        count = mask.sum(1)
        filtered = (x * mask).sum(1) / count.clamp_min(1)
        return torch.where(count > 0, filtered, x.mean(1))
    losses = per_sample(reconstruction) + per_sample(forecast)
    weights = torch.as_tensor(weights, device=losses.device, dtype=losses.dtype).reshape(-1)
    if weights.shape != losses.shape:
        raise ValueError('One weight is required per batch sample')
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError('Sample weights must be finite and in [0, 1]')
    return (weights * losses).mean()
