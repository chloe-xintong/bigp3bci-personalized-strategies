"""Feature variants for the blink sensitivity analysis on top of policy A.

Two fixed variants, both keeping every policy-A epoch:
- a channel subset (only the window-mean features of the listed channels);
- per-channel tanh soft clipping of the filtered epoch samples before window
  means, with center and scale estimated from one model's training epochs.
"""
from __future__ import annotations
import numpy as np
from bigp3bci_swlda import fit_swlda,window_features


def channel_feature_columns(all_channels,keep_channels,windows_per_channel):
    """Feature indices of the kept channels in the channel-major 16x16 layout."""
    all_channels=list(all_channels);keep=list(keep_channels)
    missing=[c for c in keep if c not in all_channels]
    if missing:raise ValueError(f'Channels not in the feature layout: {missing}')
    if len(set(keep))!=len(keep):raise ValueError('Duplicate channels in subset')
    positions=sorted(all_channels.index(c) for c in keep)
    w=int(windows_per_channel)
    return np.array([p*w+t for p in positions for t in range(w)],dtype=int)


def robust_channel_scale(epochs,mad_to_sd=1.4826):
    """Per-channel median and MAD-based SD over all finite samples of (n, channel, time) epochs."""
    a=np.asarray(epochs,float)
    if a.ndim!=3 or not len(a):raise ValueError('Pass non-empty (epochs, channels, samples) data')
    flat=np.moveaxis(a,1,0).reshape(a.shape[1],-1)
    center=np.empty(a.shape[1]);sd=np.empty(a.shape[1])
    for ch,values in enumerate(flat):
        values=values[np.isfinite(values)]
        if not len(values):raise ValueError(f'Channel {ch} has no finite training samples')
        center[ch]=np.median(values)
        sd[ch]=mad_to_sd*np.median(np.abs(values-center[ch]))
    if not (sd>0).all():raise ValueError('Zero MAD channel; soft-clip scale undefined')
    return center,sd


def soft_clip(epochs,center,scale):
    """center + scale*tanh((x-center)/scale), per channel; ~identity for |x-center| << scale."""
    a=np.asarray(epochs,float);center=np.asarray(center,float);scale=np.asarray(scale,float)
    if a.ndim!=3 or center.shape!=(a.shape[1],) or scale.shape!=(a.shape[1],):
        raise ValueError('center/scale must have one value per channel')
    if not (np.isfinite(scale).all() and (scale>0).all()):raise ValueError('Scale must be positive and finite')
    c=center[None,:,None];s=scale[None,:,None]
    return c+s*np.tanh((a-c)/s)


def fit_swlda_on_columns(x,y,columns,cfg):
    """Fit SWLDA on a column subset and return a model expressed on all columns.

    Unused columns get weight 0; train_mean/train_scale are filled for every
    column from the same training rows, so saved models audit like full ones.
    """
    x=np.asarray(x,float);columns=np.asarray(columns,int)
    model=fit_swlda(x[:,columns],y,cfg)
    p=x.shape[1]
    weights=np.zeros(p);weights[columns]=model['weights']
    std=x.std(axis=0)
    model.update(weights=weights,train_mean=x.mean(axis=0),train_scale=np.where(std>1e-12,std,1.),
                 selected_features=[int(columns[i]) for i in model['selected_features']],
                 history=[dict(h,feature=int(columns[h['feature']])) for h in model['history']],
                 feature_columns=columns.tolist())
    return model


# --- AT robustness analysis (docs/at_robustness_protocol.md) -------------------------------------
# Same soft clip as the blink sensitivity variant AT; center and scale always come from one
# model's (or one inner fold's) retained training epochs and are applied unchanged elsewhere.

SOFT_CLIP_PROTOCOL=dict(multiplier=3.0,mad_to_sd=1.4826)


def check_soft_clip_config(clip):
    """None (policy A) or the frozen AT setting; any other multiplier or MAD factor is refused."""
    if clip is None:return None
    for key,value in SOFT_CLIP_PROTOCOL.items():
        if float(clip.get(key,np.nan))!=value:raise ValueError(f'soft_clip {key} must be {value} (frozen AT protocol)')
    return clip


def soft_clip_params(train_epochs,clip):
    """Per-channel center and scale c = multiplier * MAD-SD from finite training epochs only."""
    a=np.asarray(train_epochs,float)
    a=a[np.isfinite(a).all(axis=(1,2))]
    center,sd=robust_channel_scale(a,float(clip['mad_to_sd']))
    return center,float(clip['multiplier'])*sd


def soft_clip_record(center,scale,train_epochs,channels):
    """Per-channel parameters (in the epochs' unit) and the training fraction beyond the scale."""
    a=np.asarray(train_epochs,float)
    a=a[np.isfinite(a).all(axis=(1,2))]
    beyond=(np.abs(a-center[None,:,None])>scale[None,:,None]).mean(axis=(0,2))
    return [dict(channel=str(c),center=float(m),scale=float(s),training_fraction_beyond_scale=float(b))
            for c,m,s,b in zip(channels,center,scale,beyond)]


def load_raw_epochs(rows,folders,channels):
    """Filtered epochs (volts, float64) for `rows` (edf_name, event_index, feature_row), in row order.

    Every saved epoch of each EDF must be present, in feature_row order; returns (epochs, fs).
    """
    position={int(r):i for i,r in enumerate(rows.feature_row.to_numpy(int))}
    x=None;fs=None
    for edf,g in rows.groupby('edf_name',sort=True):
        g=g.sort_values('feature_row')
        with np.load(folders[edf]/'epochs_all.npz') as saved:
            if saved['channels'].tolist()!=list(channels):raise ValueError('Epoch channel order differs')
            if not np.array_equal(saved['event_index'],g.event_index.to_numpy()):raise ValueError('Epoch/event ID mismatch: '+edf)
            eeg=saved['eeg_v'].astype(float);rate=float(saved['sfreq'])
        if fs is None:fs=rate
        elif rate!=fs:raise ValueError('Sampling rates differ')
        if x is None:x=np.empty((len(rows),)+eeg.shape[1:])
        x[[position[int(r)] for r in g.feature_row.to_numpy(int)]]=eeg
    return x,fs


def soft_clip_window_features(raw_fit,raw_apply,fs,features_cfg,clip):
    """SWLDA under AT: clip with center/scale from raw_fit only, then the fixed window means.

    Returns (fit features, apply features, center, scale); center and scale in the raw unit.
    """
    center,scale=soft_clip_params(raw_fit,clip)
    fit,_=window_features(soft_clip(raw_fit,center,scale),fs,features_cfg)
    apply,_=window_features(soft_clip(raw_apply,center,scale),fs,features_cfg)
    return fit,apply,center,scale
