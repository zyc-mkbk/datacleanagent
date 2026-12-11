# Extracted unchanged from https://raw.githubusercontent.com/rvandewater/YAIB-cohorts/d0e7d0cd7fe25f94ddbc2a6d89b6d6d12bc438ad/Python/src/ricu_utils.py
# License: YAIB-COHORTS-LICENSE.txt
import numpy as np
import pandas as pd


def stop_window_at(x: pd.DataFrame, end: int | pd.DataFrame) -> pd.DataFrame:
    """Stop observation time at a given end date

    Args:
        x: observation times for each patient
        end: time at which to end observation, can either be a constant scalar
            for all patients or a pandas.DataFrame with a separate time per patient

    Raises:
        ValueError: `x` must contain the three columns `stay_id`, `start`, and `end`
        ValueError: if `end` is a pandas.DataFrame, it must contain a `time` column

    Returns:
        observation times truncated at end
    """
    if np.all(x.columns != ['stay_id', 'start', 'end']):
        raise ValueError('`x` must be pandas.DataFrame with three columns: stay_id, start, end')
    
    if isinstance(end, pd.DataFrame):
        if not 'time' in end.columns:
            raise ValueError('if `end` is a pandas.DataFrame, it must contain a column named `time` specifying the censor time.')
        end = end.groupby('stay_id')['time'].min().reset_index()
        x = x.merge(end, on='stay_id', how='left')
        x['time'] = x['time'].fillna(np.inf)
        x['end'] = x[['end','time']].min(axis=1)
        x = x.drop('time', axis=1)
    else:
        x['end'] = x['end'].clip(upper=end)
    return x
