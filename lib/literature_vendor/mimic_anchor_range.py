# Extracted unchanged from https://raw.githubusercontent.com/healthylaife/MIMIC-IV-Data-Pipeline/338e17981ec1579f0f8c7dc5501752dbf851a1da/utils/hosp_preprocess_util.py
# License: MIMIC-IV-PIPELINE-LICENSE.txt
import datetime as dt

import numpy as np
import pandas as pd


def get_range(df: pd.DataFrame, time_col:str, anchor_col:str, measure='days') -> pd.Series:
    """Uses array arithmetic to find the ranges an observation time could be in based on the patient's anchor info"""

    def get_year_timedelta(group: tuple) -> str:
        """Applied to a Series of tuples in the form (start year, end year) that represent the range of years a labevent could occur according to a patient's anchor info"""
        # Recall that we only want info in a 3 year time range anywhere between 2008 and 2019.
        # All possible ranges are:  ['2008 - 2010', '2009 - 2011', '2010 - 2012', '2011 - 2013',
        # '2012 - 2014', '2013 - 2015','2014 - 2016',  '2015 - 2017', '2016 - 2018',  '2017 - 2019']
        if group[0] >= 2008 and group[0] <= 2017 and group[1] >= 2010 and group[1] <= 2019:
            return group[0] - 2008
        else:
            return np.nan

    if measure == 'years':
        # Array arithmetic to obtain a tuple of (start year, end year) for each labevent
        # After getting list of tuples, apply get_timedelta
        shift = (df[time_col] - df[anchor_col])
        return pd.Series(list(zip(df.min_year_group + shift, df.max_year_group + shift))).apply(get_year_timedelta)
    elif measure =='days':
        # Convert base_year into a datetime and find the difference in days between the time_col and the beginning of the base_year
        base_dt = df[anchor_col].apply(lambda x: dt.datetime(year=x, month=1, day=1))
        return (df[time_col] - base_dt).dt.days
    else:
        raise Exception('\'measure\' argument must be either \'years\' or \'days\'.')
