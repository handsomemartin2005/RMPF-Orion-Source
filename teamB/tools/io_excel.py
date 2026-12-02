# -*- coding: utf-8 -*-
from __future__ import annotations
import pandas as pd


def read_sheet(xlsx_path: str, sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(xlsx_path, sheet_name=sheet_name)